"""Expand JSON rows from a native DocETL Map without guessing scalar types."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
from typing import TYPE_CHECKING, Any

import pandas as pd

from agent_memory.adapters.docetl.columns import declared_outputs, describe_outputs, selected_inputs
from agent_memory.adapters.docetl.prompt import _verbatim, render_prompt
from agent_memory.adapters.docetl.records import require_one_record_per_row, source_positions, to_records
from agent_memory.adapters.docetl.reserved import INDEX_KEY, ROWS_KEY
from agent_memory.adapters.docetl.specs import op_config
from agent_memory.adapters.lotus.structured import FLAT_MAP_ROWS_FIELD, parse_structured_array_json
from agent_memory.policy.logical import ColumnSpec, QueryExpr

if TYPE_CHECKING:
    from agent_memory.adapters.docetl.context import DocetlExecutionContext


def build_flat_map_config(
    query: QueryExpr, *, columns: Sequence[str], rows_column: str = ROWS_KEY
) -> dict[str, Any]:
    """Build a Map whose text result carries the AM flat-map JSON envelope."""
    if query.op != "sem_flat_map":
        raise ValueError(f"build_flat_map_config got a {query.op!r} query")
    declared = declared_outputs(query)
    outputs = [col.name for col in declared]
    if not outputs or len(set(outputs)) != len(outputs):
        raise ValueError("sem_flat_map requires nonempty, distinct output column names")
    prompt = render_prompt(str(query.params.get("instruction") or ""), columns=columns, outputs=outputs)
    empty = json.dumps({rows_column: json.dumps({FLAT_MAP_ROWS_FIELD: []})})
    shape = (
        f"Return an object with the string field {rows_column!r}. "
        f"That string must encode a JSON object with a {FLAT_MAP_ROWS_FIELD!r} array. "
        f"Each row must contain these exact keys: {json.dumps(outputs, ensure_ascii=False)}. "
        "Within each row use JSON strings, numbers, booleans or null as appropriate; "
        "do not stringify row values. The outer field must remain a string. "
        f"For no rows, return this complete response: {empty}."
    )
    prompt += "\n\n" + _verbatim(shape + "\n" + describe_outputs(declared), before_a_brace=False)
    return op_config(query.op, "map", prompt, {rows_column: "string"})


def execute_sem_flat_map(
    query: QueryExpr,
    inputs: Mapping[str, Any],
    execute: Callable[[QueryExpr, Mapping[str, Any]], Any],
    context: DocetlExecutionContext,
) -> pd.DataFrame:
    """Publish each parsed row at its source occurrence, with its local ordinal."""
    source = execute(query.inputs[0], inputs)
    columns = selected_inputs(query, source.columns)
    config = build_flat_map_config(query, columns=columns)
    records = context.run_operation("map", config, to_records(source, index_key=INDEX_KEY, selected=columns))
    return restore_flat_map(source, records, declared_outputs(query), query.params.get("ordinal_col"))


def restore_flat_map(
    source: pd.DataFrame,
    records: Sequence[dict[str, Any]],
    declared: Sequence[ColumnSpec],
    ordinal_col: str | None,
) -> pd.DataFrame:
    """Expand one JSON answer per source occurrence, preserving typed values and local order."""
    require_one_record_per_row(source, records, op="sem_flat_map", index_key=INDEX_KEY)
    written: dict[str, list[Any]] = {col.name: [] for col in declared}
    positions: list[int] = []
    ordinals: list[int] = []
    for position, record in zip(source_positions(source, records, index_key=INDEX_KEY), records, strict=True):
        payload = record[ROWS_KEY]
        if not isinstance(payload, str):
            raise ValueError(f"sem_flat_map expected JSON text for input row {position}")
        for ordinal, row in enumerate(parse_structured_array_json(payload, declared)):
            positions.append(position)
            for column, values in written.items():
                values.append(row[column])
            if ordinal_col is not None:
                ordinals.append(ordinal)

    result = source.iloc[positions].copy()
    result.index = pd.Index(result.index, dtype=object)
    for column, values in written.items():
        # Do not let pandas turn a column containing integers and null into floats.
        result[column] = pd.Series(values, index=result.index, dtype=object)
    if ordinal_col is not None:
        result[str(ordinal_col)] = ordinals if ordinals else pd.Series(dtype=object)
    return result
