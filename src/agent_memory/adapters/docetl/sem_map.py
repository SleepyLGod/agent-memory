"""The `sem_map` lowering: a row-local transform that adds or replaces columns, one row in and one out."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import json
from typing import TYPE_CHECKING, Any

from agent_memory.adapters.docetl.columns import (
    declared_outputs,
    describe_outputs,
    scalar_schema,
    selected_inputs,
)
from agent_memory.adapters.docetl.prompt import _verbatim, render_prompt
from agent_memory.adapters.docetl.records import (
    from_records,
    require_one_record_per_row,
    to_records,
)
from agent_memory.adapters.docetl.reserved import INDEX_KEY
from agent_memory.adapters.docetl.specs import op_config
from agent_memory.policy.logical import QueryExpr

if TYPE_CHECKING:
    import pandas as pd

    from agent_memory.adapters.docetl.context import DocetlExecutionContext


def build_map_config(
    query: QueryExpr,
    *,
    columns: Sequence[str],
    describe: bool | None = None,
) -> dict[str, Any]:
    """Return the DocETL `map` config for one `sem_map` query."""

    if query.op != "sem_map":
        raise ValueError(f"build_map_config got a {query.op!r} query")

    declared = declared_outputs(query)
    prompt = render_prompt(
        str(query.params.get("instruction") or ""),
        columns=columns,
        outputs=[column.name for column in declared],
    )
    prompt += "\n\n" + _verbatim(
        "Put the task result in the declared output fields "
        f"{json.dumps([column.name for column in declared], ensure_ascii=False)}. "
        "Task instructions about plain text, JSON, or other formatting apply to the field values, "
        "not to the enclosing response format. Submit those fields using the required response schema.",
        before_a_brace=False,
    )
    if describe is None:
        describe = len(declared) > 1
    if describe:
        described = describe_outputs(declared)
        if described:
            prompt += "\n\n" + _verbatim(described, before_a_brace=False)

    return op_config(query.op, "map", prompt, scalar_schema(declared))


def execute_sem_map(
    query: QueryExpr,
    inputs: Mapping[str, Any],
    execute: Callable[[QueryExpr, Mapping[str, Any]], Any],
    context: DocetlExecutionContext,
) -> Any:
    """Run one `sem_map` on DocETL's `map` operation."""

    return map_frame(query, execute(query.inputs[0], inputs), context)


def map_frame(
    query: QueryExpr, source: pd.DataFrame, context: DocetlExecutionContext
) -> pd.DataFrame:
    """Apply a map to an evaluated input, restoring each answer to its source row."""
    index_key = INDEX_KEY
    columns = selected_inputs(query, source.columns)
    mapped = context.run_operation(
        "map",
        build_map_config(query, columns=columns),
        to_records(source, index_key=index_key, selected=columns),
    )
    return restore_map(source, mapped, (column.name for column in declared_outputs(query)))


def restore_map(
    source: pd.DataFrame, mapped: Sequence[dict[str, Any]], written: Iterable[str]
) -> pd.DataFrame:
    """Validate Map's one-answer-per-row contract and publish only declared writes."""
    require_one_record_per_row(source, mapped, op="sem_map", index_key=INDEX_KEY)
    return from_records(mapped, index_key=INDEX_KEY, source=source, written=written)
