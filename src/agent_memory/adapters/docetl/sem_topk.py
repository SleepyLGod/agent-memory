"""Rank source occurrences with the native DocETL TopK operation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import json
from typing import Any

import pandas as pd

from agent_memory.adapters.docetl.context import DocetlExecutionContext
from agent_memory.adapters.docetl.records import source_positions, to_records
from agent_memory.adapters.docetl.reserved import INDEX_KEY
from agent_memory.policy.logical import QueryExpr
from agent_memory.policy.placeholders import Text, Value, resolve_single, split


def rank_config(
    query: QueryExpr, columns: Iterable[str], model: str
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Build the native comparison task from the bound retrieval query."""
    k = query.params["k"]
    if type(k) is not int or k < 1:
        raise ValueError("sem_topk requires a positive integer k")
    criteria, cols = rank_instruction(query.params["instruction"], columns)
    return {
        "name": "sem_topk",
        "type": "topk",
        "method": "llm_compare",
        "query": criteria,
        "keys": [f"fields[{json.dumps(c)}]" for c in cols],
        "model": model,
        "k": k,
    }, cols


def rank_instruction(instruction: str, columns: Iterable[str]) -> tuple[str, tuple[str, ...]]:
    """Resolve a bound retrieval question and the business columns it references."""
    if not isinstance(instruction, str):
        raise ValueError("sem_topk requires a bound retrieval instruction")
    columns = tuple(columns)
    tokens = resolve_single(split(instruction), inputs=columns)
    criteria = "".join(t.text if isinstance(t, Text) else t.name for t in tokens)
    cols = tuple(
        dict.fromkeys(t.name for t in tokens if isinstance(t, Value))
    ) or columns
    if not criteria.strip() or not cols:
        raise ValueError("sem_topk requires a ranking instruction and input columns")
    return criteria, cols


def rank_inputs(frame: pd.DataFrame, selected: Sequence[str]) -> list[dict]:
    """Nest business fields: native Rank writes _rank and removes _docetl_id."""
    records = []
    for row in to_records(frame, index_key=INDEX_KEY, selected=selected):
        position = row.pop(INDEX_KEY)
        records.append({INDEX_KEY: position, "fields": row})
    return records


def restore_rank(frame: pd.DataFrame, ranked: list[dict], k: int) -> pd.DataFrame:
    """Restore original occurrences in native ranking order."""
    positions = source_positions(frame, ranked, index_key=INDEX_KEY)
    if len(positions) != min(k, len(frame)):
        raise ValueError("sem_topk returned the wrong number of source rows")
    return frame.iloc[positions].copy()


def execute_sem_topk(
    query: QueryExpr,
    inputs: Mapping[str, Any],
    execute: Callable[[QueryExpr, Mapping[str, Any]], Any],
    context: DocetlExecutionContext,
) -> pd.DataFrame:
    """Return the original rows in native ranking order, without engine metadata."""
    frame = execute(query.inputs[0], inputs)
    spec, cols = rank_config(query, frame.columns, context.model)
    if frame.empty:
        return frame.iloc[:0].copy()
    from .strict_topk import StrictTopK

    ranked = context.run_operation("topk", spec, rank_inputs(frame, cols), operation_cls=StrictTopK)
    return restore_rank(frame, ranked, spec["k"])
