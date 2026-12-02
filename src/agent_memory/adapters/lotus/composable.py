"""LOTUS calls for the shared composable maintenance algorithm."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pandas as pd

from agent_memory.adapters.composable import execute_composable as maintain
from agent_memory.policy.logical import QueryExpr
from .context import LotusExecutionContext
from .membership import execute_memberships
from .sem_join import execute_sem_join
from .sem_agg import (
    aggregate_group_text,
    aggregate_output_columns,
    execute_native_sem_agg_groups,
    execute_structured_sem_agg_groups,
)


def aggregate_previous(
    task: QueryExpr,
    groups: Sequence[pd.DataFrame],
    prior: Sequence[pd.DataFrame | None],
    context: LotusExecutionContext,
) -> Sequence[Mapping[str, Any]]:
    """Pass old result fields and new source fields to the existing reducer."""
    context.configure()
    selected = tuple(task.params["input_cols"])
    outputs = aggregate_output_columns(task, selected)
    documents = [
        (
            []
            if before is None
            else aggregate_group_text(before, [col.name for col in outputs])
        )
        + aggregate_group_text(frame, selected)
        for frame, before in zip(groups, prior, strict=True)
    ]
    if len(outputs) == 1:
        values = execute_native_sem_agg_groups(
            task, groups, selected, context.config, documents=documents
        )
        return [{outputs[0].name: value} for value in values]
    return execute_structured_sem_agg_groups(
        task, groups, selected, outputs, context.config, documents=documents
    )


def execute_composable(
    plan: QueryExpr,
    inputs: Mapping[str, Any],
    execute: Callable[[QueryExpr, Mapping[str, Any]], Any],
    context: LotusExecutionContext,
) -> pd.DataFrame:
    """Run the selected rule, keeping backend settings in LOTUS."""
    return maintain(
        plan,
        inputs,
        lambda query, bindings: execute_sem_join(
            query, bindings, lambda q, values: values[q.params["name"]], context
        ),
        lambda task, groups, prior: aggregate_previous(task, groups, prior, context),
        lambda query, frame: execute_memberships(query, frame, context),
    )
