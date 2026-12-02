"""Shared construction and binding for runtime query expressions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from agent_memory.planner.differential_policy import DifferentialNode, DifferentiatedPolicy
from agent_memory.policy.logical import QueryExpr, UserQuery
from agent_memory.policy.schema import output_columns


def bind_user_query(query: QueryExpr, text: str) -> QueryExpr:
    """Bind retrieval text using the runtime's parameter traversal rules."""

    return QueryExpr(
        op=query.op,
        inputs=tuple(bind_user_query(item, text) for item in query.inputs),
        params={
            key: _bind_user_query_value(value, text)
            for key, value in query.params.items()
        },
    )


def _bind_user_query_value(value: Any, text: str) -> Any:
    if isinstance(value, UserQuery):
        return text
    if isinstance(value, Mapping):
        return {
            key: _bind_user_query_value(item, text)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return tuple(_bind_user_query_value(item, text) for item in value)
    return value


def bind_materialized_columns(query: QueryExpr, policy: DifferentiatedPolicy) -> QueryExpr:
    """Fill missing public-view leaf columns from the compiled policy."""

    if query.op == "materialized_view" and "columns" not in query.params:
        name = str(query.params["name"])
        if name in policy.spec.views:
            return QueryExpr(
                op="materialized_view",
                params={
                    "name": name,
                    "columns": query_output_columns(policy.spec.views[name].query, policy),
                },
            )
        return query
    return QueryExpr(
        op=query.op,
        inputs=tuple(bind_materialized_columns(item, policy) for item in query.inputs),
        params=query.params,
    )


def query_output_columns(query: QueryExpr, policy: DifferentiatedPolicy) -> list[str]:
    """Infer output columns, resolving compiled public-view schemas."""
    for name, view in policy.spec.views.items():
        if query == view.query:
            return list(policy.nodes[policy.view_outputs[name]].output_columns)
    if query.op == "materialized_view" and "columns" not in query.params:
        name = str(query.params["name"])
        if name not in policy.spec.views:
            raise KeyError(f"Unknown materialized view {name!r}")
        return query_output_columns(policy.spec.views[name].query, policy)
    return list(output_columns(bind_materialized_columns(query, policy)))


def over_update_query(
    node: DifferentialNode,
    parent_id: str,
    columns: Sequence[str],
) -> QueryExpr:
    """Build an over-window update on inserted rows using full parent frames."""

    changed_over = QueryExpr(
        op="over",
        inputs=(
            QueryExpr(
                op="materialized_view",
                params={"name": f"{parent_id}__inserted", "columns": columns},
            ),
        ),
        params={
            **node.query.inputs[0].params,
            "frame_source": QueryExpr(
                op="materialized_view",
                params={"name": parent_id, "columns": columns},
            ),
        },
    )
    return QueryExpr(
        op=node.query.op,
        inputs=(changed_over,),
        params=node.query.params,
    )
