"""DocETL calls for the shared grouping and maintenance contracts."""

from collections.abc import Callable, Mapping, Sequence
import json
from typing import Any

import pandas as pd

from agent_memory.adapters.composable import execute_composable as maintain_composable
from agent_memory.adapters.membership import (
    membership_constraints,
    membership_partitions,
    membership_records,
    publish_memberships,
)
from agent_memory.adapters.stateful import execute_stateful as maintain_stateful
from agent_memory.maintenance import object_schema
from agent_memory.policy.logical import QueryExpr

from .context import DocetlExecutionContext
from .grouping import build_reduce_config, index_reduce_answers
from .prompt import _verbatim
from .specs import op_config


def schema_map_config(
    instruction: str,
    requirements: str,
    schema: Mapping[str, Any],
) -> dict[str, Any]:
    """Use native Map output schemas without converting state into text."""
    prompt = (
        _verbatim(instruction + "\n\n" + requirements, before_a_brace=False)
        + "\nInput: {{ input.payload }}"
    )
    return op_config("maintenance", "map", prompt, dict(schema["properties"]))


def model_payload(context: Mapping[str, Any]) -> str:
    """Render model input using the backend's existing scalar serialization."""
    from .relational import _json_default

    return json.dumps(context, ensure_ascii=False, default=_json_default)


def generate(
    context: Mapping[str, Any],
    instruction: str,
    requirements: str,
    schema: Mapping[str, Any],
    operator: str,
    *,
    engine: DocetlExecutionContext,
    validate_output: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute one typed task with native generation, validation and accounting."""
    from .strict_map import StrictMap

    spec = schema_map_config(instruction, requirements, schema)
    answers = engine.run_operation(
        "map",
        spec,
        [{"payload": model_payload(context)}],
        operation_cls=StrictMap,
    )
    answer = {name: answers[0][name] for name in schema["properties"]}
    if validate_output is not None:
        validate_output(answer)
    return answer


def membership_schema() -> dict[str, Any]:
    """Describe complete record-to-group memberships."""
    return object_schema(
        {
            "rows": {
                "type": "array",
                "items": object_schema(
                    {
                        "record": {"type": "integer", "minimum": 0},
                        "group": {"type": "integer", "minimum": 0},
                    }
                ),
            }
        }
    )


def execute_memberships(
    query: QueryExpr,
    source: pd.DataFrame,
    context: DocetlExecutionContext,
) -> pd.DataFrame:
    """Give each complete partition to native Map, then restore source rows."""
    results = []
    for number, part in enumerate(membership_partitions(query, source)):
        answer = generate(
            {"records": membership_records(query, part)},
            "Group the input records according to this criterion:\n"
            + str(query.params["instruction"]),
            membership_constraints(query),
            membership_schema(),
            "sem_groupby",
            engine=context,
        )
        results.append(publish_memberships(query, part, answer["rows"], number))
    return (
        pd.concat(results, ignore_index=True).loc[:, list(query.params["columns"])]
        if results
        else pd.DataFrame(columns=pd.Index(query.params["columns"]))
    )


def aggregate_previous(
    task: QueryExpr,
    groups: Sequence[pd.DataFrame],
    prior: Sequence[pd.DataFrame | None],
    context: DocetlExecutionContext,
) -> list[dict[str, Any]]:
    """Reduce old output and new raw records with their own field names."""
    spec, key = previous_reduce_config(task)
    records = previous_reduce_records(task, groups, prior, key)
    declared = task.params["output_cols"]
    answers = index_reduce_answers(
        context.run_operation("reduce", spec, records),
        key,
        [col.name for col in declared],
        len(groups),
    )
    return [answers[i] for i in range(len(groups))]


def previous_reduce_config(task: QueryExpr) -> tuple[dict[str, Any], str]:
    """Reuse normal Reduce lowering with heterogeneous input material."""
    return build_reduce_config(
        task.params["instruction"],
        task.params["input_cols"],
        task.params["output_cols"],
        row_template="{{ row.material }}",
    )


def previous_reduce_records(
    task: QueryExpr,
    groups: Sequence[pd.DataFrame],
    prior: Sequence[pd.DataFrame | None],
    key: str,
) -> list[dict[str, Any]]:
    """Prepare each old answer and raw addition once, preserving their fields."""
    selected = task.params["input_cols"]
    declared = task.params["output_cols"]
    records = []
    for index, (frame, before) in enumerate(zip(groups, prior, strict=True)):
        if before is not None:
            records.extend(
                {key: index, "material": row}
                for row in before.loc[:, [col.name for col in declared]].to_dict(
                    "records"
                )
            )
        records.extend(
            {key: index, "material": row}
            for row in frame.loc[:, list(selected)].to_dict("records")
        )
    return records


def execute_composable(
    plan: QueryExpr,
    inputs: Mapping[str, Any],
    execute: Callable[[QueryExpr, Mapping[str, Any]], Any],
    context: DocetlExecutionContext,
) -> pd.DataFrame:
    """Execute the compiler-selected composable rule."""

    def join(query: QueryExpr, bindings: Mapping[str, Any]) -> pd.DataFrame:
        result = execute(query, bindings)
        for name, side in zip(
            query.params["id_columns"], ("left", "right"), strict=True
        ):
            labels = dict(enumerate(bindings[side].index))
            result[name] = result[name].map(labels)
        return result

    return maintain_composable(
        plan,
        inputs,
        join,
        lambda task, groups, prior: aggregate_previous(task, groups, prior, context),
        lambda query, source: execute_memberships(query, source, context),
    )


def execute_stateful(
    plan: QueryExpr,
    inputs: Mapping[str, Any],
    execute: Callable[[QueryExpr, Mapping[str, Any]], Any],
    context: DocetlExecutionContext,
) -> pd.DataFrame:
    """Execute typed state maintenance without changing the chosen plan."""
    return maintain_stateful(
        plan,
        inputs,
        execute,
        lambda **kwargs: generate(**kwargs, engine=context),
    )
