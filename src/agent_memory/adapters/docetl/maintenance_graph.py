"""Explicit preparation and publication steps for exported maintenance tasks."""

from collections.abc import Mapping
from typing import Any, cast

import pandas as pd

from agent_memory.adapters.composable import (
    aggregate_tasks,
    prepare_aggregate,
    prepare_groups,
    membership_join_inputs,
    matched_groups,
    publish_group,
)
from agent_memory.adapters.membership import (
    membership_partitions,
    membership_records,
    membership_constraints,
    publish_memberships,
)
from agent_memory.policy.grouping import GROUP_ID, RECORD_ID
from agent_memory.adapters.stateful import prepare_stateful, state_answer
from agent_memory.planner.serialization import stable_value
from agent_memory.policy.aggregates import SemanticAggregateSpec
from agent_memory.policy.logical import ColumnSpec, QueryExpr
from agent_memory.policy.schema import output_columns

from .grouping import index_reduce_answers
from .maintenance import model_payload, previous_reduce_records
from .records import FrameRecords


def plan_config(plan: QueryExpr) -> dict[str, Any]:
    """Serialize the existing query declaration, not runtime tables or state."""
    return stable_value(plan)


def plan_from_config(value: dict[str, Any]) -> QueryExpr:
    """Restore the declaration types used by the maintenance compiler."""
    params = dict(value["params"])
    if params.get("output_cols") is not None:
        params["output_cols"] = tuple(
            ColumnSpec(**item["fields"]) for item in params["output_cols"]
        )
    if "aggregates" in params:
        specs = []
        for item in params["aggregates"]:
            fields = dict(item["fields"])
            fields["output_cols"] = tuple(
                ColumnSpec(**col["fields"]) for col in fields["output_cols"]
            )
            fields["input_cols"] = tuple(fields["input_cols"])
            specs.append(SemanticAggregateSpec(**fields))
        params["aggregates"] = tuple(specs)
    return QueryExpr(
        value["op"], tuple(plan_from_config(child) for child in value["inputs"]), params
    )


def maintenance_inputs(data: Mapping[str, list[dict]], config: dict) -> dict[str, Any]:
    """Recover named frame inputs and the runtime-owned group generation."""
    frames = {}
    for name, columns in config["schemas"].items():
        records = data[name]
        frames[name] = (
            records.frame.copy()
            if isinstance(records, FrameRecords)
            else pd.DataFrame(records, columns=columns)
        )
    if "__group_generation" in data:
        frames["__group_generation"] = data["__group_generation"][0]["value"]
    return frames


def transform(action: str, data: dict, config: dict) -> list[dict]:
    """Run deterministic preparation/publication around explicit native nodes."""
    plan = plan_from_config(config["plan"])
    query = plan.inputs[0]
    if action == "prepare_groups":
        inputs = maintenance_inputs(data, config)
        parent, previous = plan.params["parent"], plan.params["previous"]
        retained, jobs = prepare_groups(
            query,
            inputs[previous],
            inputs[parent],
            inputs[parent + "__inserted"],
            inputs[parent + "__retracted"],
            str(inputs["__group_generation"]),
        )
        return [{"retained": retained, "jobs": [
            {**job, "query": plan_config(job["query"])} for job in jobs
        ]}]
    if action == "group_membership_inputs":
        tasks = []
        for i, job in enumerate(data["prepared"][0]["jobs"]):
            local_query = plan_from_config(job["query"])
            membership_partitions(local_query, job["data"])
            tasks.append({
                "partition": i,
                "payload": model_payload(
                    {"records": membership_records(local_query, job["data"])}
                ),
                "constraints": membership_constraints(local_query),
            })
        return tasks
    if action == "group_join_inputs":
        frames = []
        side = config["side"]
        for i, job in enumerate(data["prepared"][0]["jobs"]):
            if not job["initial"]:
                pair = membership_join_inputs(query, job["data"], job["before"])
                frames.append(
                    pair[0 if side == "left" else 1].assign(**{config["scope_key"]: i})
                )
        return FrameRecords(
            pd.concat(frames)
            if frames
            else pd.DataFrame(
                columns=pd.Index([*query.params["input_cols"], config["scope_key"]])
            )
        )
    if action == "publish_groups":
        prepared = data["prepared"][0]
        jobs = prepared["jobs"]
        answers = data["answers"]
        ids = [row["partition"] for row in answers]
        if len(ids) != len(jobs) or set(ids) != set(range(len(jobs))):
            raise ValueError("grouping omitted or duplicated a partition")
        by_id = {row["partition"]: row["rows"] for row in answers}
        joined = pd.DataFrame(data["matches"], columns=pd.Index(config["join_columns"]))
        match_ids: tuple[str, str] = config["id_columns"]
        for name, side in zip(match_ids, ("left", "right"), strict=True):
            joined[name] = cast(pd.Series, joined[name]).map(
                dict(enumerate(data[side].frame.index))
            )
        result = list(prepared["retained"])
        for i, job in enumerate(jobs):
            local = publish_memberships(plan_from_config(job["query"]), job["data"], by_id[i], 0)
            pairs = (
                pd.DataFrame(columns=pd.Index([RECORD_ID, GROUP_ID]))
                if job["initial"]
                else matched_groups(
                    job["before"],
                    joined.loc[
                        joined[match_ids[0]].isin(job["data"].index.astype(str))
                    ],
                    match_ids,
                )
            )
            result.append(publish_group(query, job, local, pairs))
        return FrameRecords(
            pd.concat(result, ignore_index=True)
            if result
            else pd.DataFrame(columns=query.params["columns"])
        )
    if action == "prepare_state":
        retained, tasks = prepare_stateful(plan, maintenance_inputs(data, config))
        return [{"retained": retained, "tasks": tasks}]
    if action == "state_inputs":
        return [
            {"task_id": i, "payload": model_payload(task["context"])}
            for i, task in enumerate(data["prepared"][0]["tasks"])
            if task["slot"] == config["slot"]
        ]
    if action == "publish_state":
        prepared = data["prepared"][0]
        tasks = prepared["tasks"]
        answers = [
            row for port, rows in data.items() if port != "prepared" for row in rows
        ]
        ids = [row["task_id"] for row in answers]
        if len(ids) != len(tasks) or set(ids) != set(range(len(tasks))):
            raise ValueError("state maintenance omitted or duplicated a task")
        by_id = {row["task_id"]: row for row in answers}
        return FrameRecords(
            pd.DataFrame(
                prepared["retained"]
                + [state_answer(task, by_id[i]) for i, task in enumerate(tasks)],
                columns=plan.params["columns"],
            )
        )
    if action == "prepare_aggregate":
        inputs = maintenance_inputs(data, config)
        parent, previous = plan.params["parent"], plan.params["previous"]
        groups, prior, identities, retained = prepare_aggregate(
            query,
            inputs[previous],
            inputs[parent],
            inputs[parent + "__inserted"],
            inputs[parent + "__retracted"],
        )
        return [
            {
                "groups": groups,
                "prior": prior,
                "identities": identities,
                "retained": retained,
            }
        ]
    if action == "previous_reduce_inputs":
        prepared = data["prepared"][0]
        task = aggregate_tasks(query)[config["slot"]]
        return previous_reduce_records(
            task, prepared["groups"], prepared["prior"], config["key"]
        )
    if action == "publish_aggregate":
        prepared = data["prepared"][0]
        identities = [dict(row) for row in prepared["identities"]]
        retained = list(prepared["retained"])
        for reduction in config["reductions"]:
            answers = index_reduce_answers(
                data[reduction["port"]],
                reduction["key"],
                reduction["outputs"],
                len(identities),
            )
            for i, row in enumerate(identities):
                row.update(answers[i])
        if identities:
            retained.append(
                pd.DataFrame(identities, columns=pd.Index(output_columns(query)))
            )
        return FrameRecords(
            pd.concat(retained, ignore_index=True)
            if retained
            else pd.DataFrame(columns=pd.Index(output_columns(query)))
        )
    raise ValueError(f"unknown maintenance transform: {action}")
