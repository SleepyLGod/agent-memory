"""New maintenance contracts through native DocETL calls, without paid models."""

from copy import deepcopy
import json

import pandas as pd
import pytest
import yaml

import agent_memory as am
from adapter_support import build_adapters, build_docetl_adapter, canned_model
from agent_memory.maintenance import validate_state_schema
from agent_memory.maintenance import object_schema
from agent_memory.planner.rules import DifferentialRules
from agent_memory.policy.grouping import GROUP_ID, RECORD_ID
from agent_memory.adapters.docetl.records import bind_frames
from agent_memory.adapters.docetl.context import DocetlExecutionConfig


def exported(adapter, query, inputs):
    from am_docetl_runner import AdaptedDSLRunner

    config = yaml.safe_load(yaml.safe_dump(adapter.export_pipeline(query)))
    for name, value in inputs.items():
        if name in config["datasets"]:
            config["datasets"][name]["path"] = (
                value.to_dict("records")
                if isinstance(value, pd.DataFrame)
                else [{"value": value}]
            )
    runner = AdaptedDSLRunner(config)
    bind_frames(
        runner,
        {
            name: value
            for name, value in inputs.items()
            if name in config["datasets"] and isinstance(value, pd.DataFrame)
        },
    )
    result, _ = runner.run()
    return result


def test_native_schema_preserves_declared_state() -> None:
    from docetl.operations.utils.validation import convert_val, validate_output_types

    schema = {
        "type": "object",
        "properties": {
            "Count": {"type": ["integer", "null"], "minimum": 0},
            "Names": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["Count", "Names"],
        "additionalProperties": False,
    }
    original = deepcopy(schema)
    validate_state_schema(schema)
    assert convert_val(schema) == original
    assert schema == original
    assert validate_output_types(
        {"state": {"Count": None, "Names": ["Ada"]}}, {"state": schema}
    )[0]
    assert not validate_output_types(
        {"state": {"Count": -1, "Names": ["Ada"]}}, {"state": schema}
    )[0]
    assert not validate_output_types(
        {"state": {"Count": True, "Names": ["Ada"]}}, {"state": schema}
    )[0]
    assert convert_val("list[int]") == {"type": "array", "items": {"type": "integer"}}


def test_native_parser_does_not_invent_typed_state() -> None:
    from litellm import ModelResponse
    from docetl.operations.utils.validation import validate_output_types
    from agent_memory.adapters.docetl.context import DocetlExecutionContext

    schema = {
        "state": {"type": "string"},
        "result": object_schema({"answer": {"type": "string"}}),
    }
    response = ModelResponse(
        model="openai/canned-model",
        choices=[
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "answer",
                            "type": "function",
                            "function": {
                                "name": "send_output",
                                "arguments": '{"result":{"answer":"kept"}}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    )
    api = DocetlExecutionContext().handle.api
    answer = api.parse_llm_response(response, schema)[0]
    assert "state" not in answer
    assert not validate_output_types(answer, schema)[0]


@pytest.mark.parametrize("membership", ["single", "multiple"])
def test_partition_memberships_and_restore(membership: str) -> None:
    source = am.Source({"message": "Text", "tenant": "Partition", "at": "Time"})
    query = source.sem_groupby(
        instruction="Group messages",
        partition_by="tenant",
        membership=membership,
    )
    rows = [{"record": 0, "group": 0}, {"record": 1, "group": 0}]
    if membership == "multiple":
        rows.append({"record": 0, "group": 1})
    with canned_model(map_answers={"rows": rows}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        flow = am.SemanticDataflow(source=source, views={"g": query}, adapter=adapter)
        data = pd.DataFrame(
            {
                "message": ["same"] * 4,
                "tenant": ["a", "a", "b", "b"],
                "at": [pd.Timestamp("2026-01-01"), None] * 2,
            }
        )
        flow.apply(data)
        result = flow.view("g")
        assert result[RECORD_ID].nunique() == 4
        assert len(result) == (4 if membership == "single" else 6)
        assert result.groupby(GROUP_ID).tenant.nunique().eq(1).all()
        # Full query export uses one complete partition per Map input.
        direct = adapter.execute(query.expr, {"log": data})
        pd.testing.assert_frame_equal(
            exported(adapter, query.expr, {"log": data}).frame, direct
        )
        aggregate = query.sem_agg(
            input_cols=["message"],
            output_cols=["summary"],
            instruction="Summarize",
        )
        reduced = adapter.execute(aggregate.expr, {"log": data})
        assert len(reduced) == (2 if membership == "single" else 4)
        assert exported(adapter, aggregate.expr, {"log": data}) == reduced.to_dict(
            "records"
        )
        count = len(endpoint.requests)
        assert adapter.execute(query.expr, {"log": data.iloc[:0]}).empty
        assert exported(adapter, query.expr, {"log": data.iloc[:0]}) == []
        assert len(endpoint.requests) == count
        restored = am.SemanticDataflow(
            source=source, views={"g": query}, adapter=adapter
        )
        restored.restore_state(flow.snapshot_state())
        pd.testing.assert_frame_equal(restored.view("g"), result)


def test_composable_aggregate_keeps_old_output_and_new_input(monkeypatch) -> None:
    source = am.Source({"message": "Text"})
    query = source.sem_agg(
        input_cols=["message"], output_cols=["summary"], instruction="Summarize"
    )
    with canned_model(map_answers={"summary": "retained"}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        compare_maintenance(monkeypatch, adapter)
        flow = am.SemanticDataflow(
            source=source,
            views={"out": query},
            adapter=adapter,
            rules=DifferentialRules(sem_agg_rule="agg-composable"),
        )
        flow.apply(pd.DataFrame({"message": ["old raw"]}))
        flow.apply(pd.DataFrame({"message": ["fresh raw"]}))
        assert flow.view("out").summary.tolist() == ["retained"]
        prompt = str(endpoint.requests[-1]["messages"])
        assert "retained" in prompt and "fresh raw" in prompt
        assert "old raw" not in prompt


def test_global_aggregate_does_not_infer_grouping_from_column() -> None:
    source = am.Log({"message": "Text", GROUP_ID: "Business column"})
    query = source.sem_agg(
        input_cols=["message"], output_cols=["summary"], instruction="Summarize"
    )
    with canned_model(map_answers={"summary": "all"}) as endpoint:
        result = build_docetl_adapter(endpoint.base_url).execute(
            query.expr,
            {"log": pd.DataFrame({"message": ["a", "b"], GROUP_ID: ["x", "y"]})},
        )
        assert result.summary.tolist() == ["all"]


def payload(raw: str) -> dict:
    prompt = next(
        message["content"]
        for message in json.loads(raw)["messages"]
        if "Input: " in message.get("content", "")
    )
    return json.JSONDecoder().raw_decode(prompt.split("Input: ", 1)[1])[0]


def compare_maintenance(monkeypatch, adapter):
    """Capture actual runtime calls, not hand-authored maintenance queries."""
    calls = []
    original = adapter.execute

    def execute(query, inputs):
        result = original(query, inputs)
        if query.op in {
            "semantic_composable_update",
            "semantic_stateful_update",
            "semantic_stateful_finalize",
        }:
            got = exported(adapter, query, inputs)
            assert got == result.to_dict("records")
            calls.append((query, dict(inputs), result.copy()))
        return result

    monkeypatch.setattr(adapter, "execute", execute)
    return calls


@pytest.mark.parametrize(
    "state_schema,initial,mode",
    [
        ({"type": ["integer", "null"], "minimum": 0}, None, "tools"),
        ({"type": "array", "items": {"type": "string"}}, ["Ada"], "structured_output"),
        (
            object_schema({"Count": {"type": "integer", "minimum": 0}}),
            {"Count": 2},
            "tools",
        ),
    ],
)
def test_stateful_aggregate_full_query_and_updates(
    monkeypatch, state_schema, initial, mode
) -> None:
    source = am.Source({"message": "Text", "tenant": "Partition"})
    query = source.group_by("tenant").sem_agg(
        input_cols=["message"], output_cols=["answer"], instruction="Summarize"
    )
    plan = am.MaintenancePlan.bind(
        query,
        {
            "rule": "agg-state",
            "state_schema": {"value": state_schema, "membership": None},
            "maintenance_instruction": "Maintain the declared state",
            "rationale": "Offline fixture",
        },
    )
    with canned_model(
        map_answers={"result": {"answer": "kept"}, "state": initial}
    ) as endpoint:
        adapter = build_docetl_adapter(
            endpoint.base_url,
            model="openai/gpt-4o-mini",
            config=DocetlExecutionConfig(
                lm_api_base=endpoint.base_url, output_mode=mode
            ),
        )
        calls = compare_maintenance(monkeypatch, adapter)
        rules = DifferentialRules(maintenance_plans=(plan,))
        flow = am.SemanticDataflow(
            source=source, views={"v": query}, adapter=adapter, rules=rules
        )
        flow.apply(pd.DataFrame({"message": ["a", "b"], "tenant": ["x", "y"]}))
        snap = flow.snapshot_state()
        restored = am.SemanticDataflow(
            source=source, views={"v": query}, adapter=adapter, rules=rules
        )
        restored.restore_state(snap)
        restored.apply(pd.DataFrame({"message": ["c"], "tenant": ["x"]}))
        assert restored.view("v").answer.tolist() == ["kept", "kept"]
        update, bindings, previous = next(
            c for c in reversed(calls) if c[0].op == "semantic_stateful_update"
        )
        assert payload(json.dumps(endpoint.requests[-1]))["Previous state"] == initial
        # A real retraction rebuilds only that scope; an empty scope is removed.
        parent = update.params["parent"]
        changed = dict(bindings)
        removed = bindings[parent].loc[bindings[parent].tenant == "x"]
        changed[parent] = bindings[parent].loc[bindings[parent].tenant == "y"]
        changed[parent + "__inserted"] = removed.iloc[:0]
        changed[parent + "__retracted"] = removed
        changed[update.params["previous"]] = previous
        rebuild = dict(changed)
        rebuild[parent] = bindings[parent].drop(index=removed.index[:1])
        rebuild[parent + "__retracted"] = removed.iloc[:1]
        rebuilt = adapter.execute(update, rebuild)
        assert len(rebuilt) == 2
        request = payload(json.dumps(endpoint.requests[-1]))
        assert request["Previous state"] is None
        assert request["Previous result"] is None
        assert request["New inputs"] == [{"message": "c"}]
        before = len(endpoint.requests)
        result = adapter.execute(update, changed)
        assert len(result) == 1
        assert len(endpoint.requests) == before


def test_composable_group_target_rejected_before_direct_or_exported_call(monkeypatch) -> None:
    source = am.Source({"message": "Text"})
    query = source.sem_groupby(
        instruction="Group by subject", membership="multiple", C=2
    )
    with canned_model(map_answers={"rows": [{"record": 0, "group": 0}]}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        execute = adapter.execute
        calls = []

        def capture(task, inputs):
            if task.op == "semantic_composable_update":
                calls.append((task, dict(inputs)))
            return execute(task, inputs)

        monkeypatch.setattr(adapter, "execute", capture)
        flow = am.SemanticDataflow(
            source=source,
            views={"g": query},
            adapter=adapter,
            rules=DifferentialRules(sem_groupby_rule="group-composable"),
        )
        with pytest.raises(ValueError, match="fewer records than target C"):
            flow.apply(pd.DataFrame({"message": ["one"]}))
        assert not endpoint.requests
        task, inputs = calls[-1]
        with pytest.raises(ValueError, match="fewer records than target C"):
            exported(adapter, task, inputs)
        assert not endpoint.requests


@pytest.mark.parametrize("rule", ["group-composable", "group-state"])
@pytest.mark.parametrize("membership", ["single", "multiple"])
def test_group_maintenance_full_query_and_updates(
    monkeypatch, rule, membership
) -> None:
    source = am.Source({"message": "Text", "tenant": "Partition"})
    query = source.sem_groupby(
        instruction="Group by subject",
        input_cols=["message"],
        partition_by="tenant",
        membership=membership,
    )

    def state(raw):
        data = payload(raw)
        prior = data["Previous state"]
        items = [] if prior is None else list(prior["Items"])
        items.extend({"Ids": [row["record_id"]]} for row in data["New inputs"])
        return {"Items": items}

    answers = {
        "rows": lambda raw: [
            {"record": row["record"], "group": 0} for row in payload(raw)["records"]
        ],
        "is_match": True,
        "selected_right_ids": [0],
        "state": state,
        "assignments": lambda raw: [
            {"object": i, "group": 0} for i in range(len(state(raw)["Items"]))
        ],
    }
    plans = ()
    if rule == "group-state":
        plans = (
            am.MaintenancePlan.bind(
                query,
                {
                    "rule": rule,
                    "state_schema": {
                        "value": object_schema(
                            {
                                "Items": {
                                    "type": "array",
                                    "items": object_schema(
                                        {
                                            "Ids": {
                                                "type": "array",
                                                "items": {"type": "string"},
                                            },
                                        }
                                    ),
                                }
                            }
                        ),
                        "membership": {"objects": "Items", "record_ids": "Ids"},
                    },
                    "maintenance_instruction": "Keep record identities",
                    "rationale": "Offline fixture",
                },
            ),
        )
    rules = DifferentialRules(
        sem_groupby_rule=rule if not plans else "group-fallback",
        maintenance_plans=plans,
    )
    with canned_model(map_answers=answers) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        calls = compare_maintenance(monkeypatch, adapter)
        flow = am.SemanticDataflow(
            source=source, views={"g": query}, adapter=adapter, rules=rules
        )
        flow.apply(pd.DataFrame({"message": ["same", "other"], "tenant": ["x", "y"]}))
        before = flow.view("g")
        restored = am.SemanticDataflow(
            source=source, views={"g": query}, adapter=adapter, rules=rules
        )
        restored.restore_state(flow.snapshot_state())
        restored.apply(pd.DataFrame({"message": ["same"], "tenant": ["x"]}))
        result = restored.view("g")
        assert len(result) == 3 and result[RECORD_ID].nunique() == 3
        assert set(result[GROUP_ID]) == set(before[GROUP_ID])
        assert result.groupby(GROUP_ID).tenant.nunique().eq(1).all()
        update, bindings, previous = next(
            c for c in reversed(calls) if c[0].op != "semantic_stateful_finalize"
        )
        parent = update.params["parent"]
        removed = bindings[parent].iloc[:1]
        changed = {
            **bindings,
            parent: bindings[parent].drop(index=removed.index),
            parent + "__inserted": removed.iloc[:0],
            parent + "__retracted": removed,
            update.params["previous"]: previous,
        }
        request_count = len(endpoint.requests)
        rebuilt = adapter.execute(update, changed)
        assert len(rebuilt) == 2
        assert (
            len(endpoint.requests) - request_count == 2
        )  # direct and exported, no join during rebuild


@pytest.mark.parametrize("rule", ["agg-composable", "agg-state"])
def test_multiple_aggregates_keep_distinct_outputs(monkeypatch, rule: str) -> None:
    source = am.Source({"message": "Text", "tenant": "Partition"})
    query = source.group_by("tenant").agg(
        am.sem_agg(
            input_cols=["message"], output_cols=["summary"], instruction="Summarize"
        ),
        am.sem_agg(
            input_cols=["message"], output_cols=["detail"], instruction="Describe"
        ),
    )
    plans = (
        tuple(
            am.MaintenancePlan.bind(
                query,
                {
                    "rule": rule,
                    "state_schema": {"value": {"type": "integer"}, "membership": None},
                    "maintenance_instruction": "Count the records",
                    "rationale": "Offline fixture",
                },
                aggregate_index=i,
            )
            for i in range(2)
        )
        if rule == "agg-state"
        else ()
    )
    rules = DifferentialRules(sem_agg_rule="agg-composable", maintenance_plans=plans)
    answers = {
        "summary": "brief",
        "detail": "long",
        "state": 1,
        "result": lambda raw: (
            {"summary": "brief"} if "Summarize" in raw else {"detail": "long"}
        ),
    }
    with canned_model(map_answers=answers) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        compare_maintenance(monkeypatch, adapter)
        flow = am.SemanticDataflow(
            source=source, views={"v": query}, adapter=adapter, rules=rules
        )
        flow.apply(pd.DataFrame({"message": ["one"], "tenant": ["x"]}))
        flow.apply(pd.DataFrame({"message": ["two"], "tenant": ["x"]}))
        assert flow.view("v").to_dict("records") == [
            {"tenant": "x", "summary": "brief", "detail": "long"}
        ]


def test_invalid_state_does_not_commit(monkeypatch) -> None:
    source = am.Source({"message": "Text"})
    query = source.sem_agg(
        input_cols=["message"], output_cols=["answer"], instruction="Summarize"
    )
    plan = am.MaintenancePlan.bind(
        query,
        {
            "rule": "agg-state",
            "state_schema": {
                "value": {"type": "integer", "minimum": 0},
                "membership": None,
            },
            "maintenance_instruction": "Count records",
            "rationale": "Offline fixture",
        },
    )

    def state(raw: str) -> int:
        return -1 if payload(raw)["Previous state"] is not None else 1

    with canned_model(
        map_answers={"result": {"answer": "valid"}, "state": state}
    ) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        calls = compare_maintenance(monkeypatch, adapter)
        flow = am.SemanticDataflow(
            source=source,
            views={"v": query},
            adapter=adapter,
            rules=DifferentialRules(maintenance_plans=(plan,)),
        )
        flow.apply(pd.DataFrame({"message": ["one"]}))
        before = flow.snapshot_state()
        query, bindings, old = next(
            c for c in calls if c[0].op == "semantic_stateful_update"
        )
        bindings[query.params["previous"]] = old
        with pytest.raises(RuntimeError, match="valid output"):
            exported(adapter, query, bindings)
        with pytest.raises(RuntimeError, match="valid output"):
            flow.apply(pd.DataFrame({"message": ["two"]}))
        assert flow.snapshot_state()["next_occurrence"] == before["next_occurrence"]
        assert flow.view("v").answer.tolist() == ["valid"]


@pytest.mark.parametrize("rule", ["agg-composable", "agg-state"])
def test_maintenance_agrees_between_backends(rule: str) -> None:
    source = am.Source({"message": "Text"})
    query = source.sem_agg(
        input_cols=["message"],
        output_cols=["summary"],
        instruction="Summarize",
    )
    plans = ()
    answers = {"summary": "kept"}
    if rule == "agg-state":
        plans = (
            am.MaintenancePlan.bind(
                query,
                {
                    "rule": rule,
                    "state_schema": {"value": {"type": "integer"}, "membership": None},
                    "maintenance_instruction": "Maintain state",
                    "rationale": "Offline fixture",
                },
            ),
        )
        answers = {"result": {"summary": "kept"}, "state": 1}
    rules = DifferentialRules(sem_agg_rule="agg-composable", maintenance_plans=plans)
    with canned_model(map_answers=answers) as endpoint:
        results = []
        for adapter in build_adapters(endpoint.base_url):
            flow = am.SemanticDataflow(
                source=source, views={"v": query}, adapter=adapter, rules=rules
            )
            flow.apply(pd.DataFrame({"message": ["one"]}))
            flow.apply(pd.DataFrame({"message": ["two"]}))
            results.append(flow.view("v"))
        pd.testing.assert_frame_equal(*results)
        assert results[0].to_dict("records") == [{"summary": "kept"}]
