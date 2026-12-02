"""New maintenance queries through compilation, native search and normal updates."""

from copy import deepcopy
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

import agent_memory as am
from adapter_support import build_docetl_adapter, canned_model
from agent_memory.adapters.docetl.adapter import DocetlAdapter
from agent_memory.adapters.docetl.compiled import MOAR, compilation_queries
from agent_memory.adapters.docetl.frame_result import bind_frame_result
from agent_memory.adapters.docetl.moar_graph import CandidateGraph
from agent_memory.adapters.docetl.moar_evaluation import EvaluationSample, SampleEvaluation
from agent_memory.adapters.docetl.moar_search import AdaptedSearch
from agent_memory.adapters.docetl.records import FrameRecords
from agent_memory.maintenance import object_schema
from agent_memory.planner.rules import DifferentialRules
from moar_test_support import offline, reply  # noqa: F401


def maintenance_case(rule: str) -> tuple[type[am.Memory], DifferentialRules]:
    """Use public declarations, not hand-built maintenance query nodes."""
    class Groups(am.Memory):
        log = am.Log({"message": "Text", "tenant": "Partition"})
        view = log.sem_groupby(
            input_cols=["message"], instruction="Group by subject",
            partition_by="tenant", membership="single",
        )

    class Summary(am.Memory):
        log = am.Log({"message": "Text", "tenant": "Partition"})
        view = log.group_by("tenant").sem_agg(
            input_cols=["message"], instruction="Summarize", output_cols=["answer"],
        )

    policy = Groups if rule.startswith("group-") else Summary
    if rule.endswith("state"):
        value = object_schema({"Items": {
            "type": "array", "items": object_schema({
                "Ids": {"type": "array", "items": {"type": "string"}},
            }),
        }}) if policy is Groups else object_schema({
            "Facts": {"type": "array", "items": {"type": "string"}},
        })
        plan = am.MaintenancePlan.bind(policy.view, {
            "rule": rule,
            "state_schema": {
                "value": value,
                "membership": {"objects": "Items", "record_ids": "Ids"}
                if policy is Groups else None,
            },
            "maintenance_instruction": "Retain the supplied records in state",
            "rationale": "Offline integration fixture",
        })
        rules = DifferentialRules(maintenance_plans=(plan,))
    elif rule == "agg-composable":
        plan = am.MaintenancePlan.bind(policy.view, {
            "rule": rule, "state_schema": None, "maintenance_instruction": None,
            "rationale": "Offline integration fixture",
        })
        rules = DifferentialRules(maintenance_plans=(plan,))
    else:
        rules = DifferentialRules(sem_groupby_rule=rule)
    return policy, rules


@pytest.mark.parametrize("rule", [
    "group-fallback", "group-composable", "group-state", "agg-composable", "agg-state",
])
def test_actual_maintenance_queries_are_enumerated(rule: str) -> None:
    policy, rules = maintenance_case(rule)
    logical = policy.differentiate_policy(rules=rules)
    calls = compilation_queries(logical)
    for node in logical.nodes.values():
        if node.execution_kind == "semantic_fallback":
            assert any(call.query == node.query for call in calls)
        elif node.execution_kind in {"semantic_composable", "semantic_stateful"}:
            assert any(call.query == node.maintenance_query for call in calls)
            assert not any(call.query == node.query for call in calls)


def test_binding_preserves_frames_records_and_scalar() -> None:
    frame = pd.DataFrame({
        "n": pd.array([2**53 + 1, None], dtype="Int64"), "state": [{"facts": ["old"]}, None],
        "boxed": pd.array([1, 2], dtype=object),
    }, index=pd.Index([101, 509]))
    values = {"table": frame, "rows": [{"text": "same"}, {"text": "same"}], "generation": "g:17"}
    datasets = {name: SimpleNamespace(path=[]) for name in values}
    runner = SimpleNamespace(config={}, _native=SimpleNamespace(pipeline=SimpleNamespace(datasets=datasets)))
    assert bind_frame_result(runner, values) is None
    pd.testing.assert_frame_equal(datasets["table"].path.frame, frame)
    assert datasets["rows"].path == values["rows"]
    assert datasets["generation"].path == [{"value": "g:17"}]
    datasets["rows"].path[0]["text"] = "changed"
    datasets["table"].path.frame.iloc[0, 0] = 0
    datasets["table"].path.frame.iloc[0, 1]["facts"].append("changed")
    assert values["rows"][0]["text"] == "same"
    assert frame.iloc[0, 0] == 2**53 + 1
    assert frame.iloc[0, 1] == {"facts": ["old"]}


@pytest.mark.parametrize("rule,action,field", [
    ("group-composable", "group_membership_inputs", "partition"),
    ("group-state", "state_inputs", "task_id"),
    ("agg-composable", "previous_reduce_inputs", None),
])
def test_new_task_identities_use_existing_candidate_checks(rule: str, action: str, field: str | None) -> None:
    policy, rules = maintenance_case(rule)
    task = next(c for c in compilation_queries(policy.differentiate_policy(rules=rules))
                if c.query.op in {"semantic_composable_update", "semantic_stateful_update"})
    config = DocetlAdapter().export_pipeline(task.query)
    graph = CandidateGraph(config)
    graph.executable()
    producer = next(op for op in config["operations"] if op.get("action") == action)
    field = field or producer["key"]
    step = next(s for s in config["pipeline"]["steps"] if producer["name"] in s["operations"])
    consumer = next(s for s in config["pipeline"]["steps"] if s.get("input") == step["name"])
    target = consumer["operations"][0]
    assert field in graph.input_identities()[target]
    altered = deepcopy(config)
    op = next(op for op in altered["operations"] if op["name"] == target)
    op["output"]["schema"][field] = "string"
    with pytest.raises(ValueError, match="identity"):
        CandidateGraph(altered).executable()


def task_payload(raw: str) -> dict:
    """Read the task actually delivered to the simulated provider."""
    for message in json.loads(raw)["messages"]:
        if "Input: " in message.get("content", ""):
            return json.loads(message["content"].split("Input: ", 1)[1].split("\n", 1)[0])
    raise AssertionError("missing task input")


def state_answer(raw: str) -> dict:
    data = task_payload(raw)
    previous = data["Previous state"]
    if "Member binding" in data:
        items = [] if previous is None else list(previous["Items"])
        items.extend({"Ids": [row["record_id"]]} for row in data["New inputs"])
        return {"Items": items}
    facts = [] if previous is None else list(previous["Facts"])
    return {"Facts": facts + [row["message"] for row in data["New inputs"]]}


@pytest.mark.parametrize("rule,split", [
    ("group-fallback", False), ("group-composable", False), ("group-state", False),
    ("agg-composable", False), ("agg-state", False), ("group-state", True),
])
def test_compile_search_then_add_restore_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rule: str, split: bool,
) -> None:
    policy, rules = maintenance_case(rule)
    logical = policy.differentiate_policy(rules=rules)
    task = next(c for c in compilation_queries(logical) if
                c.query.op in {"sem_groupby", "semantic_composable_update", "semantic_stateful_update"})

    def price(response: Any) -> float:
        response._completion_cost = 0.0625 if response.model == "canned-alternative" else 0.125
        return response._completion_cost

    monkeypatch.setattr("docetl.operations.utils.api.completion_cost", price)
    answers = {
        "rows": lambda raw: [{"record": r["record"], "group": 0} for r in task_payload(raw)["records"]],
        "is_match": True, "selected_right_ids": [0], "answer": "kept",
        "state": state_answer, "result": {"answer": "kept"},
        "assignments": lambda raw: [{"object": i, "group": 0} for i in range(len(state_answer(raw)["Items"]))],
        "draft": "prepared",
    }
    with canned_model(map_answers=answers) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        config = adapter.export_pipeline(task.query)
        target = next(op["name"] for op in config["operations"] if op["type"] in {"am_map", "map", "reduce"})
        samples = []
        execute = adapter.execute

        def capture(query: Any, inputs: dict) -> pd.DataFrame:
            result = execute(query, inputs)
            if query == task.query:
                samples.append(EvaluationSample(str(len(samples)), deepcopy(inputs), {
                    "expected": json.loads(json.dumps(FrameRecords(result), default=str)),
                }))
            return result

        with patch.object(adapter, "execute", side_effect=capture):
            direct = policy(adapter=adapter, rules=rules)
            for _ in range(2):
                direct.add({"message": "same", "tenant": "x"})
        assert len(samples) == 2
        samples = [EvaluationSample(s.name, {k: v for k, v in s.inputs.items() if k in config["datasets"]}, s.evidence)
                   for s in samples]
        scored = []

        def score(sample: EvaluationSample, rows: list[dict]) -> dict:
            assert rows == sample.evidence["expected"]
            scored.append(sample.name)
            return {"exact": 1.0}

        evaluation = SampleEvaluation(samples, score, "exact")
        expanded = []
        searches = []
        expansion_prompt = AdaptedSearch._expansion_prompt

        def prompt(self: AdaptedSearch, node: Any, options: list, goal: str) -> tuple[str, str]:
            searches.append(self)
            expanded.append(node)
            return expansion_prompt(self, node, options, goal)

        def choice(**kwargs: Any) -> Any:
            if split and len(expanded) == 1:
                return reply({"directive": "chaining", "operators": [target]})
            name = "draft_step" if "draft_step" in expanded[-1].op_dict else target
            return reply({"directive": "change model cost", "operators": [name]})

        op = next(op for op in config["operations"] if op["name"] == target)
        with (
            patch.object(AdaptedSearch, "_expansion_prompt", prompt),
            patch("docetl.moar.MOARSearch.litellm.completion",
                  side_effect=choice) as choose,
            patch("docetl.reasoning_optimizer.directives.change_model_cost.completion",
                  return_value=reply({"model": "openai/canned-alternative"})) as propose,
            patch("docetl.reasoning_optimizer.directives.chaining.completion", return_value=reply({
                "new_ops": [
                    {"name": "draft_step", "prompt": "Read {{ input.payload }}", "output_keys": ["draft"]},
                    {"name": "finish", "prompt": op["prompt"], "output_keys": list(op["output"]["schema"])},
                ],
            })) as chain,
        ):
            compiled = am.compile(policy, adapter=adapter, rules=rules, optimization=MOAR(
                planning_model="offline-planner",
                models=["openai/canned-model", "openai/canned-alternative"],
                evaluation=lambda item: evaluation if item.query == task.query else None,
                output_dir=tmp_path / "compile",
                strategies=["change_model_cost", "chaining"] if split else ["change_model_cost"],
                initialize_models=False, max_iterations=2 if split else 1, goal="cost",
            ))
            if split:
                # Exercise continuation explicitly, without depending on UCB
                # choosing this more expensive branch within a short search.
                search = searches[0]
                split_node = next(child for child in search.root.children if "draft_step" in child.op_dict)
                (child,) = search.expand(split_node, "cost")
                cost, quality = search.simulate(child)
                assert cost > 0 and quality == 1.0
                assert not search.failures
            expected_scores = ["0", "1"] * (4 if split else 2)
            assert scored == expected_scores
            if split:
                chain.assert_called_once()
                assert "draft_step" in expanded[2].op_dict
                child = expanded[2].children[0]
                assert child.op_dict["draft_step"]["model"] == "openai/canned-alternative"
                assert set(child.sample_operation_inputs) == {"0", "1"}
            selected = next(op for op in compiled._plans[task.query]["operations"] if op["name"] == target)
            assert selected["model"] == "openai/canned-alternative"
            choose.side_effect = propose.side_effect = AssertionError("online search")
            original_execute = compiled._adapter.execute

            def unprepared(query: Any, inputs: dict) -> pd.DataFrame:
                assert query != task.query, "prepared query fell back"
                return original_execute(query, inputs)

            monkeypatch.setattr(compiled._adapter, "execute", unprepared)
            start = len(endpoint.requests)
            memory = policy(adapter=compiled, rules=rules)
            for _ in range(2):
                memory.add({"message": "same", "tenant": "x"})
            pd.testing.assert_frame_equal(memory._runtime._state["view"], direct._runtime._state["view"])
            saved = pickle.loads(pickle.dumps(memory._runtime.snapshot_state()))
            restored = policy(adapter=compiled, rules=rules)
            before = len(endpoint.requests)
            restored._runtime.restore_state(saved)
            assert len(endpoint.requests) == before
            restored.add({"message": "new", "tenant": "y"})
            result = restored._runtime._state["view"]
            assert set(result.tenant) == {"x", "y"}
            if rule.startswith("group-"):
                assert result.message.tolist() == ["same", "same", "new"]
            else:
                assert result.answer.tolist() == ["kept", "kept"]
            assert sum(r["model"] == "canned-alternative" for r in endpoint.requests[start:]) >= 3
            assert choose.call_count == (3 if split else 1)
            assert propose.call_count == (2 if split else 1)
            assert scored == expected_scores
