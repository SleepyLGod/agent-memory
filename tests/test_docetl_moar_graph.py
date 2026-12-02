"""Offline contracts for native MOAR rewrites of exported dependency graphs."""

from copy import deepcopy

import pytest

pytest.importorskip("am_docetl_runner")

from am_docetl_runner import AdaptedDSLRunner
from adapter_support import build_docetl_adapter, canned_model
from moar_test_support import graph, graph_offline as graph_offline
from agent_memory import Log
from agent_memory.adapters.docetl.moar_graph import CandidateGraph
from adapter_support import topk_backend as topk_backend


def test_runner_sequences() -> None:
    from am_docetl_runner import AdaptedDSLRunner

    cfg = graph()
    cfg["pipeline"]["steps"] = [
        {"name": "last", "input": "raw", "operations": ["a", "b"]}
    ]
    original = deepcopy(cfg)
    runner = AdaptedDSLRunner(cfg)
    rows, _ = runner.run()
    assert rows == [{"x": 1, "a": 2, "b": 3}] * 2
    assert cfg == original


def test_replace_linear_chain() -> None:
    cfg = graph()
    original = deepcopy(cfg)
    candidate = CandidateGraph(cfg)
    fused = {
        "name": "fused",
        "type": "code_map",
        "code": "def transform(row):\n    return {**row, 'a': 2, 'b': 3}",
    }
    result = candidate.replace(["a", "b"], [fused])
    assert result["pipeline"]["steps"] == [
        {"name": "last", "input": "raw", "operations": ["fused"]}
    ]
    assert cfg == original


def test_fusion_rejects_shared_intermediate() -> None:
    cfg = graph()
    cfg["operations"].append(dict(cfg["operations"][1], name="observe"))
    cfg["pipeline"]["steps"].append(
        {"name": "observer", "input": "first", "operations": ["observe"]}
    )
    with pytest.raises(ValueError, match="shared|multiple"):
        CandidateGraph(cfg).replace(
            ["a", "b"],
            [dict(cfg["operations"][0], name="fused"), cfg["operations"][-1]],
        )


def test_shared_result_is_computed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from docetl.operations.code_operations import CodeMapOperation

    cfg = graph()
    cfg["operations"].append(
        {
            "name": "collect",
            "type": "am_rows",
            "action": "concat",
            "schemas": [["x", "a"], ["x", "a"]],
            "params": {},
        }
    )
    cfg["pipeline"]["steps"].append(
        {
            "name": "output",
            "inputs": {"p0": "first", "p1": "last"},
            "operations": ["collect"],
        }
    )
    counts = []
    execute = CodeMapOperation.execute

    def track(self, *args, **kwargs):
        counts.append(self.config["name"])
        return execute(self, *args, **kwargs)

    monkeypatch.setattr(CodeMapOperation, "execute", track)
    runner = AdaptedDSLRunner(cfg)
    rows, _ = runner.run()
    assert len(rows) == 4
    assert counts == ["a", "b"]
    assert runner.total_cost == 0


@pytest.mark.parametrize(
    "fault,match",
    [
        ("missing", "unknown"),
        ("cycle", "cycle"),
        ("ports", "ports"),
        ("duplicate", "duplicate"),
    ],
)
def test_graph_rejects_invalid_dependencies(fault: str, match: str) -> None:
    from am_docetl_runner import AdaptedDSLRunner

    cfg = graph()
    if fault == "missing":
        cfg["pipeline"]["steps"][0]["input"] = "absent"
    elif fault == "cycle":
        cfg["pipeline"]["steps"][0]["input"] = "last"
    elif fault == "ports":
        step = cfg["pipeline"]["steps"][0]
        step["inputs"] = {"source": step.pop("input")}
    else:
        cfg["operations"].append(deepcopy(cfg["operations"][0]))
    with pytest.raises(ValueError, match=match):
        AdaptedDSLRunner(cfg)


def test_empty_alias_keeps_requested_output() -> None:
    from am_docetl_runner import AdaptedDSLRunner

    cfg = graph()
    cfg["pipeline"]["steps"].append(
        {"name": "chosen", "input": "first", "operations": []}
    )
    rows, _ = AdaptedDSLRunner(CandidateGraph(cfg).executable()).run()
    assert rows == [{"x": 1, "a": 2}] * 2


@pytest.mark.parametrize("answer", [True, False, None])
def test_native_filter_roundtrip_is_strict(answer) -> None:
    from am_docetl_runner import AdaptedDSLRunner

    query = Log({"text": "string"}).sem_filter(instruction="Keep {text}?").expr
    with canned_model(map_answers={"keep_row": answer}) as endpoint:
        cfg = build_docetl_adapter(endpoint.base_url).export_pipeline(query)
        cfg["datasets"]["log"]["path"] = [{"text": "a"}, {"text": "a"}]
        original = deepcopy(cfg)
        candidate = CandidateGraph(cfg)
        assert any(
            op["type"] == "filter" for op in candidate.optimizer_config["operations"]
        )
        executable = candidate.executable()
        assert any(op["type"] == "am_filter" for op in executable["operations"])
        runner = AdaptedDSLRunner(executable)
        if answer is None:
            with pytest.raises((RuntimeError, ValueError)):
                runner.run()
        else:
            rows, _ = runner.run()
            assert rows == ([{"text": "a"}] * 2 if answer else [])
        assert cfg == original


def test_new_filter_without_identity_is_rejected() -> None:
    cfg = graph()
    cfg["operations"][0] = {
        "name": "a",
        "type": "filter",
        "prompt": "Keep {{ input.x }}?",
        "output": {"schema": {"keep": "bool"}},
    }
    with pytest.raises(ValueError, match="row identity"):
        CandidateGraph(cfg).executable()


@pytest.mark.parametrize("field,value", [("k", 2), ("keys", ["other"])])
def test_physical_topk_settings_are_not_frozen(field: str, value) -> None:
    cfg = graph()
    cfg["operations"][0] = {
        "name": "a",
        "type": "topk",
        "k": 1,
        "keys": ["x"],
        "method": "llm_compare",
    }
    cfg["operations"].insert(0, {
        "name": "prepare", "type": "am_rows", "action": "rank_inputs",
        "selected": ["x", "other"],
    })
    cfg["pipeline"]["steps"].insert(0, {
        "name": "prepared", "inputs": {"source": "raw"}, "operations": ["prepare"],
    })
    cfg["pipeline"]["steps"][1]["input"] = "prepared"
    candidate = CandidateGraph(cfg)
    operations = candidate.optimizer_config["operations"]
    next(op for op in operations if op["name"] == "a")[field] = value
    result = candidate.replace(["a"], operations)
    assert next(op for op in result["operations"] if op["name"] == "a")[field] == value


def test_fusion_requires_graph_adjacency() -> None:
    cfg = graph()
    cfg["pipeline"]["steps"][1]["input"] = "raw"
    with pytest.raises(ValueError, match="linear execution chain"):
        CandidateGraph(cfg).replace(
            ["a", "b"],
            [dict(cfg["operations"][0], name="fused")],
        )


def test_failed_sequence_does_not_publish_shared_output() -> None:
    from am_docetl_runner import AdaptedDSLRunner

    cfg = graph()
    cfg["operations"][1]["code"] = (
        "def transform(row):\n    raise ValueError('bad row')"
    )
    cfg["operations"][1]["skip_on_error"] = False
    cfg["pipeline"]["steps"] = [
        {"name": "last", "input": "raw", "operations": ["a", "b"]},
    ]
    runner = AdaptedDSLRunner(cfg)
    with pytest.raises(ValueError, match="bad row"):
        runner.run()
    assert "last" not in runner.datasets


@pytest.mark.parametrize("empty", [False, True])
def test_checked_join_keeps_named_inputs(empty: bool) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from agent_memory.policy.logical import QueryExpr
    from agent_memory.policy.relation import Relation
    from docetl.operations import get_operation
    from docetl.operations.equijoin import EquijoinOperation

    a, b = [
        Relation(
            QueryExpr("materialized_view", params={"name": n, "columns": ("text",)})
        )
        for n in ("a", "b")
    ]
    q = a.sem_join(
        b, instruction="Match {text:left} with {text:right}.", how="outer"
    ).expr
    with canned_model(map_answers={"is_match": False}) as endpoint:
        cfg = build_docetl_adapter(endpoint.base_url).export_pipeline(q)
        cfg["datasets"]["a"]["path"] = [] if empty else [{"text": "A"}, {"text": "B"}]
        cfg["datasets"]["b"]["path"] = [{"text": "C"}]
        cg = CandidateGraph(cfg)
        assert any(op["type"] == "equijoin" for op in cg.optimizer_config["operations"])
        executable = cg.executable()
        assert any(op["type"] == "am_equijoin" for op in executable["operations"])
        rows, _ = AdaptedDSLRunner(executable).run()
        assert len(rows) == (1 if empty else 3)
        assert rows[-1]["text:right"] == "C"
        assert get_operation("equijoin") is EquijoinOperation
        assert len(endpoint.requests) == (0 if empty else 2)


@pytest.mark.parametrize("bad", [False, True])
def test_checked_topk_roundtrip(topk_backend, bad: bool) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from docetl.operations.utils.llm import InvalidOutputError

    adapter, provider = topk_backend
    q = Log({"_rank": "string"}).sem_topk(instruction="Rank {_rank}", k=3).expr
    cfg = adapter.export_pipeline(q)
    cfg["datasets"]["log"]["path"] = [{"_rank": str(i)} for i in range(3)]
    cg = CandidateGraph(cfg)
    assert any(op["type"] == "topk" for op in cg.optimizer_config["operations"])
    if bad:
        provider.picks = None
        with pytest.raises(InvalidOutputError, match="Could not decode"):
            AdaptedDSLRunner(cg.executable()).run()
    else:
        actual, _ = AdaptedDSLRunner(cg.executable()).run()
        assert actual == [{"_rank": str(i)} for i in (2, 1, 0)]


@pytest.mark.parametrize("answer", [False, None])
def test_inserted_filter_is_also_checked(answer) -> None:
    from am_docetl_runner import AdaptedDSLRunner

    q = Log({"text": "string"}).sem_filter(instruction="Keep {text}?").expr
    with canned_model(
        map_answers={"keep_row": True, "second_verdict": answer}
    ) as endpoint:
        cfg = build_docetl_adapter(endpoint.base_url).export_pipeline(q)
        cfg["datasets"]["log"]["path"] = [{"text": "A"}]
        cg = CandidateGraph(cfg)
        ops = cg.optimizer_config["operations"]
        i = next(i for i, op in enumerate(ops) if op["type"] == "filter")
        target = ops[i]["name"]
        ops.insert(
            i + 1,
            {
                **ops[i],
                "name": "second",
                "output": {"schema": {"second_verdict": "bool"}},
            },
        )
        runner = AdaptedDSLRunner(cg.replace([target], ops))
        if answer is None:
            with pytest.raises((ValueError, RuntimeError)):
                runner.run()
        else:
            rows, _ = runner.run()
            assert rows == []


def test_physical_grouping_can_change_but_output_fields_are_required() -> None:
    cfg = graph()
    cfg["operations"] = [
        {
            "name": "a",
            "type": "reduce",
            "reduce_key": "g",
            "prompt": "Summarize {{ inputs }}",
            "output": {"schema": {"body": "string"}},
        }
    ]
    cfg["pipeline"]["steps"] = [{"name": "last", "input": "raw", "operations": ["a"]}]
    cg = CandidateGraph(cfg)
    changed = cg.replace(["a"], [{**cfg["operations"][0], "reduce_key": "other"}])
    assert changed["operations"][0]["reduce_key"] == "other"
    with pytest.raises(ValueError, match="output fields"):
        cg.replace(["a"], [{**cfg["operations"][0], "output": {"schema": {}}}])


def test_business_identity_like_name_is_not_reserved() -> None:
    q = (
        Log({"text": "string"})
        .sem_map(instruction="Read {text}.", output_cols={"left_id": "string"})
        .expr
    )
    with canned_model() as endpoint:
        cfg = build_docetl_adapter(endpoint.base_url).export_pipeline(q)
        cg = CandidateGraph(cfg)
        ops = cg.optimizer_config["operations"]
        target = next(op["name"] for op in ops if op["type"] == "map")
        assert cg.replace([target], ops) == cg.executable()


@pytest.mark.parametrize("prefix", ["ordinary", "renamed"])
def test_native_fusion_executes(prefix: str) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from docetl.reasoning_optimizer.directives.operator_fusion import (
        OperatorFusionDirective,
    )
    from docetl.reasoning_optimizer.instantiate_schemas import (
        OperatorFusionInstantiateSchema,
    )

    with canned_model(map_answers={"a": "A", "b": "B"}) as endpoint:
        cfg = build_docetl_adapter(endpoint.base_url).config.runner_config(
            "openai/canned-model"
        )
        cfg.update(graph())
        cfg["operations"] = [
            {
                "name": f"{prefix}_a",
                "type": "map",
                "prompt": "Read {{ input.x }}.",
                "output": {"schema": {"a": "string"}},
            },
            {
                "name": f"{prefix}_b",
                "type": "map",
                "prompt": "Read {{ input.a }}.",
                "output": {"schema": {"b": "string"}},
            },
        ]
        cfg["pipeline"]["steps"][0]["operations"] = [f"{prefix}_a"]
        cfg["pipeline"]["steps"][1]["operations"] = [f"{prefix}_b"]
        cg = CandidateGraph(cfg)
        target = [f"{prefix}_a", f"{prefix}_b"]
        ops = OperatorFusionDirective().apply(
            "openai/canned-model",
            cg.optimizer_config["operations"],
            target,
            OperatorFusionInstantiateSchema(
                fused_prompt="Read {{ input.x }} and provide a and b."
            ),
        )
        expected, _ = AdaptedDSLRunner(cfg).run()
        before = len(endpoint.requests)
        actual, _ = AdaptedDSLRunner(cg.replace(target, ops)).run()
        assert actual == expected
        assert len(endpoint.requests) - before == 2


@pytest.mark.parametrize("structured", [False, True])
def test_native_reduce_chaining_on_compiled_topics(structured: bool) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from am_docetl_runner.outputs import with_output_mode
    from docetl.reasoning_optimizer.directives.reduce_chaining import (
        ReduceChainingDirective,
    )
    from docetl.reasoning_optimizer.instantiate_schemas import (
        ReduceChainingInstantiateSchema,
    )
    from moar_test_support import topics_case

    q, old, fresh, answers = topics_case()
    first, prior = q.inputs[0].inputs
    delta = first.inputs[0].inputs[0]
    with canned_model(
        map_answers={**answers, "extracted": "use original fields"}
    ) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url, model="openai/gpt-4o-mini")
        cfg = adapter.export_pipeline(q)
        if structured:
            cfg = with_output_mode(cfg, "structured_output")
        cfg["datasets"] = {
            name: {"type": "memory", "path": data}
            for name, data in [
                (prior.params["name"], old),
                (delta.params["name"], fresh),
            ]
        }
        original = deepcopy(cfg)
        cg = CandidateGraph(cfg)
        op = next(
            op for op in cg.optimizer_config["operations"] if op["type"] == "reduce"
        )
        ops = ReduceChainingDirective().apply(
            "openai/gpt-4o-mini",
            cg.optimizer_config["operations"],
            op["name"],
            ReduceChainingInstantiateSchema(
                map_name="preprocess",
                map_prompt="Extract {{ input.body }}.",
                new_key="extracted",
                modified_reduce_prompt=op["prompt"],
            ),
        )
        import pandas as pd

        expected = adapter.execute(
            q,
            {
                name: pd.DataFrame(spec["path"])
                for name, spec in cfg["datasets"].items()
            },
        ).to_dict("records")
        split = len(endpoint.requests)
        baseline, _ = AdaptedDSLRunner(cg.executable()).run()
        assert baseline == expected
        assert len(endpoint.requests) - split == 16
        split = len(endpoint.requests)
        runner = AdaptedDSLRunner(cg.replace([op["name"]], ops))
        actual, _ = runner.run()
        assert actual == expected
        added = [
            req
            for req in endpoint.requests[split:]
            if "extracted" in (
                req["response_format"]["json_schema"]["schema"]["properties"]
                if structured else req["tools"][0]["function"]["parameters"]["properties"]
            )
        ]
        assert len(added) == 5
        assert len(endpoint.requests) - split == 21
        assert cfg == original


def test_capture_inputs_is_opt_in_and_records_inside_sequences() -> None:
    cfg = graph()
    cfg["pipeline"]["steps"] = [
        {"name": "final", "input": "raw", "operations": ["a", "b"]}
    ]
    original = deepcopy(cfg)
    plain = AdaptedDSLRunner(cfg)
    expected, _ = plain.run()
    runner = AdaptedDSLRunner(cfg, capture_inputs=True)
    actual, _ = runner.run()
    assert actual == expected == [{"x": 1, "a": 2, "b": 3}] * 2
    assert plain.operation_inputs == {}
    assert runner.operation_inputs == {
        "final/a": [{"x": 1}] * 2,
        "final/b": [{"x": 1, "a": 2}] * 2,
    }
    recorded = runner.operation_inputs["final/a"]
    assert isinstance(recorded, list)
    recorded[0]["x"] = 99
    assert actual[0]["x"] == 1 and cfg == original
    assert runner.total_cost == plain.total_cost == 0

def test_capture_failure_clears_partial_inputs() -> None:
    cfg = graph()
    cfg["operations"][1]["code"] = (
        "def transform(row):\n    raise ValueError('bad row')"
    )
    runner = AdaptedDSLRunner(cfg, capture_inputs=True)
    with pytest.raises(ValueError, match="bad row"):
        runner.run()
    assert runner.operation_inputs == {}

def test_capture_named_ports_and_empty_inputs() -> None:
    cfg = graph()
    cfg["datasets"] = {
        "new": {"type": "memory", "path": []},
        "old": {"type": "memory", "path": [{"x": 2**53 + 1}]},
    }
    cfg["operations"] = [
        {
            "name": "join_inputs",
            "type": "am_rows",
            "action": "concat",
            "schemas": [["x"], ["x"]],
            "params": {},
        }
    ]
    cfg["pipeline"]["steps"] = [
        {
            "name": "last",
            "inputs": {"p0": "new", "p1": "old"},
            "operations": ["join_inputs"],
        }
    ]
    runner = AdaptedDSLRunner(cfg, capture_inputs=True)
    actual, _ = runner.run()
    assert actual == [{"x": 2**53 + 1}]
    assert runner.operation_inputs["last/join_inputs"] == {"p0": [], "p1": actual}
