"""Replace named subgraphs without losing shared outputs or manufacturing dependencies."""

from copy import deepcopy
from unittest.mock import patch

import pytest

from agent_memory.adapters.docetl.moar_graph import CandidateGraph
from moar_test_support import graph, graph_offline as graph_offline


def shared_graph() -> dict:
    cfg = graph()
    cfg["operations"][1]["code"] = "def transform(row):\n    return {**row, 'a': 3}"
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
    return cfg


def test_branch_rename_does_not_change_candidate_boundary() -> None:
    cfg = shared_graph()
    cfg["operations"][:2] = [
        {"name": name, "type": "reduce", "reduce_key": key,
         "prompt": "Read {{ inputs }}", "output": {"schema": {"a": "string"}}}
        for name, key in (("a", "left_key"), ("b", "right_key"))
    ]
    cfg["pipeline"]["steps"][1]["input"] = "raw"
    steps = deepcopy(cfg["pipeline"]["steps"])
    steps[0]["name"] = "zzz"
    steps[-1]["inputs"]["p0"] = "zzz"
    rewritten = CandidateGraph(cfg).replace_subgraph(
        [step["name"] for step in cfg["pipeline"]["steps"]],
        cfg["operations"], steps, {"output": "output"},
    )
    assert rewritten["pipeline"]["steps"][-1]["inputs"] == {
        "p0": "zzz", "p1": "last",
    }


def test_explicit_shared_outputs_execute_once() -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from docetl.operations.code_operations import CodeMapOperation

    cfg = shared_graph()
    original = deepcopy(cfg)
    operations = [dict(op, name="new_" + op["name"]) for op in cfg["operations"][:2]]
    candidate = CandidateGraph(cfg).replace_subgraph(
        ["first", "last"],
        operations,
        [
            {"name": "new_first", "input": "raw", "operations": ["new_a"]},
            {"name": "new_last", "input": "new_first", "operations": ["new_b"]},
        ],
        {"first": "new_first", "last": "new_last"},
    )
    calls = []
    native = CodeMapOperation.execute

    def run(self, rows):
        calls.append(self.config["name"])
        return native(self, rows)

    with patch.object(CodeMapOperation, "execute", run):
        result, _ = AdaptedDSLRunner(candidate).run()
    assert result == [{"x": 1, "a": 2}] * 2 + [{"x": 1, "a": 3}] * 2
    assert calls == ["new_a", "new_b"]
    assert cfg == original


def test_missing_shared_output_fails_before_execution() -> None:
    cfg = shared_graph()
    with pytest.raises(ValueError, match="first"):
        CandidateGraph(cfg).replace_subgraph(
            ["first", "last"],
            [cfg["operations"][0]],
            [{"name": "replacement", "input": "raw", "operations": ["a"]}],
            {"last": "replacement"},
        )


def test_explicit_passthrough_proposal_is_not_an_equivalence_claim() -> None:
    from am_docetl_runner import AdaptedDSLRunner

    cfg = shared_graph()
    candidate = CandidateGraph(cfg).replace_subgraph(
        ["output"], [], [], {"output": "first"}
    )
    assert AdaptedDSLRunner(candidate).run()[0] == [{"x": 1, "a": 2}] * 2


def test_explicit_concat_proposal_preserves_its_declared_inputs() -> None:
    from am_docetl_runner import AdaptedDSLRunner

    cfg = graph()
    candidate = CandidateGraph(cfg).replace_subgraph(
            ["last"],
            [shared_graph()["operations"][-1]],
            [
                {
                    "name": "duplicated",
                    "inputs": {"p0": "first", "p1": "first"},
                    "operations": ["collect"],
                }
            ],
            {"last": "duplicated"},
    )
    assert AdaptedDSLRunner(candidate).run()[0] == [{"x": 1, "a": 2}] * 4


def test_named_inputs_keep_port_bindings() -> None:
    from am_docetl_runner import AdaptedDSLRunner

    cfg = shared_graph()
    result = CandidateGraph(cfg).replace_subgraph(
        ["output"],
        [dict(cfg["operations"][-1], name="merge")],
        [
            {
                "name": "merged",
                "inputs": {"p0": "first", "p1": "last"},
                "operations": ["merge"],
            }
        ],
        {"output": "merged"},
    )
    rows, _ = AdaptedDSLRunner(result).run()
    assert rows == [{"x": 1, "a": 2}] * 2 + [{"x": 1, "a": 3}] * 2


@pytest.mark.parametrize("final_alias", [False, True])
def test_passthrough_outputs(final_alias: bool) -> None:
    from am_docetl_runner import AdaptedDSLRunner

    cfg = graph()
    cfg["operations"] = [{"name": "a", "type": "am_rows", "action": "identity"}]
    cfg["pipeline"]["steps"] = [
        {"name": "last", "inputs": {"source": "raw"}, "operations": ["a"]},
    ]
    steps = [{"name": "alias", "input": "raw", "operations": []}] if final_alias else []
    result = CandidateGraph(cfg).replace_subgraph(
        ["last"],
        [],
        steps,
        {"last": "alias" if final_alias else "raw"},
    )
    assert AdaptedDSLRunner(result).run()[0] == [{"x": 1}, {"x": 1}]


@pytest.mark.parametrize(
    "invalid,match",
    [
        ("missing", "undeclared external"),
        ("cycle", "cycle"),
        ("ports", "named input ports"),
        ("duplicate", "duplicate replacement"),
    ],
)
def test_invalid_replacement_dependencies(invalid: str, match: str) -> None:
    cfg = graph()
    step = {"name": "replacement", "input": "raw", "operations": ["a"]}
    if invalid == "missing":
        step["input"] = "unknown"
    elif invalid == "cycle":
        step["input"] = "replacement"
    elif invalid == "ports":
        step.pop("input")
        step["inputs"] = {"left": "raw"}
    steps = [step, deepcopy(step)] if invalid == "duplicate" else [step]
    with pytest.raises(ValueError, match=match):
        CandidateGraph(cfg).replace_subgraph(
            ["first", "last"],
            [cfg["operations"][0]],
            steps,
            {"last": "replacement"},
        )


def test_changed_terminal_kind_uses_row_and_output_contract() -> None:
    from adapter_support import build_docetl_adapter, canned_model
    from agent_memory import Log

    q = (
        Log({"text": "string"})
        .sem_map(
            instruction="Read {text}",
            output_cols={"answer": "string"},
        )
        .expr
    )
    with canned_model() as endpoint:
        cfg = build_docetl_adapter(endpoint.base_url).export_pipeline(q)
    cg = CandidateGraph(cfg)
    ops = cg.optimizer_config["operations"]
    target = next(op for op in ops if op["type"] == "map")
    target["type"] = "extract"
    target["document_keys"] = ["text"]
    candidate = cg.replace([target["name"]], ops)
    assert (
        next(op for op in candidate["operations"] if op["name"] == target["name"])[
            "type"
        ]
        == "am_extract"
    )
    target["output"]["schema"] = {}
    with pytest.raises(ValueError, match="output fields"):
        cg.replace([target["name"]], ops)


def test_business_group_keys_are_not_adapter_owned_identities() -> None:
    cfg = graph()
    op = {
        "name": "a",
        "type": "reduce",
        "reduce_key": "g",
        "prompt": "Read {{ inputs }}",
        "output": {"schema": {"body": "string"}},
    }
    cfg["operations"] = [op]
    cfg["pipeline"]["steps"] = [{"name": "last", "input": "raw", "operations": ["a"]}]
    replacement = deepcopy(op)
    replacement["output"]["schema"]["g"] = "string"
    candidate = CandidateGraph(cfg).replace_subgraph(
            ["last"],
            [replacement],
            cfg["pipeline"]["steps"],
            {"last": "last"},
    )
    assert candidate["operations"][0]["output"]["schema"]["g"] == "string"


@pytest.mark.parametrize("keep", [True, False])
def test_filter_replacement_can_end_in_a_map(keep: bool) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from adapter_support import build_docetl_adapter, canned_model
    from agent_memory import Log

    q = Log({"text": "string"}).sem_filter(instruction="Keep {text}?").expr
    with canned_model(map_answers={"keep_row": keep, "explanation": "ok"}) as endpoint:
        cfg = build_docetl_adapter(endpoint.base_url).export_pipeline(q)
        cfg["datasets"]["log"]["path"] = [{"text": "A"}, {"text": "A"}]
        cg = CandidateGraph(cfg)
        ops = cg.optimizer_config["operations"]
        i = next(i for i, op in enumerate(ops) if op["type"] == "filter")
        target = ops[i]["name"]
        ops.insert(
            i + 1,
            {
                "name": "explain",
                "type": "map",
                "prompt": "Explain {{ input.text }}",
                "output": {"schema": {"explanation": "string"}},
            },
        )
        candidate = cg.replace([target], ops)
        actual, _ = AdaptedDSLRunner(candidate).run()
    assert actual == ([{"text": "A"}, {"text": "A"}] if keep else [])
