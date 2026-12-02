"""Native fusion preserves dependencies, caller options and boolean decisions."""

from copy import deepcopy
from pathlib import Path
import json
from unittest.mock import patch
from typing import Any, cast

import pytest
import litellm

pytest.importorskip("am_docetl_runner")

from am_docetl_runner import AdaptedDSLRunner
from moar_test_support import graph
from moar_test_support import offline as offline
from moar_test_support import contents, query, reply, setup_search
from moar_test_support import proposal
from adapter_support import build_docetl_adapter, canned_model
from agent_memory.adapters.docetl.context import DocetlExecutionConfig


@pytest.mark.parametrize(
    "kind,strategy", [("map", "operator_fusion"), ("grouped", "map_reduce_fusion")]
)
def test_native_split_then_fusion(tmp_path: Path, kind: str, strategy: str) -> None:
    from agent_memory.adapters.docetl.moar_directives import ACTIVE_EXPANSION, Expansion
    from agent_memory.adapters.docetl.moar_graph import CandidateGraph

    split = "chaining" if kind == "map" else "reduce_chaining"
    rows = [{"g": "A", "text": "A1", "id": 2**53 + 1}] * 2
    with canned_model(
        map_answers={
            "summary": contents,
            "detail": contents,
            "facts": lambda raw: [contents(raw)],
        }
    ) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url, config=DocetlExecutionConfig(
                lm_api_base=endpoint.base_url, litellm_completion_kwargs={"seed": 11})),
            query(kind),
            strategy,
            rows,
            strategies=[split, strategy],
        )
        assert driver.simulate(driver.root)[0] >= 0
        target = next(
            n
            for n, op in driver.root.op_dict.items()
            if op["type"] == ("map" if kind == "map" else "reduce")
        )
        with patch(
            f"docetl.reasoning_optimizer.directives.{split}.completion",
            return_value=reply(proposal(split, driver.root.op_dict[target])),
        ):
            ops, _, _ = cast(Any, driver.directive_name_to_obj[split]).instantiate(
                operators=driver.root.parsed_yaml["operations"],
                target_ops=[target],
                agent_llm="offline-planner",
                global_default_model="openai/canned-model",
                message_history=[],
            )
        child = driver.instantiate_node(driver.root, ops, split, [target], "acc", [])
        assert all(op["litellm_completion_kwargs"] == {"seed": 11}
                   for op in child.op_dict.values() if op["type"] in {"map", "reduce"})
        assert driver.simulate(child)[0] >= 0
        pairs = driver._pairs(child, strategy)
        assert pairs
        targets = list(pairs[0])
        assert targets[0] == "extract"
        payload = (
            {"fused_prompt": "Read {{ input.text }}"}
            if kind == "map"
            else {
                "new_map_name": "fused",
                "new_map_prompt": "Read {{ input.text }}",
                "new_key": "facts",
                "new_reduce_prompt": "{% for input in inputs %}{{ input.facts }}{% endfor %}",
            }
        )
        context = Expansion(child, tmp_path / "inputs", None, driver._check_targets)
        token = ACTIVE_EXPANSION.set(context)
        try:
            with patch(
                f"docetl.reasoning_optimizer.directives.{strategy}.completion",
                return_value=reply(payload),
            ):
                ops, _, _ = cast(
                    Any, driver.directive_name_to_obj[strategy]
                ).instantiate(
                    operators=child.parsed_yaml["operations"],
                    target_ops=targets,
                    agent_llm="offline-planner",
                    global_default_model="openai/canned-model",
                    message_history=[],
                )
        finally:
            ACTIVE_EXPANSION.reset(token)
        fused = driver.instantiate_node(child, ops, strategy, targets, "acc", [])
        assert all(op["litellm_completion_kwargs"] == {"seed": 11}
                   for op in fused.op_dict.values() if op["type"] in {"map", "reduce"})
        assert driver.simulate(fused)[0] >= 0, driver.failures
        assert len(scored) == 3
        assert fused.result_path
        assert json.loads(Path(fused.result_path).read_text()) == (
            [{**r, "summary": "A1"} for r in rows]
            if kind == "map"
            else [{"g": "A", "summary": "A1|A1"}]
        )
        assert CandidateGraph(fused.parsed_yaml).executable()

@pytest.mark.parametrize("params,valid", [({}, True), ({"reasoning_effort": "high"}, True), ({"temperature": 0}, False)])
def test_fusion_keeps_caller_options_not_template_defaults(params: dict, valid: bool) -> None:
    from agent_memory.adapters.docetl.moar_calls import validate_parameters
    from agent_memory.adapters.docetl.moar_directives import configured_directive
    from docetl.reasoning_optimizer.directives.operator_fusion import OperatorFusionDirective

    original = [
        {"name": "a", "type": "map", "model": "openai/gpt-6-luna",
         "prompt": "Read {{ input.text }}", "output": {"schema": {"detail": "string"}, "mode": "tools"},
         "litellm_completion_kwargs": deepcopy(params)},
        {"name": "b", "type": "map", "model": "openai/canned-model",
         "prompt": "Read {{ input.detail }}", "output": {"schema": {"summary": "string"}, "mode": "structured_output"},
         "litellm_completion_kwargs": {"seed": 99}},
    ]
    before = deepcopy(original)
    with patch("docetl.reasoning_optimizer.directives.operator_fusion.completion",
               return_value=reply({"fused_prompt": "Read {{ input.text }}"})):
        ops, _, _ = configured_directive(OperatorFusionDirective()).instantiate(
            operators=original, target_ops=["a", "b"], agent_llm="offline-planner",
            global_default_model="openai/canned-model", message_history=[],
        )
    assert original == before
    assert len(ops) == 1 and ops[0]["model"] == original[0]["model"]
    assert ops[0]["litellm_completion_kwargs"] == params
    assert ops[0]["output"]["mode"] == "structured_output"
    if valid:
        validate_parameters(ops[0]["model"], ops[0]["litellm_completion_kwargs"])
    else:
        with pytest.raises((ValueError, litellm.UnsupportedParamsError)):
            validate_parameters(ops[0]["model"], ops[0]["litellm_completion_kwargs"])

@pytest.mark.parametrize(
    "order", [("map", "filter"), ("filter", "map"), ("filter", "filter")]
)
@pytest.mark.parametrize("call_params", [{}, {"temperature": 0.7, "seed": 11}])
def test_native_boolean_fusion_contract(order: tuple[str, str], tmp_path: Path, call_params: dict) -> None:
    from agent_memory.adapters.docetl.moar_directives import (
        ACTIVE_EXPANSION,
        Expansion,
        adapted_directive,
        configured_directive,
    )
    from agent_memory.adapters.docetl.moar_graph import CandidateGraph
    from agent_memory.adapters.docetl.reserved import INDEX_KEY
    from docetl.reasoning_optimizer.directives.operator_fusion import (
        OperatorFusionDirective,
    )
    from types import SimpleNamespace

    cfg = graph()
    cfg["operations"] = [
        {
            "name": "prepare",
            "type": "am_rows",
            "action": "filter_inputs",
            "columns": ["x"],
        },
        *[
            {
                "name": name,
                "type": kind,
                "prompt": "Read {{ input.x }}",
                "output": {
                    "schema": {"summary": "string"}
                    if kind == "map"
                    else {"keep": "bool"}
                },
            }
            for name, kind in zip(("a", "b"), order)
        ],
    ]
    cfg["datasets"]["raw"]["path"] = [{"x": "A1"}, {"x": "B1"}]
    cfg["pipeline"]["steps"] = [
        {"name": "ready", "inputs": {"source": "raw"}, "operations": ["prepare"]},
        {"name": "first", "input": "ready", "operations": ["a"]},
        {"name": "last", "input": "first", "operations": ["b"]},
    ]
    cfg["operations"][1]["litellm_completion_kwargs"] = deepcopy(call_params)
    node = SimpleNamespace(
        parsed_yaml=cfg, operation_inputs={"first/a": [{"x": "A1", INDEX_KEY: 0}]}
    )
    token = ACTIVE_EXPANSION.set(Expansion(node, tmp_path, None, lambda *args: None))
    try:
        with patch(
            "docetl.reasoning_optimizer.directives.operator_fusion.completion",
            return_value=reply({"fused_prompt": "Read {{ input.x }}"}),
        ):
            ops, _, _ = configured_directive(adapted_directive(OperatorFusionDirective)).instantiate(
                operators=cfg["operations"],
                target_ops=["a", "b"],
                agent_llm="offline-planner",
                global_default_model="openai/canned-model",
                message_history=[],
            )
    finally:
        ACTIVE_EXPANSION.reset(token)
    candidate = CandidateGraph(cfg).replace(["a", "b"], ops)
    fused = next(op for op in candidate["operations"] if op["name"].startswith("fused_"))
    assert fused["litellm_completion_kwargs"] == call_params
    assert cfg["operations"][1]["litellm_completion_kwargs"] == call_params
    with canned_model(
        map_answers={
            "summary": contents,
            "keep": lambda raw: "A1" in raw,
            "_bool": lambda raw: "A1" in raw,
        }
    ) as endpoint:
        candidate["default_lm_api_base"] = endpoint.base_url
        runner = AdaptedDSLRunner(candidate)
        actual, _ = runner.run()
    assert len(actual) == 1 and actual[0]["x"] == "A1"
    if "map" in order:
        assert actual[0]["summary"] == "A1"
    assert "keep" not in actual[0] and "_bool" not in actual[0]
    assert runner.total_cost == 0.25

@pytest.mark.parametrize("bad", [None, "false", 0])
def test_fused_decision_must_be_boolean(bad: object) -> None:
    cfg = graph()
    cfg["datasets"]["raw"]["path"] = [{"keep": bad}]
    cfg["operations"] = [
        {
            "name": "check",
            "type": "am_transform",
            "action": "boolean_filter",
            "field": "keep",
        }
    ]
    cfg["pipeline"]["steps"] = [
        {"name": "last", "input": "raw", "operations": ["check"]}
    ]
    with pytest.raises(RuntimeError, match="explicit boolean"):
        AdaptedDSLRunner(cfg).run()
