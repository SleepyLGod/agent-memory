"""Native code proposals and deferred native initialization, without paid calls."""

from pathlib import Path
import json
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("am_docetl_runner")

from adapter_support import build_docetl_adapter, canned_model
from moar_test_support import offline as offline, proposal, query, reply, setup_search


@pytest.mark.parametrize("kind", ["equijoin", "parallel_map"])
@pytest.mark.parametrize("select_model", [False, True])
def test_model_roles_match_actual_requests(kind: str, select_model: bool) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from am_docetl_runner.outputs import validate_output_modes
    from agent_memory.adapters.docetl.moar_directives import ModelSelection, configured_directive, execution_models
    from moar_test_support import graph

    with canned_model(map_answers={"summary": "ok", "is_match": True}) as endpoint:
        cfg = graph()
        cfg["default_lm_api_base"] = endpoint.base_url
        cfg["datasets"]["raw"]["path"] = [{"text": "one", "left_id": 0}]
        op = {"name": "task", "type": kind, "model": "openai/canned-alternative"}
        step = {"name": "last", "input": "raw", "operations": ["task"]}
        if kind == "equijoin":
            op.update(comparison_prompt="Match {{ left.text }} and {{ right.text }}", blocking_conditions=["True"])
            cfg["datasets"]["right"] = {"type": "memory", "path": [{"text": "one", "right_id": 0}]}
            step.pop("input")
            step["inputs"] = {"left": "raw", "right": "right"}
        else:
            op.update(prompts=[{"prompt": "Read {{ input.text }}", "output_keys": ["summary"]}],
                      output={"schema": {"summary": "string"}})
        choices = ["openai/canned-alternative", cfg["default_model"]]
        action = configured_directive(ModelSelection(allowed_model_list=choices))
        for selected in choices if select_model else [None]:
            original = json.loads(json.dumps(op))
            if selected is not None:
                with patch("docetl.reasoning_optimizer.directives.change_model_cost.completion",
                           return_value=reply({"model": selected})) as generate:
                    operations, _, _ = action.instantiate(
                        operators=[op], target_ops=["task"], agent_llm="offline-planner",
                        global_default_model=cfg["default_model"], dataset="offline", message_history=[],
                    )
                assert generate.call_count == 1
                assert op == original
                op = operations[0]
            cfg["operations"], cfg["pipeline"]["steps"] = [op], [step]
            executable = json.loads(json.dumps(cfg))
            executable["operations"][0]["type"] = f"am_{kind}"
            with patch("am_docetl_runner.outputs.validate_mode") as validate:
                validate_output_modes(executable)
            endpoint.requests.clear()
            rows, _ = AdaptedDSLRunner(executable).run()
            expected = selected or cfg["default_model"]
            assert len(rows) == 1
            assert [r["model"] for r in endpoint.requests] == [expected.removeprefix("openai/")]
            assert execution_models(op, cfg["default_model"]) == {expected}
            assert {call.args[0] for call in validate.call_args_list} == {expected}


@pytest.mark.parametrize("kind", ["parallel_map", "resolve"])
def test_model_generation_can_unify_mixed_roles(kind: str) -> None:
    from agent_memory.adapters.docetl.moar_directives import ModelSelection, execution_models

    base, other = "openai/canned-model", "openai/canned-alternative"
    op = {"name": "task", "type": kind}
    if kind == "parallel_map":
        op["prompts"] = [{"model": base}, {"model": other}]
    else:
        op.update(comparison_model=base, resolution_model=other)
    action = ModelSelection(allowed_model_list=[base, other])
    with patch("docetl.reasoning_optimizer.directives.change_model_cost.completion",
               return_value=reply({"model": base})) as generate:
        operations, _, _ = action.instantiate(
            operators=[op], target_ops=["task"], agent_llm="offline-planner",
            global_default_model=base, dataset="offline", message_history=[],
        )
    assert generate.call_count == 1
    assert execution_models(op, base) == {base, other}
    assert execution_models(operations[0], base) == {base}


@pytest.mark.parametrize("choice,reason", [
    ("openai/canned-model", "same as the original"),
    ("openai/unlisted", "not in the allowed list"),
])
def test_model_generation_failure_preserves_cause(choice: str, reason: str) -> None:
    from docetl.reasoning_optimizer.directives.base import MAX_DIRECTIVE_INSTANTIATION_ATTEMPTS
    from agent_memory.adapters.docetl.moar_directives import ModelSelection

    base = "openai/canned-model"
    action = ModelSelection(allowed_model_list=[base, "openai/canned-alternative"])
    with patch("docetl.reasoning_optimizer.directives.change_model_cost.completion",
               return_value=reply({"model": choice})) as generate, patch.object(ModelSelection, "apply") as apply:
        with pytest.raises(Exception, match=reason):
            action.instantiate(
                operators=[{"name": "task", "type": "map", "model": base}],
                target_ops=["task"], agent_llm="offline-planner", global_default_model=base,
                dataset="offline", message_history=[],
            )
    assert generate.call_count == MAX_DIRECTIVE_INSTANTIATION_ATTEMPTS
    apply.assert_not_called()


def test_initialized_model_action_can_expand_and_be_scored(tmp_path: Path) -> None:
    from docetl.moar.MOARSearch import MOARSearch
    from agent_memory.adapters.docetl.moar import AdaptedCandidate

    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, _ = setup_search(tmp_path, build_docetl_adapter(endpoint.base_url), query("map"),
                                    "change_model_cost", [{"text": "x", "g": "A", "id": 1}], initialize_models=True)
        for op in driver.root.parsed_yaml["operations"]:
            op.pop("model", None)
        def price(response: Any) -> float:
            response._completion_cost = 0.125 if response.model.endswith("alternative") else 0.25
            return response._completion_cost
        with patch.object(MOARSearch, "search", return_value=[]), patch("docetl.operations.utils.api.completion_cost", side_effect=price):
            driver.search()
        action = driver.directive_name_to_obj["change to openai/canned-alternative"]
        for stats in (driver.action_counts, driver.action_rewards, driver.action_cost_changes, driver.action_accuracy_changes):
            assert action in stats
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        # A later candidate has not already consumed the initialization action.
        node = AdaptedCandidate(driver.root.yaml_file_path, parent=driver.root)
        endpoint.requests.clear()
        with patch("docetl.moar.MOARSearch.litellm.completion", return_value=reply({"directive": action.name, "operators": [target]})), patch(
            "docetl.reasoning_optimizer.directives.change_model_cost.completion", return_value=reply({"model": "openai/canned-alternative"})
        ):
            children = driver.expand(node, "cost")
        assert len(children) == 1
        assert driver.simulate(children[0])[0] > 0
        assert [r["model"] for r in endpoint.requests] == ["canned-alternative"]
        assert driver.action_counts[action] == 1


def test_code_compression_preserves_unmodified_fields_and_shared_rows(tmp_path: Path) -> None:
    from agent_memory import Log
    from am_docetl_runner import AdaptedDSLRunner

    q = Log({"text": "string", "context": "string"}).sem_map(
        instruction="Read {text} with {context}.", input_cols=["text", "context"], output_cols=["summary"]
    ).expr
    rows = [{"text": "hello more", "context": "original context"}] * 2
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, _ = setup_search(tmp_path, build_docetl_adapter(endpoint.base_url), q,
                                    "deterministic_doc_compression", rows)
        assert driver.simulate(driver.root)[0] > 0
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        with patch("docetl.moar.MOARSearch.litellm.completion", return_value=reply({"directive": "deterministic_doc_compression", "operators": [target]})), patch(
            "docetl.reasoning_optimizer.directives.deterministic_doc_compression.completion",
            return_value=reply({"name": "shorten", "code": "def transform(row):\n    return {'text': row['text'].split()[0]}"}),
        ):
            children = driver.expand(driver.root, "cost")
        child = children[0]
        endpoint.requests.clear()
        assert driver.simulate(child)[0] > 0
        assert len(endpoint.requests) == 2
        assert all("original context" in json.dumps(r) and "hello more" not in json.dumps(r) for r in endpoint.requests)
        result = json.loads(Path(child.result_path).read_text())
        assert [r["text"] for r in result] == ["hello more"] * 2
        cfg = child.parsed_yaml
        assert all(r["text"] == "hello more" for dataset in cfg["datasets"].values() for r in dataset["path"])
        # Returning to the unchanged baseline does not observe compressed shared input.
        endpoint.requests.clear()
        AdaptedDSLRunner(driver.root.parsed_yaml).run()
        assert all("hello more" in json.dumps(r) for r in endpoint.requests)


def test_window_candidate_audits_all_calls(tmp_path: Path) -> None:
    from agent_memory import Log

    q = Log({"text": "string"}).count_window(size=2, slide=1).process_window(
        lambda window: window.sem_agg(
            input_cols=["text"], output_cols=["summary"], instruction="Summarize."
        )
    ).expr
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, _ = setup_search(
            tmp_path, build_docetl_adapter(endpoint.base_url), q,
            "reduce_chaining", [{"text": x} for x in "ABC"],
        )
        driver.root.capture_inputs = True
        endpoint.requests.clear()
        assert driver.root.execute_plan() == 0.25
        assert len(endpoint.requests) == 2
        audit = json.loads(Path(driver.root.result_path).with_suffix(".cost.json").read_text())
        assert audit["known_cost_usd"] == audit["reported_total_usd"] == 0.25
        assert len(audit["calls"]) == 2
        inputs = driver.root.operation_inputs
        assert any("/windows/0/" in name for name in inputs)
        assert any("/windows/1/" in name for name in inputs)


def test_window_body_can_be_rewritten_twice(tmp_path: Path) -> None:
    from agent_memory import Log
    from moar_test_support import p2_proposal

    q = Log({"text": "string"}).count_window(size=2, slide=1).process_window(
        lambda window: window.sem_map(instruction="Read {text}.", input_cols=["text"], output_cols=["summary"])
    ).expr
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path, build_docetl_adapter(endpoint.base_url), q, "clarify_instructions",
            [{"text": x} for x in "ABC"], strategies=["clarify_instructions", "change_model_cost"],
        )
        assert driver.simulate(driver.root)[0] > 0
        target = next(name for name, op in driver.root.op_dict.items() if op["type"] == "map")
        assert target.startswith("@body:")
        def generate(**kwargs):
            if kwargs["response_format"].__name__ == "AgentDecision":
                return reply({"action": "output_schema", "reasoning": "Ready"})
            return reply(p2_proposal("clarify_instructions", driver.root.op_dict[target]))
        with patch("docetl.moar.MOARSearch.litellm.completion", return_value=reply({"directive": "clarify_instructions", "operators": [target]})), patch("docetl.reasoning_optimizer.directives.agent_utils.completion", side_effect=generate):
            children = driver.expand(driver.root, "acc")
        assert children, driver.failures
        child = children[0]
        assert driver.simulate(child)[0] > 0
        next_target = next(name for name, op in child.op_dict.items() if op["type"] == "map")
        with patch("docetl.moar.MOARSearch.litellm.completion", return_value=reply({"directive": "change model cost", "operators": [next_target]})), patch("docetl.reasoning_optimizer.directives.change_model_cost.completion", return_value=reply({"model": "openai/canned-alternative"})):
            grandchildren = driver.expand(child, "cost")
        assert grandchildren, driver.failures
        endpoint.requests.clear()
        assert driver.simulate(grandchildren[0])[0] == 0.5
        assert len(endpoint.requests) == 4
        assert {r["model"] for r in endpoint.requests} == {"canned-alternative"}
        assert len(scored[-1]) == 4


def test_window_uses_its_own_default_after_root_model_trial(tmp_path: Path) -> None:
    from agent_memory import Log
    from am_docetl_runner.outputs import validate_output_modes
    from docetl.moar.MOARSearch import MOARSearch
    from docetl.reasoning_optimizer.directives.change_model_cost import ChangeModelCostDirective

    q = Log({"text": "string"}).count_window(size=1).process_window(
        lambda w: w.sem_map(instruction="Read {text}", output_cols=["summary"])
    ).expr
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, _ = setup_search(
            tmp_path, build_docetl_adapter(endpoint.base_url), q,
            "clarify_instructions", [{"text": "one"}], initialize_models=True,
            models=["openai/canned-alternative"],
            strategies=["clarify_instructions", "change_model_cost"],
        )
        with patch.object(MOARSearch, "search", return_value=[]):
            driver.search()
        trial = next(n for n, _ in driver.completed_candidates
                     if n.parsed_yaml["default_model"] == "openai/canned-alternative")
        with patch("am_docetl_runner.outputs.validate_mode") as validate:
            validate_output_modes(trial.parsed_yaml)
        assert {call.args[0] for call in validate.call_args_list} == {"openai/canned-model"}
        # Native initialization can prune an equal-scoring trial and release its samples.
        assert driver.simulate(trial)[0] >= 0
        target = next(name for name, op in trial.op_dict.items() if op["type"] == "map")
        with patch("docetl.moar.MOARSearch.litellm.completion", return_value=reply({
            "directive": "clarify_instructions", "operators": [target],
        })), patch("docetl.reasoning_optimizer.directives.agent_utils.completion", side_effect=lambda **kw: reply(
            {"action": "output_schema", "reasoning": "Ready"}
            if kw["response_format"].__name__ == "AgentDecision" else {"clarified_prompt": "Read carefully {{ input.text }}"}
        )), patch("agent_memory.adapters.docetl.moar_search.validate_parameters") as params:
            children = driver.expand(trial, "acc")
        assert children, driver.failures
        assert {call.args[0] for call in params.call_args_list} == {"openai/canned-model"}
        assert any(name == target and isinstance(driver.directive_name_to_obj[action], ChangeModelCostDirective)
                   for name, action in driver._build_action_options(children[0], "cost"))


def test_failed_window_keeps_spend_but_not_inputs(tmp_path: Path) -> None:
    from agent_memory import Log

    q = Log({"text": "string"}).count_window(size=1).process_window(
        lambda window: window.sem_map(instruction="Read {text}", output_cols=["summary"])
    ).expr
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, _ = setup_search(tmp_path, build_docetl_adapter(endpoint.base_url), q,
                                    "clarify_instructions", [{"text": "good"}, {"text": "bad"}])
        endpoint._server.canned_malformed_markers = ("bad",)
        endpoint.requests.clear()
        cost, _ = driver.simulate(driver.root)
        assert cost == -1
        assert driver.root.operation_inputs == {}
        assert driver.execution_cost == len(endpoint.requests) * 0.125 > 0


@pytest.mark.parametrize("strategy", ["swap_with_code", "deterministic_doc_compression", "cascade_filtering"])
def test_native_code_directives_execute_complete_candidates(tmp_path: Path, strategy: str) -> None:
    kind = "global" if strategy == "swap_with_code" else "filter" if strategy == "cascade_filtering" else "map"
    payload = {
        "swap_with_code": {"code_reduce_name": "count", "code": "def transform(rows):\n    return {'summary': str(len(rows))}", "map_prompt": None},
        "deterministic_doc_compression": {"name": "shorten", "code": "def transform(row):\n    return {'text': row['text'].split()[0]}"},
        "cascade_filtering": {"code_pre_filters": [{"name": "nonempty", "code": "def transform(row):\n    return bool(row['text'])", "reasoning": "Reject empty text"}], "llm_pre_filters": [], "analysis_summary": "Keep nonempty records"},
    }[strategy]
    rows = [{"g": "A", "text": "value more", "id": 2**53 + 1}] * 2
    with canned_model(map_answers={"summary": "2", "keep_row": True}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path, build_docetl_adapter(endpoint.base_url), query(kind), strategy, rows,
            **({"prefilter_model": "openai/canned-alternative"} if strategy == "cascade_filtering" else {}),
        )
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == {"global": "reduce", "map": "map", "filter": "filter"}[kind])

        def generate(**kwargs):
            if kwargs["response_format"].__name__ == "AgentDecision":
                return reply({"action": "output_schema", "reasoning": "Ready"})
            return reply(payload)

        module = "deterministic_doc_compression" if strategy == "deterministic_doc_compression" else "agent_utils"
        with patch("docetl.moar.MOARSearch.litellm.completion", return_value=reply({"directive": strategy, "operators": [target]})), patch(f"docetl.reasoning_optimizer.directives.{module}.completion", side_effect=generate):
            driver.search()
        assert not driver.failures, driver.failures
        assert scored[0] == scored[-1]
        child = driver.root.children[0]
        assert any(op["type"].startswith("code_") for op in child.op_dict.values())
        if strategy == "swap_with_code":
            assert child.cost == 0


@pytest.mark.parametrize("explicit", [False, True])
def test_initialization_uses_native_default_model_trials(tmp_path: Path, explicit: bool) -> None:
    from docetl.moar.MOARSearch import MOARSearch
    from agent_memory.adapters.docetl.moar import AdaptedCandidate

    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, _ = setup_search(
            tmp_path, build_docetl_adapter(endpoint.base_url), query("map"),
            "chaining", [{"text": "x", "id": 1, "g": "A"}], initialize_models=True,
        )
        for op in driver.root.parsed_yaml["operations"]:
            if op["type"] == "map":
                if explicit:
                    op["model"] = "openai/canned-model"
                else:
                    op.pop("model", None)
        endpoint.requests.clear()
        # Stop after native initialization, without generating optimization proposals.
        with patch.object(MOARSearch, "search", return_value=[]):
            driver.search()
        models = [r["model"] for r in endpoint.requests]
        assert models == (["canned-model"] * 3 if explicit else ["canned-model", "canned-model", "canned-alternative"])
        assert set(driver.model_stats) == set(driver.available_models)
        assert all(isinstance(n, AdaptedCandidate) for n, _ in driver.completed_candidates)
        before = len(endpoint.requests)
        driver.initialize_model_trials()
        assert len(endpoint.requests) == before
        assert driver.execution_cost > 0


def test_code_invalid_boolean_is_not_empty_success(tmp_path: Path) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from agent_memory.adapters.docetl.moar_graph import CandidateGraph
    from moar_test_support import graph

    cfg = graph()
    cfg["operations"] = [{"name": "bad", "type": "code_filter", "code": "def transform(row):\n    return None"}]
    cfg["pipeline"]["steps"] = [{"name": "last", "input": "raw", "operations": ["bad"]}]
    with pytest.raises(TypeError, match="boolean"):
        AdaptedDSLRunner(CandidateGraph(cfg).executable()).run()


def test_native_search_continues_after_initial_model_trials(tmp_path: Path) -> None:
    with canned_model(map_answers={"summary": "ok", "should_refine": False}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path, build_docetl_adapter(endpoint.base_url), query("map"),
            "gleaning", [{"text": "x", "id": 1, "g": "A"}],
            initialize_models=True, max_concurrent_agents=2,
        )
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        with patch(
            "docetl.moar.MOARSearch.litellm.completion",
            return_value=reply({"directive": "gleaning", "operators": [target]}),
        ), patch(
            "docetl.reasoning_optimizer.directives.gleaning.completion",
            return_value=reply(proposal("gleaning", {})),
        ):
            driver.search()
        # Native first-layer visits try both goals. This fixture supplies only
        # an accuracy strategy; the cost branch reports its empty action space.
        assert all(f["stage"] == "proposal" and "unused actions" in f["error"]
                   for f in driver.failures), driver.failures
        assert driver.iteration_count == 1
        assert len(scored) == 4  # Baseline, two initial trials, one proposal.
        assert driver._active_iterations == 0


@pytest.mark.parametrize("kind", ["code_map", "code_reduce"])
def test_native_code_can_inherit_declared_fields(kind: str) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from agent_memory.adapters.docetl.moar_graph import CandidateGraph
    from moar_test_support import graph

    cfg = graph()
    cfg["datasets"]["raw"] = {"type": "memory", "path": [{"g": "A", "text": "x"}]}
    cfg["operations"] = [{
        "name": "partial", "type": kind, "reduce_key": ["g"],
        "code": "def transform(data):\n    return {'summary': 'ok'}",
        "output": {"schema": {"g": "string", "summary": "string"}},
    }]
    cfg["pipeline"]["steps"] = [{"name": "last", "input": "raw", "operations": ["partial"]}]
    runner = AdaptedDSLRunner(CandidateGraph(cfg).executable())
    rows, _ = runner.run()
    assert rows[0]["g"] == "A" and rows[0]["summary"] == "ok"


@pytest.mark.parametrize("method", ["line_number", "regex"])
@pytest.mark.parametrize("bad", [False, True])
def test_extract_native_methods_and_limit(method: str, bad: bool) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from moar_test_support import graph

    answer = ({"line_ranges": [{"start_line": 0 if bad else 1, "end_line": 1}]}
              if method == "line_number" else {"patterns": ["[" if bad else "(alpha)"]})
    with canned_model(map_answers=answer) as endpoint:
        cfg = graph()
        cfg["default_lm_api_base"] = endpoint.base_url
        cfg["datasets"]["raw"]["path"] = [{"text": "alpha"}, {"text": "beta"}]
        cfg["operations"] = [{
            "name": "extract", "type": "am_extract", "prompt": "Read {{ input.text }}",
            "document_keys": ["text"], "extraction_method": method,
            "extraction_key_suffix": "_excerpt", "limit": 1,
        }]
        cfg["pipeline"]["steps"] = [{"name": "last", "input": "raw", "operations": ["extract"]}]
        runner = AdaptedDSLRunner(cfg)
        if bad:
            with pytest.raises(RuntimeError, match="extraction|regex"):
                runner.run()
        else:
            rows, _ = runner.run()
            assert rows == [{"text": "alpha", "text_excerpt": "alpha"}]
        assert len(endpoint.requests) == 1


def test_arbitrary_rewrite_can_generate_native_code(tmp_path: Path) -> None:
    from moar_test_support import agent_response

    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path, build_docetl_adapter(endpoint.base_url), query("map"),
            "arbitrary_rewrite", [{"text": "x", "id": 2**53 + 1, "g": "A"}],
        )
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        action = driver.directive_name_to_obj["arbitrary_rewrite"]
        old = action._order_ops_by_pipeline_steps(list(driver.root.op_dict.values()), driver.root.parsed_yaml)
        new = [({**op, "type": "code_map", "code": "def transform(row):\n    return {'summary': 'ok'}"}
                if op["name"] == target else op) for op in reversed(old)]
        payload = {"search_replace_edits": [{
            "search": json.dumps(old, indent=4), "replace": json.dumps(new, indent=4),
            "reasoning": "Use a deterministic transform; definition ordering is not dataflow.",
        }]}
        with patch(
            "docetl.moar.MOARSearch.litellm.completion",
            return_value=reply({"directive": "arbitrary_rewrite", "operators": [target]}),
        ), patch(
            "docetl.reasoning_optimizer.directives.agent_utils.completion",
            side_effect=agent_response(payload),
        ):
            driver.search()
        assert not driver.failures, driver.failures
        assert scored[0] == scored[-1]
        assert driver.root.children[0].cost == 0
