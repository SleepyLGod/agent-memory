"""Native directives consume current inputs and preserve query boundaries."""

from copy import deepcopy
from pathlib import Path
import json
from unittest.mock import patch
from contextlib import ExitStack
from typing import Any

import pytest

pytest.importorskip("am_docetl_runner")

from am_docetl_runner import AdaptedDSLRunner
from moar_test_support import graph
from moar_test_support import offline as offline
from moar_test_support import contents, query, reply, setup_search
from moar_test_support import proposal, p2_proposal
from adapter_support import build_docetl_adapter, canned_model


@pytest.mark.parametrize("answer", [{"value": "ok", "extra": 1}, {"extra": 1}, {"value": None}])
def test_checked_answers_follow_required_schema(answer: dict) -> None:
    from unittest.mock import Mock
    from agent_memory.adapters.docetl.candidate_operations import _CheckedResponses

    api = Mock()
    api.parse_llm_response.return_value = [answer]
    checked = _CheckedResponses(api)
    if answer.get("value") == "ok":
        assert checked.parse_llm_response(None, {"value": "string"}) == [answer]
    else:
        with pytest.raises(RuntimeError):
            checked.parse_llm_response(None, {"value": "string"})


@pytest.mark.parametrize("shared", [False, True])
def test_native_summarization_multiple_targets(tmp_path: Path, shared: bool) -> None:
    from types import SimpleNamespace
    from docetl.reasoning_optimizer.directives.doc_summarization import DocSummarizationDirective
    from agent_memory.adapters.docetl.moar_directives import (
        ACTIVE_EXPANSION, Expansion, adapted_directive, configured_directive,
    )
    from agent_memory.adapters.docetl.moar_graph import CandidateGraph

    cfg = graph()
    cfg["datasets"]["raw"]["path"] = [{"text": "original"}] * 2
    cfg["operations"] = [
        {"name": name, "type": "map", "prompt": "Read {{ input.text }}",
         "output": {"schema": {"answer": "string"}}}
        for name in ("one", "two")
    ] + [{"name": "collect", "type": "am_rows", "action": "concat",
          "schemas": [["text", "answer"], ["text", "answer"]], "params": {}}]
    cfg["pipeline"]["steps"] = [
        {"name": "first", "input": "raw", "operations": ["one"]},
        {"name": "second", "input": "raw" if shared else "first", "operations": ["two"]},
        {"name": "last", "inputs": {"p0": "first", "p1": "second"}, "operations": ["collect"]},
    ]
    node = SimpleNamespace(parsed_yaml=cfg, operation_inputs={
        "first/one": cfg["datasets"]["raw"]["path"],
    })
    token = ACTIVE_EXPANSION.set(Expansion(node, tmp_path, None, lambda *args: None))
    try:
        with patch("docetl.reasoning_optimizer.directives.doc_summarization.completion",
                   return_value=reply(p2_proposal("doc_summarization", {}))):
            candidate, _, _ = configured_directive(adapted_directive(DocSummarizationDirective)).instantiate(
                operators=cfg["operations"], target_ops=["one", "two"],
                agent_llm="planner", message_history=[], global_default_model="openai/canned-model",
            )
    finally:
        ACTIVE_EXPANSION.reset(token)
    executable = candidate.apply_to(CandidateGraph(cfg))
    with canned_model(map_answers={"answer": "ok", "__am_prepared_prepare": "short"}) as endpoint:
        executable["default_lm_api_base"] = endpoint.base_url
        executable["bypass_cache"] = True
        runner = AdaptedDSLRunner(executable, capture_inputs=True)
        rows, _ = runner.run()
    assert rows == [{"text": "original", "answer": "ok"}] * 4
    assert len(endpoint.requests) == 6  # Two summaries shared by both consumers.
    for name in ("one", "two"):
        inputs = next(v for k, v in runner.operation_inputs.items() if k.endswith("/" + name))
        assert all(row["text"] == "original" and row["__am_prepared_prepare"] == "short" for row in inputs)


@pytest.mark.parametrize(
    "field,access",
    [
        ("keep", "input.keep"),
        ("keep", "input['keep']"),
        ("case note", "input['case note']"),
        ("items", "input['items']"),
        ("__am_prefilter_keep", "input['__am_prefilter_keep']"),
        ("keep", "input['missing']"),
        ("keep", "other.keep"),
    ],
)
def test_cascade_preserves_business_columns(
    tmp_path: Path,
    field: str,
    access: str,
) -> None:
    from agent_memory import Log

    q = (
        Log({field: "business text"})
        .sem_filter(
            instruction="Keep approved records."
            if " " in field
            else "Keep {" + field + "}?"
        )
        .expr
    )
    rows = [{field: "approved"}] * 2
    # The loopback server answers any generated boolean field with True.
    with canned_model("approved", map_answers={"keep_row": True}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            q,
            "cascade_filtering",
            rows,
            prefilter_model="openai/canned-alternative",
        )
        target = next(
            n for n, op in driver.root.op_dict.items() if op["type"] == "filter"
        )

        def propose(**kwargs: Any) -> Any:
            if (
                getattr(kwargs.get("response_format"), "__name__", "")
                == "AgentDecision"
            ):
                return reply({"action": "output_schema", "reasoning": "Enough"})
            return reply(
                {
                    "code_pre_filters": [],
                    "llm_pre_filters": [
                        {
                            "name": name,
                            "prompt": "Keep {{ " + access + " }}?",
                            "reasoning": "Test",
                        }
                        for name in ("prefilter", "second")
                    ],
                    "analysis_summary": "Test",
                }
            )

        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply(
                    {"directive": "cascade_filtering", "operators": [target]}
                ),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.agent_utils.completion",
                side_effect=propose,
            ),
        ):
            driver.search()
        if access in {"input['missing']", "other.keep"}:
            assert driver.failures and scored == [rows]
            assert not driver.root.children
        else:
            assert not driver.failures, driver.failures
            assert scored == [rows] * 3


@pytest.mark.parametrize("verdict", [True, False, None])
def test_generated_filter_checks_frozen_inputs(
    tmp_path: Path, verdict: bool | None
) -> None:
    from agent_memory.adapters.docetl.reserved import INDEX_KEY

    cfg = graph()
    decision = "__am_prefilter_keep"
    row = {INDEX_KEY: 0, "keep": "business", "items": "approved"}
    cfg["datasets"]["raw"]["path"] = [row, {**row, INDEX_KEY: 1}]
    cfg["operations"] = [
        {
            "name": "pre",
            "type": "am_filter",
            "model": "openai/canned-model",
            "prompt": "Check {{ input['items'] }}",
            "output": {"schema": {decision: "bool"}},
        }
    ]
    cfg["pipeline"]["steps"] = [
        {"name": "final", "input": "raw", "operations": ["pre"]}
    ]
    cfg["pipeline"]["output"]["step"] = "final"
    executable = deepcopy(cfg)
    with canned_model(map_answers={decision: verdict}) as endpoint:
        executable["default_lm_api_base"] = endpoint.base_url
        executable["bypass_cache"] = True
        runner = AdaptedDSLRunner(executable)
        if verdict is None:
            with pytest.raises((RuntimeError, ValueError)):
                runner.run()
        else:
            result, _ = runner.run()
            assert result == (cfg["datasets"]["raw"]["path"] if verdict else [])
        before = len(endpoint.requests)
        executable["datasets"]["raw"]["path"] = [
            {**row, decision: "new business value"}
        ]
        with pytest.raises(ValueError, match="collides"):
            AdaptedDSLRunner(executable).run()
        assert len(endpoint.requests) == before


def test_search_counts_prefilter_calls_even_when_later_step_fails(
    tmp_path: Path,
) -> None:
    from agent_memory import Log
    from agent_memory.adapters.docetl.graph_predicates import GraphFilter

    q = Log({"keep": "business"}).sem_filter(instruction="Check {keep}.").expr
    with canned_model("approved") as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            q,
            "cascade_filtering",
            [{"keep": "approved"}],
            prefilter_model="openai/canned-alternative",
        )
        target = next(
            n for n, op in driver.root.op_dict.items() if op["type"] == "filter"
        )
        execute = GraphFilter.execute
        executions = 0

        def fail_late(op: Any, rows: list, is_build: bool = False) -> tuple:
            nonlocal executions
            if op.config["name"] == target:
                executions += 1
                if executions > 1:
                    raise RuntimeError("later step failed")
            return execute(op, rows, is_build=is_build)

        def propose(**kwargs: Any) -> Any:
            if (
                getattr(kwargs.get("response_format"), "__name__", "")
                == "AgentDecision"
            ):
                return reply({"action": "output_schema", "reasoning": "Enough"})
            return reply(
                {
                    "code_pre_filters": [],
                    "llm_pre_filters": [
                        {
                            "name": "pre",
                            "prompt": "Check {{ input['keep'] }}",
                            "reasoning": "Test",
                        }
                    ],
                    "analysis_summary": "Test",
                }
            )

        before = len(endpoint.requests)
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply(
                    {"directive": "cascade_filtering", "operators": [target]}
                ),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.agent_utils.completion",
                side_effect=propose,
            ),
            patch.object(
                GraphFilter,
                "execute",
                fail_late,
            ),
        ):
            driver.search()
        assert len(endpoint.requests) - before == 3
        assert driver.execution_cost == 0.375
        assert driver.execution_cost_complete
        assert driver.total_search_cost == driver.proposal_cost + 0.375
        assert len(scored) == 1 and len(driver.failures) == 2
        audits = [
            json.loads(p.read_text()) for p in (tmp_path / "search").glob("*.cost.json")
        ]
        assert len(audits) == 2
        assert all(
            a["known_cost_usd"] == 0.125 and not a["execution_succeeded"]
            for a in audits
        )


def test_p2_registry_has_all_bounded_strategies() -> None:
    from agent_memory.adapters.docetl.moar_search import P2_STRATEGIES

    assert set(P2_STRATEGIES) == {
        "clarify_instructions",
        "doc_compression",
        "doc_summarization",
        "isolating_subtasks",
        "take_head_tail",
        "cascade_filtering",
        "operator_fusion",
        "map_reduce_fusion",
    }


@pytest.mark.parametrize("aggregate,bad_second", [(True, False), (True, True), (False, False)])
def test_parallel_subtasks_each_answer_every_row(
    tmp_path: Path, aggregate: bool, bad_second: bool
) -> None:
    from agent_memory import Log

    q = (
        Log({"text": "text", "id": "id"})
        .sem_map(
            input_cols=["text"],
            instruction="Read {text}",
            output_cols=["summary", "detail"],
        )
        .expr
    )
    rows = [{"text": "A1", "id": 2**53 + 1}] * 2
    answers = {
        "summary": contents,
        "detail": "detail",
        "subtask_1_output": contents,
        "subtask_2_output": None if bad_second else "detail",
    }
    with canned_model(map_answers=answers) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            q,
            "isolating_subtasks",
            rows,
        )
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        payload = {
            "subtasks": [
                {
                    "name": "summary",
                    "prompt": "Read {{ input.text }}",
                    "output_keys": ["summary"],
                },
                {
                    "name": "detail",
                    "prompt": "Describe {{ input.text }}",
                    "output_keys": ["detail"],
                },
            ],
            "aggregation_prompt": "Use {{ input.subtask_1_output }} and {{ input.subtask_2_output }}" if aggregate else "",
        }
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply(
                    {"directive": "isolating_subtasks", "operators": [target]}
                ),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.isolating_subtasks.completion",
                return_value=reply(payload),
            ),
        ):
            driver.search()
        expected = [{**row, "summary": "A1", "detail": "detail"} for row in rows]
        assert scored == [expected] * (1 if bad_second else 2)
        if bad_second:
            assert driver.failures and all(
                f["stage"] == "evaluation" for f in driver.failures
            )
        else:
            assert not driver.failures
            candidate = driver.root.children[0]
            audit = json.loads(
                Path(candidate.result_path).with_suffix(".cost.json").read_text()
            )
            assert len(audit["calls"]) == (6 if aggregate else 4)
            assert all(
                call["model"] == "openai/canned-model" for call in audit["calls"]
            )


@pytest.mark.parametrize(
    "strategy,kind",
    [
        ("clarify_instructions", "map"),
        ("clarify_instructions", "grouped"),
        ("doc_compression", "map"),
        ("doc_compression", "grouped"),
        ("doc_summarization", "composed"),
        ("doc_summarization", "global"),
        ("take_head_tail", "map"),
        ("isolating_subtasks", "map"),
        ("cascade_filtering", "filter"),
    ],
)
def test_native_p2_search(tmp_path: Path, strategy: str, kind: str) -> None:
    rows = [{"g": "A", "text": "A1", "id": 2**53 + 1}] * 2 + [
        {"g": "B", "text": "B1", "id": 3}
    ]
    answers = {
        "summary": contents,
        "__am_prepared_prepare": contents,
        "subtask_1_output": contents,
        "keep_row": True,
        "keep": True,
        "__am_prefilter_keep": True,
        "line_ranges": [{"start_line": 1, "end_line": 1}],
    }
    with canned_model(map_answers=answers) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query(kind),
            strategy,
            rows,
            **(
                {"prefilter_model": "openai/canned-alternative"}
                if strategy == "cascade_filtering"
                else {}
            ),
        )
        original = deepcopy(driver.root.parsed_yaml)
        # Root input records exist after normal evaluation, not through a second run.
        target = next(
            name
            for name, op in driver.root.op_dict.items()
            if op["type"]
            in (
                {"filter"}
                if kind == "filter"
                else {"reduce"}
                if kind in {"global", "grouped"}
                else {"map"}
            )
        )
        payload = p2_proposal(strategy, driver.root.op_dict[target])

        def propose(**kwargs: object) -> object:
            schema = kwargs.get("response_format")
            if getattr(schema, "__name__", "") == "AgentDecision":
                return reply({"action": "output_schema", "reasoning": "Enough samples"})
            return reply(payload)

        module = (
            "agent_utils"
            if strategy in {"clarify_instructions", "cascade_filtering"}
            else strategy
        )
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": strategy, "operators": [target]}),
            ),
            patch(
                f"docetl.reasoning_optimizer.directives.{module}.completion",
                side_effect=propose,
            ),
        ):
            driver.search()
        assert not driver.failures, driver.failures
        assert driver.root.children
        # Native MOAR evaluates two alternatives for some directives, retaining
        # the selected child rather than adding both to the tree.
        assert len(scored) == (
            3
            if strategy
            in {"clarify_instructions", "take_head_tail", "cascade_filtering"}
            else 2
        )
        assert driver.root.parsed_yaml == original
        for node in [driver.root, *driver.root.children]:
            assert node.operation_inputs
            assert node.result_path
            actual = json.loads(Path(node.result_path).read_text())
            if kind in {"map", "composed"}:
                assert [r["summary"] for r in actual] == [r["text"] for r in rows] * (
                    2 if kind == "composed" else 1
                )
                assert actual[0]["id"] == 2**53 + 1
            audit = json.loads(
                Path(node.result_path).with_suffix(".cost.json").read_text()
            )
            assert node.cost == sum(call["cost_usd"] for call in audit["calls"])
            base_calls = {
                "map": 3,
                "composed": 6,
                "filter": 3,
                "grouped": 2,
                "global": 1,
            }[kind]
            extra = (
                len(rows)
                if strategy
                in {
                    "doc_compression",
                    "doc_summarization",
                    "isolating_subtasks",
                    "cascade_filtering",
                }
                and node is not driver.root
                else 0
            )
            assert len(audit["calls"]) == base_calls + extra
            if strategy == "cascade_filtering" and node is not driver.root:
                assert sum(
                    c["model"] == "openai/canned-alternative" for c in audit["calls"]
                ) == len(rows)
            if strategy == "isolating_subtasks" and node is not driver.root:
                assert all(c["model"] == "openai/canned-model" for c in audit["calls"])


@pytest.mark.parametrize(
    "strategy", ["doc_compression", "doc_summarization", "take_head_tail"]
)
def test_preprocessing_is_consumed_without_replacing_source(
    tmp_path: Path, strategy: str
) -> None:
    from agent_memory.adapters.docetl.moar_directives import target_input

    rows = [{"g": "A", "text": "A1 discarded", "id": 2**53 + 1}]
    if strategy == "doc_compression":
        rows[0]["text"] = "A1 " + "discarded " * 20
    with canned_model(
        map_answers={
            "summary": contents,
            "__am_prepared_prepare": "A1",
            "line_ranges": [],
        }
    ) as endpoint:
        # Extraction legitimately returning no spans is not a failed response.
        q = query("composed")
        adapter = build_docetl_adapter(endpoint.base_url)
        driver, _, _ = setup_search(tmp_path, adapter, q, strategy, rows)
        captured = []
        driver.evaluate_func = lambda path: (
            captured.append(json.loads(Path(path).read_text())) or {"exact": 1.0}
        )
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": strategy, "operators": [target]}),
            ),
            patch(
                f"docetl.reasoning_optimizer.directives.{strategy}.completion",
                return_value=reply(p2_proposal(strategy, driver.root.op_dict[target])),
            ),
        ):
            driver.search()
        assert not driver.failures, driver.failures
        child = driver.root.children[0]
        op = child.op_dict[target]
        inputs = target_input(child, target)
        prepared = next(
            key for key in inputs[0] if key not in target_input(driver.root, target)[0]
        )
        assert prepared in op["prompt"]
        assert inputs[0]["text"] == rows[0]["text"]
        assert inputs[0][prepared] == ("" if strategy == "doc_compression" else "A1")
        assert all(
            r["text"] == rows[0]["text"] and r["id"] == 2**53 + 1 for r in captured[-1]
        )
        assert len(captured[-1]) == 2


@pytest.mark.parametrize(
    "strategy,bad",
    [
        ("doc_compression", None),
        ("doc_compression", "not spans"),
        ("doc_compression", [{"start_line": 0, "end_line": 3}]),
        ("doc_compression", [{"start_line": True, "end_line": 1}]),
        ("isolating_subtasks", None),
        ("isolating_subtasks", 123),
        ("cascade_filtering", "maybe"),
    ],
)
def test_invalid_p2_answers_never_reach_evaluator(
    tmp_path: Path, strategy: str, bad: object
) -> None:
    key = {
        "doc_compression": "line_ranges",
        "isolating_subtasks": "subtask_1_output",
        "cascade_filtering": "__am_prefilter_keep",
    }[strategy]
    kind = "filter" if strategy == "cascade_filtering" else "map"
    with canned_model(
        map_answers={"summary": contents, "keep_row": True, key: bad}
    ) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query(kind),
            strategy,
            [{"g": "A", "text": "A1", "id": 1}],
            **(
                {"prefilter_model": "openai/canned-alternative"}
                if kind == "filter"
                else {}
            ),
        )
        target = next(
            n
            for n, op in driver.root.op_dict.items()
            if op["type"] == ("filter" if kind == "filter" else "map")
        )
        payload = p2_proposal(strategy, driver.root.op_dict[target])

        def propose(**kwargs: object) -> object:
            return (
                reply({"action": "output_schema", "reasoning": "Enough"})
                if getattr(kwargs.get("response_format"), "__name__", "")
                == "AgentDecision"
                else reply(payload)
            )

        module = "agent_utils" if kind == "filter" else strategy
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": strategy, "operators": [target]}),
            ),
            patch(
                f"docetl.reasoning_optimizer.directives.{module}.completion",
                side_effect=propose,
            ),
        ):
            driver.search()
        assert len(scored) == 1
        assert driver.failures and all(
            f["stage"] == "evaluation" for f in driver.failures
        )
        assert all(not child.operation_inputs for child in driver.root.children)


def test_prompt_rebinding_respects_literals_and_brackets() -> None:
    from agent_memory.adapters.docetl.moar_directives import replace_prompt_field
    from jinja2 import Environment

    prompt = "literal input.text {% for row in inputs %}{{ row['text'] }}{% endfor %} {{ input.text }} {{ 'input.text' }}"
    result = replace_prompt_field(prompt, "text", "new")
    assert (
        Environment()
        .from_string(result)
        .render(inputs=[{"new": "A"}], input={"new": "B"})
        == "literal input.text A B input.text"
    )
    with pytest.raises(ValueError, match="no explicit"):
        replace_prompt_field("{{ input }}", "text", "new")


@pytest.mark.parametrize(
    "first,second,kind",
    [
        ("chaining", "operator_fusion", "map"),
        ("reduce_chaining", "map_reduce_fusion", "grouped"),
        ("doc_compression", "clarify_instructions", "map"),
    ],
)
def test_multiround_native_search_uses_current_candidate(
    tmp_path: Path,
    first: str,
    second: str,
    kind: str,
) -> None:
    from agent_memory.adapters.docetl.moar_directives import target_input

    rows = [{"g": "A", "text": "A1", "id": 2**53 + 1}] * 2
    with canned_model(
        map_answers={
            "summary": contents,
            "detail": contents,
            "facts": lambda raw: [contents(raw)],
            "line_ranges": [{"start_line": 1, "end_line": 1}],
        }
    ) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query(kind),
            first,
            rows,
            strategies=[first, second, "change_model_cost"],
            max_iterations=3,
            goal="cost",
        )
        check_result = driver.evaluate_func

        def score_branch(path: str) -> dict[str, float]:
            check_result(path)
            # Mock quality rewards the first rewrite, so native UCB revisits it.
            # This is search-control evidence, not a model quality comparison.
            return {"exact": 1.0 if len(scored) == 2 else 0.5}

        driver.evaluate_func = score_branch
        target = next(
            n
            for n, op in driver.root.op_dict.items()
            if op["type"] == ("map" if kind == "map" else "reduce")
        )
        selected = []
        original_prompt = driver._expansion_prompt

        def prompt(node: Any, options: list, goal: str) -> tuple[str, str]:
            selected.append(node)
            return original_prompt(node, options, goal)

        def choose(**kwargs: object) -> object:
            if len(selected) == 1:
                return reply({"directive": first, "operators": [target]})
            if len(selected) == 2:
                return reply({"directive": "change model cost", "operators": [target]})
            targets = (
                list(driver._pairs(selected[-1], second)[0])
                if second.endswith("fusion")
                else [target]
            )
            return reply({"directive": second, "operators": targets})

        def propose_second(**kwargs: object) -> object:
            if second == "operator_fusion":
                return reply({"fused_prompt": "Read {{ input.text }}"})
            if second == "map_reduce_fusion":
                return reply(
                    {
                        "new_map_name": "fused",
                        "new_map_prompt": "Read {{ input.text }}",
                        "new_key": "facts",
                        "new_reduce_prompt": "{% for input in inputs %}{{ input.facts }}{% endfor %}",
                    }
                )
            current = selected[-1]
            assert current is not driver.root
            assert "text_am_extracted" in target_input(current, target)[0]
            assert "text_am_extracted" not in target_input(driver.root, target)[0]
            if (
                getattr(kwargs.get("response_format"), "__name__", "")
                == "AgentDecision"
            ):
                return reply({"action": "output_schema", "reasoning": "Enough"})
            return reply(p2_proposal(second, current.op_dict[target]))

        first_payload = (
            p2_proposal(first, driver.root.op_dict[target])
            if first == "doc_compression"
            else proposal(first, driver.root.op_dict[target])
        )
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(driver, "_expansion_prompt", side_effect=prompt)
            )
            stack.enter_context(
                patch("docetl.moar.MOARSearch.litellm.completion", side_effect=choose)
            )
            stack.enter_context(
                patch(
                    f"docetl.reasoning_optimizer.directives.{first}.completion",
                    return_value=reply(first_payload),
                )
            )
            stack.enter_context(
                patch(
                    f"docetl.reasoning_optimizer.directives.{'agent_utils' if second == 'clarify_instructions' else second}.completion",
                    side_effect=propose_second,
                )
            )
            stack.enter_context(
                patch(
                    "docetl.reasoning_optimizer.directives.change_model_cost.completion",
                    return_value=reply({"model": "openai/canned-alternative"}),
                )
            )
            driver.search()
        assert not driver.failures, driver.failures
        assert driver.iteration_count == 3
        assert len(selected) == 3 and selected[-1] is not driver.root
        assert len(scored) == (5 if second == "clarify_instructions" else 4)
        grandchild = selected[-1].children[0]
        assert grandchild.operation_inputs
        # A promoted candidate still has its immutable plan and matching audit.
        assert Path(grandchild.yaml_file_path).is_file()
        assert Path(grandchild.result_path).with_suffix(".cost.json").is_file()


@pytest.mark.parametrize(
    "problem", ["code", "missing_fields", "unknown_model", "lost_variable"]
)
def test_unsafe_native_proposals_are_rejected(tmp_path: Path, problem: str) -> None:
    strategy = {
        "code": "cascade_filtering",
        "missing_fields": "isolating_subtasks",
        "unknown_model": "doc_summarization",
        "lost_variable": "clarify_instructions",
    }[problem]
    kind = "filter" if problem == "code" else "map"
    with canned_model(map_answers={"summary": contents, "keep_row": True}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query(kind),
            strategy,
            [{"g": "A", "text": "A1", "id": 1}],
            **(
                {"prefilter_model": "openai/canned-alternative"}
                if problem == "code"
                else {}
            ),
        )
        target = next(
            n
            for n, op in driver.root.op_dict.items()
            if op["type"] == ("filter" if kind == "filter" else "map")
        )
        payload = p2_proposal(strategy, driver.root.op_dict[target])
        if problem == "code":
            payload["code_pre_filters"] = [
                {
                    "name": "bad",
                    "code": "def transform(input_doc):\n    raise RuntimeError('offline execution failure')",
                    "reasoning": "test",
                }
            ]
        elif problem == "missing_fields":
            payload["aggregation_prompt"] = ""
            payload["subtasks"][0]["output_keys"] = ["wrong_field"]
        elif problem == "unknown_model":
            payload["model"] = "unknown-provider/unknown-model"
        else:
            payload["clarified_prompt"] = "Ignore the input."

        def propose(**kwargs: object) -> object:
            return (
                reply({"action": "output_schema", "reasoning": "Enough"})
                if getattr(kwargs.get("response_format"), "__name__", "")
                == "AgentDecision"
                else reply(payload)
            )

        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": strategy, "operators": [target]}),
            ),
            patch(
                f"docetl.reasoning_optimizer.directives.{'agent_utils' if problem in {'code', 'lost_variable'} else strategy}.completion",
                side_effect=propose,
            ),
        ):
            driver.search()
        assert len(scored) == 1
        if problem == "code":
            assert not driver.root.children  # Native MOAR removes invalid candidates.
            assert driver.failures and all(f["stage"] == "evaluation" for f in driver.failures)
            assert all("offline execution failure" in f["error"] for f in driver.failures)
            return
        assert not driver.root.children
        assert driver.failures and all(
            f["stage"] == "proposal" for f in driver.failures
        )


def test_missing_or_empty_current_sample_is_not_fabricated(tmp_path: Path) -> None:
    from agent_memory.adapters.docetl.moar_directives import (
        ACTIVE_EXPANSION,
        Expansion,
        adapted_directive,
        target_input,
    )
    from docetl.reasoning_optimizer.directives.doc_compression import (
        DocCompressionDirective,
    )
    from types import SimpleNamespace

    cfg = graph()
    node = SimpleNamespace(parsed_yaml=cfg, operation_inputs={})
    with pytest.raises(ValueError, match="missing current"):
        target_input(node, "a")
    node.operation_inputs = {"first/a": []}
    token = ACTIVE_EXPANSION.set(Expansion(node, tmp_path, None, lambda *args: None))
    try:
        with pytest.raises(ValueError, match="nonempty"):
            adapted_directive(DocCompressionDirective).instantiate(target_ops=["a"])
    finally:
        ACTIVE_EXPANSION.reset(token)


def test_preprocessing_other_public_columns(tmp_path: Path) -> None:
    from agent_memory import Log

    q = (
        Log({"note": "document", "identity": "id"})
        .sem_map(instruction="Read {note}", input_cols=["note"], output_cols=["answer"])
        .expr
    )
    with canned_model(map_answers={"answer": contents}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            q,
            "take_head_tail",
            [{"note": "A1 irrelevant", "identity": 2**53 + 1}],
        )
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply(
                    {"directive": "take_head_tail", "operators": [target]}
                ),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.take_head_tail.completion",
                return_value=reply(
                    {
                        "name": "shorten",
                        "document_key": "note",
                        "head_words": 1,
                        "tail_words": 0,
                    }
                ),
            ),
        ):
            driver.search()
        assert not driver.failures, driver.failures
        assert scored[-1] == [
            {"note": "A1 irrelevant", "identity": 2**53 + 1, "answer": "A1"}
        ]
