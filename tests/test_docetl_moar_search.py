"""Native MOAR proposals execute and remain rewritable across public queries."""

from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import re
from threading import Barrier
from typing import Any
from unittest.mock import patch

import pytest
import yaml

pytest.importorskip("am_docetl_runner")

from adapter_support import build_docetl_adapter, canned_model
from moar_test_support import offline as offline, reply, contents, proposal, query, setup_search
from agent_memory.adapters.docetl.adapter import DocetlAdapter
from agent_memory.adapters.docetl.moar_search import AdaptedSearch, P1_STRATEGIES
from agent_memory.policy.logical import QueryExpr


@pytest.mark.parametrize("method,expected", [("fts", False), ("embedding", False), ("llm_compare", True)])
def test_model_selection_requires_an_llm(method: str, expected: bool) -> None:
    from types import SimpleNamespace
    from docetl.reasoning_optimizer.directives.change_model_cost import ChangeModelCostDirective

    driver = object.__new__(AdaptedSearch)
    driver.available_models = ["openai/canned-model", "openai/canned-alternative"]
    action = ChangeModelCostDirective(allowed_model_list=driver.available_models)
    driver.available_actions = [action]
    driver.directive_name_to_obj = {action.name: action}
    driver._kinds = {action.name: {"topk"}}
    op = {"name": "rank", "type": "topk", "method": method}
    node = SimpleNamespace(
        parsed_yaml={"default_model": driver.available_models[0], "operations": [op]},
        op_dict={"rank": op},
        used_actions={}, memo=[],
    )
    driver.root = node
    if expected:
        assert driver._build_action_options(node, "cost") == [("rank", action.name)]
    else:
        with pytest.raises(RuntimeError, match="no supported"):
            driver._build_action_options(node, "cost")


@pytest.mark.parametrize("kind", ["parallel_map", "resolve", "extract"])
def test_native_model_proposal_updates_actual_roles(kind: str) -> None:
    from copy import deepcopy
    from agent_memory.adapters.docetl.moar_directives import ModelSelection, execution_models

    original = {"name": "target", "type": kind, "model": "base"}
    if kind == "parallel_map":
        original["prompts"] = [{"model": "base", "prompt": "Read", "output_keys": ["x"]}]
    elif kind == "resolve":
        original.update(comparison_model="base", resolution_model="base")
    saved = deepcopy(original)
    directive = ModelSelection(allowed_model_list=["base", "chosen"])
    with patch(
        "docetl.reasoning_optimizer.directives.change_model_cost.completion",
        return_value=reply({"model": "chosen"}),
    ):
        operations, _, _ = directive.instantiate(
            operators=[original], target_ops=["target"], agent_llm="planner",
            global_default_model="base", message_history=[],
        )
    assert execution_models(operations[0], "base") == {"chosen"}
    assert original == saved


def test_model_options_use_current_candidate_default() -> None:
    from types import SimpleNamespace
    from agent_memory.adapters.docetl.moar_directives import ModelSelection

    driver = object.__new__(AdaptedSearch)
    driver.available_models = ["openai/canned-alternative"]
    action = ModelSelection(allowed_model_list=driver.available_models)
    driver.available_actions = {action}
    driver.directive_name_to_obj = {action.name: action}
    driver._kinds = {action.name: {"map"}}
    driver.root = SimpleNamespace(parsed_yaml={"default_model": "openai/canned-model"})
    op = {"type": "map", "name": "read"}
    candidate = SimpleNamespace(
        parsed_yaml={"default_model": "openai/canned-alternative", "operations": [op]},
        op_dict={"read": op}, used_actions={}, memo=[],
    )
    with pytest.raises(RuntimeError, match="no supported"):
        driver._build_action_options(candidate, "cost")


@pytest.mark.parametrize("failure", [None, "generation", "candidate"])
def test_expansion_trace_records_actual_options(tmp_path: Path, failure: str | None) -> None:
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, _ = setup_search(tmp_path, build_docetl_adapter(endpoint.base_url),
                                    query("map"), "change_model_cost", [{"text": "A1"}])
        target, action = driver._build_action_options(driver.root, "cost")[0]
        original_check = driver._check_targets

        def check(*args: Any) -> None:
            if failure == "candidate":
                raise ValueError("candidate test rejection")
            original_check(*args)

        driver._check_targets = check
        with (
            patch("docetl.moar.MOARSearch.litellm.completion",
                  return_value=reply({"directive": action, "operators": [target]})),
            patch("docetl.reasoning_optimizer.directives.change_model_cost.completion",
                  side_effect=RuntimeError("generation test rejection") if failure == "generation" else None,
                  return_value=reply({"model": "openai/canned-alternative"})),
        ):
            if failure:
                with pytest.raises(Exception):
                    driver.expand(driver.root, "cost")
            else:
                assert driver.expand(driver.root, "cost")
        records = [json.loads(line) for line in (tmp_path / "search" / "expansions.jsonl").read_text().splitlines()]
        assert len(records) == 1
        record = records[0]
        assert record["goal"] == "cost"
        assert record["options"] == [[target, action]]
        assert record["attempts"][0]["directive"] == action
        assert record["attempts"][0]["targets"] == [target]
        if failure:
            rejected = [a for a in record["attempts"] if a["status"] == "rejected"]
            assert rejected and rejected[0]["stage"] == failure
            if failure == "generation":
                assert "generation test rejection" in rejected[0]["error"]
            else:
                assert "candidate test rejection" in rejected[0]["error"]
        else:
            assert record["candidates"] and all(a["status"] == "accepted" for a in record["attempts"])


def test_search_uses_configured_planning_deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from moar_test_support import deployment

    bindings = deployment()
    bindings[0]["model_name"] = "planner"
    bindings[0]["litellm_params"]["model"] = "openai/gpt-4o-mini"
    monkeypatch.setenv("AM_TEST_VECTOR_KEY", "planning-only-key")
    original_send = httpx.Client.send
    sent = []
    answers = []

    def send(client: httpx.Client, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        if request.url.port != 9123:
            return original_send(client, request, **kwargs)
        body = json.loads(request.content)
        sent.append(body)
        assert request.headers["authorization"] == "Bearer planning-only-key"
        assert body["model"] == "gpt-4o-mini" and body["max_tokens"] == 200
        return httpx.Response(200, request=request, json={
            "id": "offline", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(answers.pop(0))}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        })

    monkeypatch.setattr(httpx.Client, "send", send)
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path, build_docetl_adapter(endpoint.base_url), query("map"), "change_model_cost",
            [{"text": "A1", "g": "A", "id": 1}], planning_model="planner", model_deployments=bindings,
            planning_kwargs={"max_tokens": 200},
        )
        target = next(name for name, op in driver.root.op_dict.items() if op["type"] == "map")
        answers.extend([{"directive": "change model cost", "operators": [target]},
                        {"model": "openai/canned-alternative"}])
        driver.search()
        assert not driver.failures
        assert len(sent) == 2 and not answers
        assert len(scored) == 2 and scored[0] == scored[1]
        assert driver.proposal_cost == 0


def test_candidate_accepts_provider_string_parameter(tmp_path: Path) -> None:
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, _ = setup_search(tmp_path, build_docetl_adapter(endpoint.base_url),
                                    query("map"), "change_model_cost", [{"text": "A1"}])
        driver.available_models.append("openai/gpt-6-astra")
        target, action = driver._build_action_options(driver.root, "cost")[0]
        ops = list(deepcopy(driver.root.op_dict).values())
        changed = next(op for op in ops if op["name"] == target)
        changed.update(model="openai/gpt-6-astra",
                       litellm_completion_kwargs={"reasoning_effort": "high"})
        child = driver.instantiate_node(driver.root, ops, action, [target], "cost", [])
        assert child.op_dict[target]["litellm_completion_kwargs"] == {"reasoning_effort": "high"}
        assert driver.root.op_dict[target].get("litellm_completion_kwargs") != {"reasoning_effort": "high"}


def test_native_model_selection_can_target_join_ranking(tmp_path: Path) -> None:
    from agent_memory.policy.relation import Relation

    a, b = [Relation(QueryExpr("materialized_view", params={"name": name, "columns": ("text",)}))
            for name in ("left", "right")]
    q = a.sem_join(b, instruction="Match {text:left} and {text:right}", k=1, how="outer").expr
    tables = {"left": [{"text": "A1"}, {"text": "A2"}],
              "right": [{"text": "B1"}, {"text": "B2"}, {"text": "B3"}]}
    with canned_model(map_answers={"is_match": True, "selected_right_ids": ["1"]}) as endpoint:
        driver, _, scored = setup_search(tmp_path, build_docetl_adapter(endpoint.base_url),
                                         q, "change_model_cost", tables)
        target, action = next(
            (name, action) for name, action in driver._build_action_options(driver.root, "cost")
            if driver.root.op_dict[name].get("am_join_k") == 1
        )
        assert driver.root.op_dict[target]["type"] == "map"
        split = len(endpoint.requests)
        with (
            patch("docetl.moar.MOARSearch.litellm.completion",
                  return_value=reply({"directive": action, "operators": [target]})),
            patch("docetl.reasoning_optimizer.directives.change_model_cost.completion",
                  return_value=reply(proposal("change_model_cost", {}))),
        ):
            driver.search()
        assert not driver.failures and len(scored) == 2
        child, = driver.root.children
        assert driver.root.cost == child.cost == 8 * 0.125
        assert driver.execution_cost == 2.0
        requests = endpoint.requests[split:]
        assert len(requests) == 16
        assert sum(r["model"] == "canned-alternative" for r in requests) == 2
        assert child.op_dict[target]["am_join_k"] == 1
        # The original six pair decisions and the two listwise questions are unchanged.
        assert [r["messages"] for r in requests[:8]] == [r["messages"] for r in requests[8:]]


@pytest.mark.parametrize("key", ["api_key", "api_base", "extra_headers", "extra_body",
                                 "drop_params", "response_format", "unknown_option"])
def test_candidate_parameters_do_not_override_call_contract(key: str) -> None:
    from agent_memory.adapters.docetl.moar_calls import validate_parameters

    with pytest.raises(ValueError, match=key) as error:
        validate_parameters("openai/gpt-6-astra", {key: "private-value"})
    assert "private-value" not in str(error.value)


def test_provider_dropping_is_detected_without_changing_globals(monkeypatch) -> None:
    import litellm
    from agent_memory.adapters.docetl.moar_calls import validate_parameters

    monkeypatch.setattr(litellm, "drop_params", True)
    validate_parameters("openai/gpt-6-astra", {"reasoning_effort": "high"})
    with pytest.raises(ValueError, match="temperature"):
        validate_parameters("openai/gpt-6-astra", {"temperature": 0.2})
    assert litellm.drop_params is True


def test_native_search_planning_options_are_instance_local(tmp_path: Path) -> None:
    import litellm

    options = {"max_tokens": 12000, "timeout": 180, "reasoning_effort": "high",
               "num_retries": 2, "caching": False}
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path, build_docetl_adapter(endpoint.base_url), query("map"),
            "change_model_cost", [{"text": "A1", "g": "A", "id": 1}], planning_kwargs=options,
            planning_model="openai/gpt-6-astra",
        )
        options["timeout"] = 999
        target, action = driver._build_action_options(driver.root, "cost")[0]
        with (
            patch.object(litellm, "completion", return_value=reply(
                {"directive": action, "operators": [target]})) as choose,
            patch("docetl.reasoning_optimizer.directives.change_model_cost.completion",
                  return_value=reply(proposal("change_model_cost", {}))) as generate,
        ):
            driver.search()
            assert litellm.completion is choose
        assert len(scored) == 2 and not driver.failures
        for call in (choose.call_args, generate.call_args):
            for key, value in driver.planning_kwargs.items():
                assert call.kwargs[key] == value
            assert call.kwargs["timeout"] == 180
        # Business requests use the unchanged operator configuration.
        assert all("reasoning_effort" not in raw for raw in endpoint.requests)


def test_overlapping_planning_scopes_do_not_share_options() -> None:
    from concurrent.futures import ThreadPoolExecutor
    import litellm
    from agent_memory.adapters.docetl.moar_calls import planning_calls

    barrier = Barrier(2)

    def run(tokens: int) -> dict:
        with planning_calls({"max_tokens": tokens}):
            barrier.wait(timeout=10)
            result = litellm.completion(model="test")
            barrier.wait(timeout=10)
            return result

    with patch.object(litellm, "completion", side_effect=lambda **kwargs: kwargs) as call:
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(run, (7000, 9000))) == [
                {"model": "test", "max_tokens": 7000}, {"model": "test", "max_tokens": 9000},
            ]
        assert litellm.completion is call
        assert litellm.completion(model="business") == {"model": "business"}


@pytest.mark.parametrize(
    "strategy,kind",
    [
        ("change_model_cost", "map"),
        ("change_model_cost", "filter"),
        ("change_model_cost", "grouped"),
        ("gleaning", "map"),
        ("gleaning", "filter"),
        ("reduce_gleaning", "grouped"),
        ("reduce_gleaning", "global"),
        ("chaining", "map"),
        ("chaining", "composed"),
        ("reduce_chaining", "grouped"),
        ("reduce_chaining", "global"),
        ("hierarchical_reduce", "grouped"),
        ("hierarchical_reduce", "global"),
    ],
)
def test_native_search_public_queries(tmp_path: Path, strategy: str, kind: str) -> None:
    rows = [
        {"g": "A", "text": "A1", "id": 2**53 + 1},
        {"g": "A", "text": "A1", "id": 2**53 + 1},
        {"g": "B", "text": "B1", "id": 3},
    ]
    with canned_model(
        map_answers={
            "summary": contents,
            "detail": contents,
            "bucket": "bucket",
            "keep_row": True,
            "should_refine": False,
        }
    ) as endpoint:
        driver, cfg, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query(kind, True),
            strategy,
            rows,
        )
        original = deepcopy(driver.root.parsed_yaml)
        options = driver._build_action_options(driver.root, driver.goal)
        target, native_name = options[0]
        assert all(driver.root.op_dict[n]["type"] != "am_rows" for n, _ in options)
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": native_name, "operators": [target]}),
            ),
            patch(
                f"docetl.reasoning_optimizer.directives.{strategy}.completion",
                return_value=reply(proposal(strategy, driver.root.op_dict[target])),
            ) as generate,
        ):
            driver.search()
        if strategy in {"gleaning", "reduce_gleaning"}:
            schema = generate.call_args.kwargs["response_format"].model_json_schema()
            assert "model" in schema["required"]
            assert schema["properties"]["model"]["enum"] == driver.available_models
            assert "default" not in schema["properties"]["model"]
        assert not driver.failures
        assert driver.iteration_count == 1 and len(driver.root.children) == 1
        child = driver.root.children[0]
        assert len(scored) == 2
        assert driver.root.parsed_yaml == original
        assert child.parsed_yaml["datasets"] == cfg["datasets"]
        for node in (driver.root, child):
            assert node.result_path
            audit = json.loads(
                Path(node.result_path).with_suffix(".cost.json").read_text()
            )
            assert node.cost == sum(r["cost_usd"] for r in audit["calls"])
        counts = {"map": 3, "composed": 6, "filter": 3, "grouped": 2, "global": 1}
        expected_calls = counts[kind]
        if strategy in {"gleaning", "reduce_gleaning"}:
            expected_calls *= 2
        elif strategy in {"chaining", "reduce_chaining"}:
            expected_calls += len(rows)
        elif strategy == "hierarchical_reduce":
            expected_calls = len(rows) + 2 * counts[kind]
        assert driver.root.cost == counts[kind] * 0.125
        assert child.cost == expected_calls * 0.125
        assert driver.total_search_cost == driver.root.cost + child.cost + 0.03125
        assert driver.execution_cost == driver.root.cost + child.cost
        assert driver.proposal_cost == 0.03125


@pytest.mark.parametrize("strategy", ["gleaning", "reduce_gleaning"])
@pytest.mark.parametrize("bad_model", [None, "openai/not-allowed"])
def test_gleaning_generation_retries_with_the_same_model_contract(
    strategy: str, bad_model: str | None,
) -> None:
    from docetl.reasoning_optimizer.instantiate_schemas import GleaningInstantiateSchema
    from agent_memory.adapters.docetl.moar_directives import adapted_gleaning

    native = P1_STRATEGIES[strategy][0]
    first = adapted_gleaning(native, ["openai/check-a", "openai/check-b"])
    second = adapted_gleaning(native, ["openai/check-c"])
    op = {"name": "summary", "type": "map", "model": "openai/writer",
          "prompt": "Read {{ input.text }}", "output": {"schema": {"summary": "string"}}}
    if strategy == "reduce_gleaning":
        op.update(type="reduce", reduce_key=["g"],
                  prompt="Read {% for input in inputs %}{{ input.text }}{% endfor %}")
    original = deepcopy(op)
    invalid = {"validation_prompt": "Check completeness.", "num_rounds": 1}
    if bad_model is not None:
        invalid["model"] = bad_model
    valid = {**invalid, "model": "openai/check-b"}
    with patch(f"docetl.reasoning_optimizer.directives.{strategy}.completion",
               side_effect=[reply(invalid), reply(valid)]) as generate:
        operations, history, cost = first.instantiate(
            operators=[deepcopy(op)], target_ops=["summary"], agent_llm="offline",
            message_history=[], global_default_model="openai/writer",
        )
    assert generate.call_count == 2 and cost == 0.03125
    assert operations[0]["gleaning"]["model"] == "openai/check-b"
    assert op == original
    sent_schema = generate.call_args.kwargs["response_format"]
    assert sent_schema.model_json_schema()["properties"]["model"]["enum"] == [
        "openai/check-a", "openai/check-b"]
    assert "gpt-4o-mini" not in history[0]["content"]
    assert "openai/check-a" in history[0]["content"]
    assert "openai/check-b" in history[0]["content"]
    assert second.instantiate_schema_type.model_json_schema()["properties"]["model"]["enum"] == ["openai/check-c"]
    assert GleaningInstantiateSchema.model_fields["model"].default == "gpt-4o-mini"
    with pytest.raises(ValueError, match="Jinja"):
        sent_schema.model_validate({**valid, "validation_prompt": "Check {{ input.text }}"})
    with patch(f"docetl.reasoning_optimizer.directives.{strategy}.completion",
               return_value=reply(invalid)) as generate:
        with pytest.raises(ValueError, match="model"):
            first.llm_instantiate(op, "offline", [])
    assert generate.call_count == 3


@pytest.mark.parametrize("strategy,kind", [("gleaning", "map"), ("reduce_gleaning", "grouped")])
def test_searches_bind_their_own_self_check_models(
    tmp_path: Path, strategy: str, kind: str,
) -> None:
    config = DocetlAdapter(model="openai/writer").export_pipeline(query(kind))
    tables = {name: [] for name in config["datasets"]}
    for spec in config["datasets"].values():
        spec["path"] = []
    config["pipeline"]["output"]["path"] = str(tmp_path / "baseline.json")
    path = tmp_path / "baseline.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    searches = [AdaptedSearch(
        str(path), models=[model], planning_model="offline-planner", sample=tables,
        evaluate=lambda _: {"exact": 1.0}, metric="exact", strategies=[strategy],
        output_dir=str(tmp_path / str(index)),
    ) for index, model in enumerate(("openai/reviewer-a", "openai/reviewer-b"))]
    for driver in searches:
        (action,) = driver.available_actions
        target, _ = driver._build_action_options(driver.root, "acc")[0]
        valid = {"validation_prompt": "Check facts.", "num_rounds": 1,
                 "model": driver.available_models[0]}
        with patch(f"docetl.reasoning_optimizer.directives.{strategy}.completion",
                   return_value=reply(valid)) as generate:
            operations, _, _ = action.instantiate(
                operators=deepcopy(driver.root.parsed_yaml["operations"]),
                target_ops=[target], agent_llm="offline-planner", message_history=[],
                global_default_model="openai/writer",
            )
        schema = generate.call_args.kwargs["response_format"].model_json_schema()
        assert schema["properties"]["model"]["enum"] == driver.available_models
        changed = next(op for op in operations if op["name"] == target)
        assert changed["gleaning"]["model"] == driver.available_models[0]
        # An existing writer is not automatically an allowed new reviewer.
        changed["gleaning"]["model"] = "openai/writer"
        with pytest.raises(ValueError, match=f"{target!r} gleaning.model 'openai/writer'"):
            driver.instantiate_node(driver.root, operations, action.name, [target], "acc", [])


@pytest.mark.parametrize(
    "strategy,kind,generated",
    [
        ("chaining", "map", "extract"),
        ("hierarchical_reduce", "grouped", "partial"),
    ],
)
def test_candidate_can_be_rewritten_again(
    tmp_path: Path, strategy: str, kind: str, generated: str
) -> None:
    rows = [{"g": "A", "text": "one", "id": 1}]
    with canned_model(
        map_answers={"summary": "summary", "detail": "detail"}
    ) as endpoint:
        driver, cfg, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query(kind),
            strategy,
            rows,
            strategies=[strategy, "change_model_cost"],
            max_iterations=3,
            goal="cost",
        )
        # Keep the native search, selection, expansion and directive code active.
        action = driver.directive_name_to_obj["change model cost"]
        target = next(
            n
            for n, op in driver.root.op_dict.items()
            if op["type"] == ("map" if kind == "map" else "reduce")
        )
        selected = []
        build_prompt = driver._expansion_prompt

        def prompt(node: Any, options: list, goal: str) -> tuple[str, str]:
            selected.append(node)
            return build_prompt(node, options, goal)

        def choose(**kwargs: Any) -> Any:
            if len(selected) == 1:
                return reply({"directive": strategy, "operators": [target]})
            if len(selected) == 2 or generated in selected[-1].op_dict:
                name = generated if generated in selected[-1].op_dict else target
                return reply({"directive": action.name, "operators": [name]})
            return reply({"directive": strategy, "operators": [target]})

        with ExitStack() as stack:
            stack.enter_context(
                patch.object(driver, "_expansion_prompt", side_effect=prompt)
            )
            stack.enter_context(
                patch("docetl.moar.MOARSearch.litellm.completion", side_effect=choose)
            )
            stack.enter_context(
                patch(
                    f"docetl.reasoning_optimizer.directives.{strategy}.completion",
                    return_value=reply(proposal(strategy, driver.root.op_dict[target])),
                )
            )
            stack.enter_context(
                patch(
                    "docetl.reasoning_optimizer.directives.change_model_cost.completion",
                    return_value=reply({"model": "openai/canned-alternative"}),
                )
            )
            driver.search()
        assert not driver.failures
        assert len(driver.root.children) == 2
        (grandchild,) = [
            grandchild
            for child in driver.root.children
            for grandchild in child.children
        ]
        assert grandchild.op_dict[generated]["model"] == "openai/canned-alternative"
        assert grandchild.parsed_yaml["datasets"] == cfg["datasets"]
        assert selected[2] is not driver.root
        assert len(scored) == 4
        assert driver.iteration_count == 3


def test_strategy_registry_is_bounded() -> None:
    assert set(P1_STRATEGIES) == {
        "change_model_cost",
        "gleaning",
        "reduce_gleaning",
        "chaining",
        "reduce_chaining",
        "hierarchical_reduce",
    }


def test_bad_filter_candidate_is_not_scored(tmp_path: Path) -> None:
    rows = [{"g": "A", "text": "A1", "id": 1}]
    with canned_model(
        map_answers={
            "keep_row": lambda raw: "maybe" if "canned-alternative" in raw else True
        }
    ) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("filter"),
            "change_model_cost",
            rows,
        )
        target, native_name = driver._build_action_options(driver.root, "cost")[0]
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": native_name, "operators": [target]}),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.change_model_cost.completion",
                return_value=reply({"model": "openai/canned-alternative"}),
            ),
        ):
            driver.search()
        (child,) = driver.root.children
        assert child.cost == -1 and child.sample_result == []
        assert len(scored) == 1
        assert driver.failures[-1]["stage"] == "evaluation"


def test_bad_generated_map_cannot_drop_a_reduce_member(tmp_path: Path) -> None:
    rows = [
        {"g": "A", "text": "A1", "id": 1},
        {"g": "A", "text": "A2", "id": 2},
    ]
    with canned_model(
        map_answers={
            "summary": contents,
            "detail": lambda raw: 123 if "A2" in raw else "A1",
        }
    ) as endpoint:
        driver, _, _ = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("grouped"),
            "reduce_chaining",
            rows,
        )
        # A quality evaluator must never be asked to detect execution failures.
        scored = []

        def evaluate(path: str) -> dict[str, float]:
            scored.append(json.loads(Path(path).read_text()))
            return {"exact": 1.0}

        driver.evaluate_func = evaluate
        target, action = driver._build_action_options(driver.root, "acc")[0]
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": action, "operators": [target]}),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.reduce_chaining.completion",
                return_value=reply(
                    proposal("reduce_chaining", driver.root.op_dict[target])
                ),
            ),
        ):
            frontier = driver.search()
        assert scored == [[{"g": "A", "summary": "A1|A2"}]]
        (child,) = driver.root.children
        assert child.cost == -1 and child.sample_result == []
        assert child not in frontier and not Path(child.result_path).exists()
        assert driver.failures[-1]["stage"] == "evaluation"
        assert "one valid output per input row" in driver.failures[-1]["error"]


@pytest.mark.parametrize("count", [0, 2])
def test_checked_map_preserves_empty_and_duplicate_rows(
    tmp_path: Path, count: int
) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from agent_memory.adapters.docetl.moar_graph import CandidateGraph

    rows = [{"g": "A", "text": "A1", "id": 2**53 + 1}] * count
    with canned_model(map_answers={"summary": contents}) as endpoint:
        cfg = build_docetl_adapter(endpoint.base_url).export_pipeline(query("map"))
        for spec in cfg["datasets"].values():
            spec["path"] = rows
        cfg["bypass_cache"] = True
        cg = CandidateGraph(cfg)
        assert any(op["type"] == "map" for op in cg.optimizer_config["operations"])
        executable = cg.executable()
        assert any(op["type"] == "am_map" for op in executable["operations"])
        runner = AdaptedDSLRunner(executable)
        actual, _ = runner.run()
        assert actual == [{**row, "summary": "A1"} for row in rows]
        assert len(endpoint.requests) == count
        assert runner.total_cost == count * 0.125


def test_workers_do_not_spend_attempts_on_an_exhausted_action(tmp_path: Path) -> None:
    from docetl.moar.MOARSearch import MOARSearch

    rows = [{"g": "A", "text": "A1", "id": 1}]
    with canned_model(
        map_answers={"summary": contents, "should_refine": False}
    ) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("map"),
            "gleaning",
            rows,
            max_iterations=6,
            max_concurrent_agents=2,
        )
        target, action = driver._build_action_options(driver.root, "acc")[0]
        barrier = Barrier(2)
        native_iteration = MOARSearch.search_iteration

        def compete(search: Any) -> bool:
            barrier.wait(timeout=10)
            return native_iteration(search)

        with (
            patch.object(MOARSearch, "search_iteration", compete),
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": action, "operators": [target]}),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.gleaning.completion",
                return_value=reply(proposal("gleaning", {})),
            ),
        ):
            driver.search()
        assert driver._attempts == driver.iteration_count == 1
        assert len(scored) == 2 and not driver.failures
        assert driver._active_iterations == 0


@pytest.mark.parametrize("workers", [1, 2])
def test_exhausted_parent_still_searches_children(tmp_path: Path, workers: int) -> None:
    rows = [{"g": "A", "text": "A1", "id": 1}]
    with canned_model(
        map_answers={"summary": contents, "should_refine": False}
    ) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("map"),
            "gleaning",
            rows,
            strategies=["gleaning", "change_model_cost"],
            max_iterations=8,
            max_concurrent_agents=workers,
            goal="cost",
        )
        selected = []
        current_models = []
        native_prompt = driver._expansion_prompt

        def prompt(node: Any, options: list, goal: str) -> tuple[str, str]:
            selected.append(options[0])
            current_models.append(
                node.op_dict[options[0][0]].get(
                    "model", node.parsed_yaml["default_model"]
                )
            )
            return native_prompt(node, options, goal)

        def choose(**kwargs: Any) -> Any:
            name, action = selected[-1]
            return reply({"directive": action, "operators": [name]})

        with (
            patch.object(driver, "_expansion_prompt", side_effect=prompt),
            patch("docetl.moar.MOARSearch.litellm.completion", side_effect=choose),
            patch(
                "docetl.reasoning_optimizer.directives.gleaning.completion",
                return_value=reply(proposal("gleaning", {})),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.change_model_cost.completion",
                side_effect=lambda **_: reply(
                    {
                        "model": "openai/canned-model"
                        if current_models[-1] == "openai/canned-alternative"
                        else "openai/canned-alternative"
                    }
                ),
            ),
        ):
            driver.search()
        assert not driver.failures
        grandchildren = [n for child in driver.root.children for n in child.children]
        assert len(grandchildren) == 2
        assert all(
            n.op_dict[
                next(name for name, op in n.op_dict.items() if op["type"] == "map")
            ].get("gleaning")
            for n in grandchildren
        )
        assert len(scored) == driver.iteration_count + 1
        assert driver._attempts == driver.iteration_count < 8


def test_failed_proposal_consumes_attempt_not_unbounded_retries(tmp_path: Path) -> None:
    rows = [{"g": "A", "text": "A1", "id": 1}]
    with canned_model(map_answers={"summary": contents}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("map"),
            "chaining",
            rows,
        )
        with patch(
            "docetl.moar.MOARSearch.litellm.completion",
            return_value=reply({"directive": "not_registered", "operators": []}),
        ) as completion:
            driver.search()
        assert completion.call_count == 3  # Native directive-selection retry limit.
        assert not driver.root.children and len(scored) == 1
        assert driver._attempts == 1 and driver.iteration_count == 0 and driver.failures
        with pytest.raises(RuntimeError, match="already run"):
            driver.search()


def test_bad_metrics_fail_baseline_without_search(tmp_path: Path) -> None:
    rows = [{"g": "A", "text": "A1", "id": 1}]
    with canned_model(map_answers={"summary": contents}) as endpoint:
        driver, _, _ = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("map"),
            "chaining",
            rows,
        )
        driver.evaluate_func = lambda _: {"different_metric": 1.0}
        with patch("docetl.moar.MOARSearch.litellm.completion") as completion:
            with pytest.raises(RuntimeError, match="baseline evaluation failed"):
                driver.search()
        completion.assert_not_called()
        assert driver.failures and not driver.root.children


def test_inapplicable_strategy_does_not_request_a_proposal(tmp_path: Path) -> None:
    rows = [{"g": "A", "text": "A1", "id": 1}]
    with canned_model(map_answers={"summary": contents}) as endpoint:
        driver, _, _ = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("map"),
            "hierarchical_reduce",
            rows,
        )
        with patch("docetl.moar.MOARSearch.litellm.completion") as completion:
            driver.search()
        completion.assert_not_called()
        assert not driver.root.children and not driver.failures
        assert driver._attempts == 0


def test_topics_native_search_preserves_shared_results(tmp_path: Path) -> None:
    from moar_test_support import topics_case

    q, old, fresh, answers = topics_case()
    first, prior = q.inputs[0].inputs
    delta = first.inputs[0].inputs[0]
    tables = {prior.params["name"]: old, delta.params["name"]: fresh}
    with canned_model(
        map_answers={
            **answers,
            "detail": lambda raw: " ".join(re.findall(r"detail-[a-z0-9]+", raw)),
        }
    ) as endpoint:
        driver, cfg, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            q,
            "reduce_chaining",
            tables,
        )
        target, action = driver._build_action_options(driver.root, "acc")[0]
        op = driver.root.op_dict[target]
        rewrite = {
            "map_name": "extract",
            "map_prompt": "Read {{ input.body }}",
            "new_key": "detail",
            "modified_reduce_prompt": op["prompt"].replace("row['body']", "row.detail"),
        }
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": action, "operators": [target]}),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.reduce_chaining.completion",
                return_value=reply(rewrite),
            ),
        ):
            driver.search()
        assert not driver.failures and len(scored) == 2
        (child,) = driver.root.children
        assert child.parsed_yaml["datasets"] == cfg["datasets"]
        assert driver.root.cost == 16 * 0.125
        assert child.cost == 21 * 0.125


def test_join_model_search_retains_both_inputs_and_unmatched_rows(
    tmp_path: Path,
) -> None:
    from agent_memory.policy.relation import Relation

    a, b = [
        Relation(
            QueryExpr("materialized_view", params={"name": n, "columns": ("text",)})
        )
        for n in ("a", "b")
    ]
    q = a.sem_join(
        b, instruction="Match {text:left} and {text:right}", how="outer"
    ).expr
    tables = {
        "a": [{"text": "A1"}, {"text": "A2"}],
        "b": [{"text": "B1"}, {"text": "B2"}],
    }
    with canned_model(
        map_answers={"is_match": lambda raw: "A1" in raw and "B1" in raw}
    ) as endpoint:
        driver, cfg, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            q,
            "change_model_cost",
            tables,
        )
        target, action = driver._build_action_options(driver.root, "cost")[0]
        assert driver.root.op_dict[target]["type"] == "equijoin"
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": action, "operators": [target]}),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.change_model_cost.completion",
                return_value=reply({"model": "openai/canned-alternative"}),
            ),
        ):
            driver.search()
        assert not driver.failures and len(scored) == 2 and len(scored[-1]) == 3
        (child,) = driver.root.children
        assert child.parsed_yaml["datasets"] == cfg["datasets"]
        assert child.parsed_yaml["pipeline"]["steps"] == cfg["pipeline"]["steps"]
        assert child.cost == driver.root.cost == 4 * 0.125
        saved = yaml.safe_load(Path(child.yaml_file_path).read_text())
        assert (
            next(op for op in saved["operations"] if op["name"] == target)["type"]
            == "am_equijoin"
        )
