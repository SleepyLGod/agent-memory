"""Native Resolve and whole-graph proposals preserve executable AM boundaries."""

from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("am_docetl_runner")

from adapter_support import build_docetl_adapter, canned_model
from agent_memory import Log
from agent_memory.policy.logical import QueryExpr
from moar_test_support import (
    agent_response,
    offline as offline,
    proposal,
    query,
    reply,
    setup_search,
)


def test_graph_rewrite_native_request_uses_closed_wire_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from docetl.reasoning_optimizer.directives.agent_utils import AgenticDirectiveRunner
    from agent_memory.adapters.docetl.moar_rewrites import GraphRewriteSchema

    steps = [{"name": "join", "inputs": {"left": "a", "right": "b"},
              "operations": ["match"], "metadata": {"custom": 2**53 + 1}}]
    outputs = {"old_result": "join"}
    answer = {"search_replace_edits": [], "steps": json.dumps(steps),
              "outputs": json.dumps(outputs)}
    requests = []

    def check_objects(value: object) -> None:
        if isinstance(value, dict):
            if value.get("type") == "object":
                assert value.get("additionalProperties") is False
                assert set(value.get("required", [])) == set(value.get("properties", {}))
            for child in value.values():
                check_objects(child)
        elif isinstance(value, list):
            for child in value:
                check_objects(child)

    def send(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        assert str(request.url) == "https://api.openai.com/v1/responses"
        body = json.loads(request.content)
        fmt = body["text"]["format"]
        requests.append(fmt)
        check_objects(fmt["schema"])
        if fmt["name"] == "GraphRewriteSchema":
            payload = answer
            for name in ("steps", "outputs"):
                assert {v["type"] for v in fmt["schema"]["properties"][name]["anyOf"]} == {"string", "null"}
        else:
            payload = {"action": "output_schema", "reasoning": "Ready", "operator_name": None}
        return httpx.Response(200, request=request, json={
            "id": "resp_test", "object": "response", "created_at": 1,
            "status": "completed", "model": body["model"],
            "output": [{"id": "msg_test", "type": "message", "role": "assistant",
                        "status": "completed", "content": [{"type": "output_text",
                        "text": json.dumps(payload), "annotations": []}]}],
            "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20},
        })

    monkeypatch.setattr(httpx.Client, "send", send)
    agent = AgenticDirectiveRunner(input_data=[{"text": "A"}],
                                  agent_llm="openai/responses/gpt-6.2-sol")
    result, _, _ = agent.run_agentic_loop(
        system_prompt="Rewrite the query", initial_user_message="Preserve shared inputs",
        response_schema=GraphRewriteSchema,
    )
    assert result.steps == steps and result.outputs == outputs
    assert [r["name"] for r in requests] == ["AgentDecision", "GraphRewriteSchema"]


@pytest.mark.parametrize("fields", [
    {"steps": "not json", "outputs": "{}"},
    {"steps": "{}", "outputs": "{}"},
    {"steps": "[]", "outputs": '{"old": 1}'},
    {"steps": "[]", "outputs": None},
])
def test_graph_rewrite_rejects_invalid_wiring_text(fields: dict) -> None:
    from pydantic import ValidationError
    from agent_memory.adapters.docetl.moar_rewrites import GraphRewriteSchema

    with pytest.raises(ValidationError):
        GraphRewriteSchema(search_replace_edits=[], **fields)


def test_arbitrary_resolve_proposal_uses_configured_vectors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from moar_test_support import deployment

    monkeypatch.setenv("AM_TEST_VECTOR_KEY", "resolve-only-fake-key")
    original_send = httpx.Client.send
    vectors = []
    def send(client, request, **kwargs):
        if request.url.port != 9123:
            return original_send(client, request, **kwargs)
        body = json.loads(request.content)
        vectors.append(body)
        size = len(body["input"])
        return httpx.Response(200, request=request, json={
            "object": "list", "model": body["model"],
            "data": [{"object": "embedding", "index": i, "embedding": [float(i == j) for j in range(size)]} for i in range(size)],
            "usage": {"prompt_tokens": size, "total_tokens": size},
        })
    monkeypatch.setattr(httpx.Client, "send", send)
    rows = [{"text": f"E{i}", "summary": "ok", "id": 2**53 + i} for i in range(11)]
    q = Log({"text": "string", "summary": "string", "id": "integer"}).sem_map(
        instruction="Read {text}", output_cols=["summary"]
    ).expr
    with canned_model(map_answers={"summary": "ok", "is_match": False}) as endpoint:
        driver, _, scored = setup_search(tmp_path, build_docetl_adapter(endpoint.base_url), q,
                                        "arbitrary_rewrite", rows, embedding_models=["vectors"])
        driver.root.parsed_yaml["embedding_model_list"] = deployment()
        assert driver.simulate(driver.root)[0] > 0
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        original = driver.root.op_dict[target]
        replacement = {**original, "type": "resolve", "embedding_model": "vectors", "blocking_keys": ["text"],
                       "comparison_prompt": "Compare {{ input1.text }} and {{ input2.text }}",
                       "resolution_prompt": "Normalize {% for input in inputs %}{{ input.text }}{% endfor %}"}
        operations = driver.directive_name_to_obj["arbitrary_rewrite"]._order_ops_by_pipeline_steps(
            driver.root.parsed_yaml["operations"], driver.root.parsed_yaml
        )
        changed = [replacement if op["name"] == target else op for op in operations]
        payload = {"search_replace_edits": [{"search": json.dumps(operations, indent=4),
                   "replace": json.dumps(changed, indent=4), "reasoning": "Resolve before returning summaries"}]}
        generate = agent_response(payload)
        def proposal_call(**kwargs):
            assert "Available embedding models" in str(kwargs["messages"])
            assert "vectors" in str(kwargs["messages"])
            return generate(**kwargs)
        with patch("docetl.moar.MOARSearch.litellm.completion", return_value=reply({"directive": "arbitrary_rewrite", "operators": [target]})), patch("docetl.reasoning_optimizer.directives.agent_utils.completion", side_effect=proposal_call):
            children = driver.expand(driver.root, "acc")
        assert children, driver.failures
        assert children[0].op_dict[target]["type"] == "resolve"
        assert driver.simulate(children[0])[0] >= 0, driver.failures
        assert len(vectors) == 1 and vectors[0]["model"] == "team/encoder"
        assert scored[0] == scored[-1]


@pytest.mark.parametrize("share", [False, True])
def test_arbitrary_configuration_rewrite_and_shared_result(
    tmp_path: Path, share: bool
) -> None:
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        mapped = Log({"text": "string"}).sem_map(
            instruction="Read {text}", output_cols=["summary"]
        )
        q = mapped.concat(mapped).expr
        if share:
            reference = QueryExpr(
                "materialized_view",
                params={"name": "shared", "columns": ("text", "summary")},
            )
            q = QueryExpr(
                "let",
                inputs=(
                    mapped.expr,
                    QueryExpr("concat", inputs=(reference, reference)),
                ),
                params={"name": "shared"},
            )
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            q,
            "arbitrary_rewrite",
            [{"text": "A1"}, {"text": "A1"}],
            strategies=["arbitrary_rewrite", "change_model_cost"],
        )
        endpoint.requests.clear()
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        before = deepcopy(driver.root.parsed_yaml)
        payload = {
            "search_replace_edits": [
                {
                    "search": json.dumps(driver.root.op_dict[target]["prompt"]),
                    "replace": json.dumps("Read carefully {{ input.text }}"),
                    "reasoning": "Clarify the task",
                }
            ]
        }
        if share:
            operations = driver.directive_name_to_obj[
                "arbitrary_rewrite"
            ]._order_ops_by_pipeline_steps(before["operations"], before)
            changed_ops = [
                dict(op, name="renamed_map") if op["name"] == target else op
                for op in operations
            ]
            steps = deepcopy(before["pipeline"]["steps"])
            for step in steps:
                step["operations"] = [
                    "renamed_map" if n == target else n for n in step["operations"]
                ]
            payload = {
                "search_replace_edits": [
                    {
                        "search": json.dumps(operations, indent=4),
                        "replace": json.dumps(changed_ops, indent=4),
                        "reasoning": "Rename a shared producer without changing its consumers",
                    }
                ],
                "steps": json.dumps(steps),
                "outputs": json.dumps({before["pipeline"]["steps"][-1]["name"]: steps[-1]["name"]}),
            }
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply(
                    {"directive": "arbitrary_rewrite", "operators": [target]}
                ),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.agent_utils.completion",
                side_effect=agent_response(payload),
            ),
        ):
            driver.search()
        assert not driver.failures, driver.failures
        assert scored and all(
            rows == [{"text": "A1", "summary": "ok"}] * 4 for rows in scored
        )
        assert driver.root.parsed_yaml == before
        child = driver.root.children[0]
        if not share:
            assert child.op_dict[target]["prompt"] == "Read carefully {{ input.text }}"
        assert len(endpoint.requests) == (4 if share else 8)
        next_target = "renamed_map" if share else target
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply(
                    {"directive": "change model cost", "operators": [next_target]}
                ),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.change_model_cost.completion",
                return_value=reply({"model": "openai/canned-alternative"}),
            ),
        ):
            descendant = driver.expand(child, "cost")[0]
        assert driver.simulate(descendant)[0] >= 0, driver.failures
        assert descendant.op_dict[next_target]["model"] == "openai/canned-alternative"
        if not share:
            untouched = next(
                n
                for n, op in child.op_dict.items()
                if op["type"] == "map" and n != next_target
            )
            assert (untouched, "change model cost") in driver._build_action_options(
                descendant, "cost"
            )


def test_native_blocking_is_not_an_immutable_query_parameter() -> None:
    from agent_memory.adapters.docetl.moar_graph import CandidateGraph

    log = Log({"text": "string"})
    q = log.alias("left").sem_join(
        log.alias("right"), instruction="Match {text:left} and {text:right}"
    ).expr
    with canned_model() as endpoint:
        cfg = build_docetl_adapter(endpoint.base_url).export_pipeline(q)
    graph = CandidateGraph(cfg)
    operations = graph.optimizer_config["operations"]
    join = next(op for op in operations if op["type"] == "equijoin")
    join["blocking_conditions"] = ["left['text'] == right['text']"]
    candidate = graph.replace([join["name"]], operations)
    actual = next(op for op in candidate["operations"] if op["name"] == join["name"])
    assert actual["blocking_conditions"] == join["blocking_conditions"]


def test_arbitrary_rewrite_preserves_named_outer_join_inputs(tmp_path: Path) -> None:
    from agent_memory.policy.relation import Relation

    left, right = [
        Relation(
            QueryExpr(
                "materialized_view",
                params={
                    "name": name,
                    "columns": ("text", "id"),
                },
            )
        )
        for name in ("left_table", "right_table")
    ]
    q = left.sem_join(
        right, instruction="Match {text:left} and {text:right}", how="outer"
    ).expr
    tables = {
        "left_table": [{"text": "A", "id": 2**53 + 1}, {"text": "B", "id": 2**53 + 2}],
        "right_table": [{"text": "C", "id": 2**53 + 3}],
    }
    with canned_model(map_answers={"is_match": False}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            q,
            "arbitrary_rewrite",
            tables,
        )
        endpoint.requests.clear()
        target = next(
            n for n, op in driver.root.op_dict.items() if op["type"] == "equijoin"
        )
        original = driver.root.op_dict[target]["comparison_prompt"]
        payload = {
            "search_replace_edits": [
                {
                    "search": json.dumps(original),
                    "replace": json.dumps(original + " Compare explicitly."),
                    "reasoning": "Clarify comparison",
                }
            ]
        }
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply(
                    {"directive": "arbitrary_rewrite", "operators": [target]}
                ),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.agent_utils.completion",
                side_effect=agent_response(payload),
            ),
        ):
            driver.search()
        assert not driver.failures, driver.failures
        assert len(scored) == 2 and len(endpoint.requests) == 4
        for rows in scored:
            assert [(r["text:left"], r["text:right"]) for r in rows] == [
                ("A", None),
                ("B", None),
                (None, "C"),
            ]
            assert [r["id:left"] for r in rows] == [2**53 + 1, 2**53 + 2, None]
            assert rows[-1]["id:right"] == 2**53 + 3


def test_graph_samples_keep_named_inputs_and_updates_separate() -> None:
    from types import SimpleNamespace
    from agent_memory.adapters.docetl.moar_rewrites import graph_samples

    node = SimpleNamespace(
        sample_operation_inputs={
            "one": {"step/join": {"left": [{"x": 1}], "right": []}},
            "two": {"step/join": {"left": [], "right": [{"x": 2}]}},
        }
    )
    samples = graph_samples(node)
    assert [s["sample"] for s in samples] == ["one", "two"]
    assert samples[0]["operator_inputs"]["step/join"]["right"] == []
    samples[0]["operator_inputs"]["step/join"]["left"][0]["x"] = 99
    assert node.sample_operation_inputs["one"]["step/join"]["left"][0]["x"] == 1


def test_resolve_insertion_keeps_a_shared_map_single_execution(tmp_path: Path) -> None:
    import yaml
    from agent_memory.adapters.docetl.moar_search import AdaptedSearch
    from moar_test_support import graph

    cfg = graph()
    cfg["datasets"]["raw"]["path"] = [{"text": "A"}, {"text": "B"}]
    cfg["bypass_cache"] = True
    cfg["operations"] = [
        {
            "name": "extract",
            "type": "map",
            "prompt": "Extract {{ input.text }}",
            "output": {"schema": {"category": "string"}},
        },
        *[
            {
                "name": name,
                "type": "reduce",
                "reduce_key": "_all",
                "prompt": "Summarize {% for input in inputs %}{{ input.category }}{% endfor %}",
                "output": {"schema": {"summary": "string"}},
            }
            for name in ("one", "two")
        ],
        {
            "name": "collect",
            "type": "am_rows",
            "action": "concat",
            "schemas": [["summary"], ["summary"]],
            "params": {},
        },
    ]
    cfg["pipeline"]["steps"] = [
        {"name": "mapped", "input": "raw", "operations": ["extract"]},
        {"name": "first", "input": "mapped", "operations": ["one"]},
        {"name": "second", "input": "mapped", "operations": ["two"]},
        {
            "name": "last",
            "inputs": {"p0": "first", "p1": "second"},
            "operations": ["collect"],
        },
    ]
    cfg["pipeline"]["output"]["path"] = str(tmp_path / "baseline.json")
    scores = []

    def evaluate(path: str) -> dict[str, float]:
        actual = json.loads(Path(path).read_text())
        assert actual == [{"summary": "ok"}] * 2
        scores.append(actual)
        return {"exact": 1.0}

    with canned_model(map_answers={"category": "Acme", "summary": "ok"}) as endpoint:
        cfg.update(
            default_model="openai/canned-model", default_lm_api_base=endpoint.base_url
        )
        path = tmp_path / "plan.yaml"
        path.write_text(yaml.safe_dump(cfg))
        driver = AdaptedSearch(
            str(path),
            initialize_models=False,
            models=["openai/canned-model"],
            planning_model="offline-planner",
            sample={"raw": cfg["datasets"]["raw"]["path"]},
            evaluate=evaluate,
            metric="exact",
            strategies=["map_to_map_resolve_reduce"],
            output_dir=str(tmp_path / "search"),
            max_iterations=1,
        )
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply(
                    {
                        "directive": "map_to_map_resolve_reduce",
                        "operators": ["extract", "one"],
                    }
                ),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.map_to_map_resolve_reduce.completion",
                return_value=reply(
                    {
                        "resolve_name": "normalize",
                        "comparison_prompt": "Compare {{ input1.category }} and {{ input2.category }}",
                        "resolution_prompt": "Normalize {% for input in inputs %}{{ input.category }}{% endfor %}",
                        "blocking_conditions": [
                            "input1['category'] == input2['category']"
                        ],
                        "blocking_keys": ["category"],
                        "limit_comparisons": 100,
                    }
                ),
            ),
        ):
            driver.search()
        assert not driver.failures, driver.failures
        assert len(scores) == 2
        assert driver.root.cost == 0.5
        assert driver.root.children[0].cost == 0.625
        assert (
            len(endpoint.requests) == 9
        )  # Four baseline calls; five with normalization.
        steps = {
            s["name"]: s
            for s in driver.root.children[0].parsed_yaml["pipeline"]["steps"]
        }
        assert steps["second"]["input"] == "mapped"
        assert steps["first"]["operations"] == ["normalize", "one"]


@pytest.mark.parametrize("rows", [[], [{"name": "Acme", "id": 2**53 + 1}]])
def test_resolve_empty_and_singleton_need_no_model(rows: list[dict]) -> None:
    from agent_memory.adapters.docetl.strict_resolve import StrictResolve

    operation = object.__new__(StrictResolve)
    operation.config = {"name": "resolve", "output": {"schema": {"name": "string"}}}
    with patch("docetl.operations.resolve.ResolveOperation.execute") as native:
        assert operation.execute(rows) == (rows, 0.0)
    native.assert_not_called()


def test_resolve_keeps_members_and_original_values() -> None:
    from agent_memory.adapters.docetl.strict_resolve import StrictResolve
    from types import SimpleNamespace

    rows = [{"id": 2**53 + 1, "name": "Open AI"}, {"id": 2**53 + 2, "name": "OpenAI"}]
    operation = object.__new__(StrictResolve)
    operation.config = {"name": "resolve", "output": {"schema": {"name": "string"}}}
    operation.runner = SimpleNamespace()

    def resolved(self, records):
        return [{**r, "name": "OpenAI"} for r in reversed(records)], 0.25

    with patch("docetl.operations.resolve.ResolveOperation.execute", resolved):
        actual, cost = operation.execute(rows)
    assert actual == [{**r, "name": "OpenAI"} for r in rows]
    assert rows[0]["name"] == "Open AI"
    assert cost == 0.25


@pytest.mark.parametrize("failure", ["missing", "duplicate", "field", "type"])
def test_resolve_rejects_invalid_results(failure: str) -> None:
    from agent_memory.adapters.docetl.strict_resolve import StrictResolve

    operation = object.__new__(StrictResolve)
    operation.config = {"name": "resolve", "output": {"schema": {"name": "string"}}}

    def resolved(self, records):
        if failure == "missing":
            return [], 0.125
        if failure == "duplicate":
            return [records[0], records[0]], 0.125
        records[0].pop("name")
        if failure == "type":
            records[0]["name"] = False
        return records, 0.125

    with (
        patch("docetl.operations.resolve.ResolveOperation.execute", resolved),
        pytest.raises((ValueError, RuntimeError)),
    ):
        operation.execute([{"name": "A"}, {"name": "B"}])


@pytest.mark.parametrize("grouped", [False, True])
def test_native_resolve_strategies_execute_and_remain_rewritable(
    tmp_path: Path, grouped: bool
) -> None:
    from agent_memory.adapters.docetl.moar_graph import CandidateGraph

    rows = [
        {"g": g, "text": text, "id": 2**53 + i}
        for i, (g, text) in enumerate([("one", "A1"), ("one", "A2"), ("two", "A1")])
    ]
    with canned_model(map_answers={"detail": "Canonical", "summary": "ok"}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("grouped" if grouped else "reduce"),
            "reduce_chaining",
            rows,
            strategies=[
                "reduce_chaining",
                "map_to_map_resolve_reduce",
                "map_resolve_to_map_with_categories",
                "change_model_cost",
            ],
        )
        assert driver.simulate(driver.root)[0] >= 0, driver.failures
        target = next(
            n for n, op in driver.root.op_dict.items() if op["type"] == "reduce"
        )
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply(
                    {"directive": "reduce_chaining", "operators": [target]}
                ),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.reduce_chaining.completion",
                return_value=reply(
                    proposal("reduce_chaining", driver.root.op_dict[target])
                ),
            ),
        ):
            mapped = driver.expand(driver.root, "acc")[0]
        assert driver.simulate(mapped)[0] >= 0, driver.failures
        pair = driver._pairs(mapped, "map_to_map_resolve_reduce")[0]
        generated = {
            "resolve_name": "normalize",
            "comparison_prompt": "Compare {{ input1.detail }} with {{ input2.detail }}",
            "resolution_prompt": "Normalize {% for input in inputs %}{{ input.detail }}{% endfor %}",
            "blocking_conditions": ["input1['detail'][0] == input2['detail'][0]"],
            "blocking_keys": ["detail"],
            "limit_comparisons": 100,
        }
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply(
                    {"directive": "map_to_map_resolve_reduce", "operators": list(pair)}
                ),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.map_to_map_resolve_reduce.completion",
                return_value=reply(generated),
            ),
        ):
            resolved = driver.expand(mapped, "acc")[0]
        assert driver.simulate(resolved)[0] >= 0, driver.failures
        resolve = resolved.op_dict["normalize"]
        assert resolve["blocking_conditions"] == generated["blocking_conditions"]
        assert resolve["output"]["schema"] == {"detail": "string"}
        assert resolve["am_resolve_partitions"] == sorted(
            CandidateGraph(mapped.parsed_yaml).input_identities()[pair[0]]
        )
        pair2 = driver._pairs(resolved, "map_resolve_to_map_with_categories")[0]
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply(
                    {
                        "directive": "map_resolve_to_map_with_categories",
                        "operators": list(pair2),
                    }
                ),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.map_resolve_to_map_with_categories.completion",
                return_value=reply(
                    {
                        "categories": ["Canonical", "Other"],
                        "category_key": "detail",
                        "new_prompt": "Choose Canonical or Other for {{ input.text }}",
                        "include_none_of_above": False,
                    }
                ),
            ),
        ):
            classified = driver.expand(resolved, "cost")[0]
        assert driver.simulate(classified)[0] >= 0, driver.failures
        assert "normalize" not in classified.op_dict
        assert all(result == scored[0] for result in scored)
        assert any(
            d == "change model cost"
            for _, d in driver._build_action_options(classified, "cost")
        )


@pytest.mark.parametrize("verdict", [True, False, None])
@pytest.mark.parametrize("mode", ["tools", "structured_output"])
def test_native_resolve_blocking_and_boolean_answer(
    verdict: bool | None, mode: str
) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from moar_test_support import graph

    cfg = graph()
    cfg["datasets"]["raw"]["path"] = [
        {"name": "Acme", "id": 2**53 + 1},
        {"name": "ACME Inc", "id": 2**53 + 2},
        {"name": "Other", "id": 2**53 + 3},
    ]
    cfg["operations"] = [
        {
            "name": "resolve",
            "type": "am_resolve",
            "model": "openai/gpt-4.1-mini",
            "comparison_prompt": "Compare {{ input1.name }} and {{ input2.name }}",
            "resolution_prompt": "Normalize {% for input in inputs %}{{ input.name }}{% endfor %}",
            "blocking_keys": ["name"],
            "blocking_conditions": [
                "input1['name'][0].lower() == input2['name'][0].lower()"
            ],
            "output": {"schema": {"name": "string"}, "mode": mode},
        }
    ]
    cfg["pipeline"]["steps"] = [
        {"name": "last", "input": "raw", "operations": ["resolve"]}
    ]
    with canned_model(map_answers={"name": "Acme", "is_match": verdict}) as endpoint:
        cfg.update(default_lm_api_base=endpoint.base_url, bypass_cache=True)
        runner = AdaptedDSLRunner(cfg)
        if verdict is None:
            with pytest.raises((ValueError, RuntimeError)):
                runner.run()
        else:
            result, _ = runner.run()
            expected = deepcopy(cfg["datasets"]["raw"]["path"])
            if verdict:
                expected[1]["name"] = "Acme"
            assert result == expected
            assert len(endpoint.requests) == (2 if verdict else 1)
