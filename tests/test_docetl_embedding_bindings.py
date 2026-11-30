"""Runtime deployment bindings use one route and price from proposal to billing."""

from copy import deepcopy
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import pytest

from moar_test_support import deployment


@pytest.fixture(autouse=True)
def offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    cache = {}
    monkeypatch.setattr(
        "docetl.operations.utils.api.cache",
        nullcontext(Mock(get=cache.get, set=lambda k, v: cache.__setitem__(k, v))),
    )


@pytest.mark.parametrize("price", [0.0, 0.000001])
def test_planning_deployment_and_budget_share_request(monkeypatch: pytest.MonkeyPatch, price: float) -> None:
    from am_docetl_runner.completions import CompletionResources
    from agent_memory.adapters.docetl.moar_budget import RequestBudget
    from agent_memory.adapters.docetl.moar_calls import planning_calls
    from docetl.reasoning_optimizer.directives.change_model_cost import ChangeModelCostDirective

    bindings = deployment(price=price)
    bindings[0]["model_name"] = "planner"
    bindings[0]["litellm_params"]["model"] = "openai/gpt-4o-mini"
    bindings[0]["model_info"]["output_cost_per_token"] = 2 * price
    original = deepcopy(bindings)
    monkeypatch.setenv("AM_TEST_VECTOR_KEY", "planner-only-fake-key")
    sent = []
    def send(client: httpx.Client, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        sent.append(request)
        assert str(request.url) == "http://127.0.0.1:9123/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer planner-only-fake-key"
        assert client.follow_redirects is False
        body = json.loads(request.content)
        assert body["model"] == "gpt-4o-mini"
        assert body["max_tokens"] == 20
        return httpx.Response(200, request=request, json={
            "id": "offline", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"model":"chosen"}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        })
    monkeypatch.setattr(httpx.Client, "send", send)
    resources = CompletionResources(bindings)
    budget = RequestBudget(max_usd=1, max_requests=1, models=["planner"],
                           partitions={"search": (1, 1)}, model_deployments=bindings)
    directive = ChangeModelCostDirective(allowed_model_list=["chosen"])
    with budget.install(), planning_calls({"max_tokens": 20}, resources):
        ops, _, cost = directive.instantiate(
            operators=[{"name": "task", "type": "map", "model": "old", "prompt": "Read {{ input.x }}", "output": {"schema": {"x": "string"}}}],
            target_ops=["task"], agent_llm="planner", global_default_model="old", message_history=[],
        )
    assert ops[0]["model"] == "chosen"
    assert len(sent) == 1
    assert cost == pytest.approx(11 * price)
    assert budget.snapshot()["known_cost_usd"] == pytest.approx(cost)
    assert bindings == original


@pytest.mark.parametrize("price", [0.0, 0.000001])
@pytest.mark.parametrize("usage", [None, {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
                                   {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}])
def test_planning_usage_is_checked_before_normalization(monkeypatch: pytest.MonkeyPatch, price: float, usage: dict | None) -> None:
    from am_docetl_runner.completions import CompletionResources

    bindings = deployment(price=price)
    bindings[0]["model_name"] = "planner"
    bindings[0]["litellm_params"]["model"] = "openai/gpt-4o-mini"
    bindings[0]["model_info"]["output_cost_per_token"] = 2 * price
    monkeypatch.setenv("AM_TEST_VECTOR_KEY", "offline")
    sent = []

    def send(client: httpx.Client, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        sent.append(request)
        payload = {
            "id": "offline", "object": "chat.completion", "created": 1, "model": "gpt-4o-mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        }
        if usage is not None:
            payload["usage"] = usage
        return httpx.Response(200, request=request, json=payload)

    monkeypatch.setattr(httpx.Client, "send", send)
    resources = CompletionResources(bindings)
    if price and usage is None:
        with pytest.raises(ValueError, match="usage unavailable"):
            resources.completion(model="planner", messages=[{"role": "user", "content": "hello"}])
    else:
        response = resources.completion(model="planner", messages=[{"role": "user", "content": "hello"}])
        expected = (usage["prompt_tokens"] + 2 * usage["completion_tokens"]) * price if usage else 0
        assert response._completion_cost == pytest.approx(expected)
    assert len(sent) == 1


@pytest.mark.parametrize("automatic", [False, True])
def test_native_resolve_uses_bound_embedding(monkeypatch: pytest.MonkeyPatch, automatic: bool) -> None:
    from am_docetl_runner import AdaptedDSLRunner
    from adapter_support import canned_model
    from agent_memory.adapters.docetl.pricing import CostAudit
    from agent_memory.adapters.docetl.moar_resources import check_selection
    from moar_test_support import graph

    monkeypatch.setenv("AM_TEST_VECTOR_KEY", "resolve-fake-key")
    original_send = httpx.Client.send
    vector_requests = []
    def send(client: httpx.Client, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        if request.url.port != 9123:
            return original_send(client, request, **kwargs)
        vector_requests.append(request)
        body = json.loads(request.content)
        assert body["model"] == "team/encoder"
        assert request.headers["authorization"] == "Bearer resolve-fake-key"
        size = len(body["input"])
        return httpx.Response(200, request=request, json={
            "object": "list", "model": body["model"],
            "data": [{"object": "embedding", "index": i, "embedding": [float(i == j) for j in range(size)]} for i in range(size)],
            "usage": {"prompt_tokens": size, "total_tokens": size},
        })
    monkeypatch.setattr(httpx.Client, "send", send)
    cfg = graph()
    rows = [{"name": f"E{i}", "id": 2**53 + i} for i in range(11)]
    cfg["datasets"]["raw"]["path"] = rows
    op = {"name": "resolve", "type": "am_resolve", "model": "openai/gpt-4o-mini",
          "comparison_prompt": "Compare {{ input1.name }} and {{ input2.name }}",
          "resolution_prompt": "Normalize {% for input in inputs %}{{ input.name }}{% endfor %}",
          "blocking_keys": ["name"], "embedding_model": "vectors", "output": {"schema": {"name": "string"}}}
    if not automatic:
        op["blocking_threshold"] = 0.9
    check_selection({**op, "type": "resolve"}, ["vectors"])
    cfg["operations"] = [op]
    cfg["pipeline"]["steps"] = [{"name": "last", "input": "raw", "operations": ["resolve"]}]
    cfg["embedding_model_list"] = deployment(price=0.000001)
    with canned_model(map_answers={"is_match": False}) as endpoint:
        cfg["default_lm_api_base"] = endpoint.base_url
        audit = CostAudit()
        runner = AdaptedDSLRunner(cfg, on_api=audit.attach)
        result, _ = runner.run()
        assert result == rows
        assert len(vector_requests) == 1
        audit.verify(runner.total_cost)
        assert len(endpoint.requests) > 0 if automatic else len(endpoint.requests) == 0


@pytest.mark.parametrize(
    "base",
    [
        "http://127.0.0.1:9123/v1",
        "https://vectors.example.test/v1",
        "https://api.openai.com/v1",
    ],
)
@pytest.mark.parametrize("price", [0.0, 0.000001])
def test_native_router_uses_binding_and_budget(
    monkeypatch: pytest.MonkeyPatch, base: str, price: float
) -> None:
    from docetl.runner import DSLRunner
    from am_docetl_runner.embeddings import configure_embeddings
    from agent_memory.adapters.docetl.moar_budget import RequestBudget
    from agent_memory.adapters.docetl.pricing import CostAudit

    bindings = deployment(base, price)
    original = deepcopy(bindings)
    monkeypatch.setenv("AM_TEST_VECTOR_KEY", "resource-only-fake-key")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-used")
    sent = []

    def send(
        client: httpx.Client, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        sent.append(request)
        body = json.loads(request.content)
        assert str(request.url) == base + "/embeddings"
        assert request.headers["authorization"] == "Bearer resource-only-fake-key"
        assert client.follow_redirects is False
        assert body["model"] == "team/encoder"
        assert body["input"] == ["business text"]
        assert "max_tokens" not in body
        return httpx.Response(
            200,
            request=request,
            json={
                "object": "list",
                "model": body["model"],
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}],
                "usage": {"prompt_tokens": 3, "total_tokens": 3},
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    native = DSLRunner(
        {
            "default_model": "gpt-4o-mini",
            "operations": [],
            "datasets": {},
            "pipeline": {"steps": []},
            "embedding_model_list": bindings,
        }
    )
    configure_embeddings(native.api)
    audit = CostAudit(native.api)
    budget = RequestBudget(
        max_usd=1,
        max_requests=2,
        models=["vectors"],
        partitions={"search": (1, 2)},
        embedding_deployments=bindings,
    )
    with budget.install():
        response = native.api.gen_embedding("vectors", ["business text"])
        assert response.data[0]["embedding"] == [1.0, 0.0]
        native.api.gen_embedding("vectors", ["business text"])
    assert len(sent) == 1
    assert audit.known_cost == pytest.approx(3 * price)
    assert budget.snapshot()["known_cost_usd"] == pytest.approx(audit.known_cost)
    assert budget.snapshot()["complete"]
    assert bindings == original
    assert "resource-only-fake-key" not in json.dumps(bindings)


def test_binding_requires_explicit_credentials_and_price() -> None:
    from am_docetl_runner.embeddings import EmbeddingResources

    config = deployment()
    config[0]["litellm_params"]["api_key"] = "secret-value"
    with pytest.raises(ValueError, match="environment") as error:
        EmbeddingResources(config)
    assert "secret-value" not in str(error.value)
    config = deployment()
    config[0]["model_info"] = {}
    with pytest.raises(ValueError, match="price"):
        EmbeddingResources(config)


def test_cache_is_scoped_to_deployment_and_copied_api_is_audited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from docetl.runner import DSLRunner
    from am_docetl_runner.embeddings import configure_embeddings
    from agent_memory.adapters.docetl.chunks import ChunkSample
    from agent_memory.adapters.docetl.pricing import CostAudit

    monkeypatch.setenv("AM_TEST_VECTOR_KEY", "offline-vector")
    sent = []

    def send(
        client: httpx.Client, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        sent.append(str(request.url))
        body = json.loads(request.content)
        return httpx.Response(
            200,
            request=request,
            json={
                "object": "list",
                "model": body["model"],
                "data": [
                    {"object": "embedding", "index": i, "embedding": [1.0, 0.0]}
                    for i, _ in enumerate(body["input"])
                ],
                "usage": {
                    "prompt_tokens": len(body["input"]),
                    "total_tokens": len(body["input"]),
                },
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    for base in ("http://127.0.0.1:9123/v1", "https://other.example.test/api"):
        runner = DSLRunner(
            {
                "default_model": "gpt-4o-mini",
                "operations": [],
                "datasets": {},
                "pipeline": {"steps": []},
                "embedding_model_list": deployment(base, 0.001),
            }
        )
        configure_embeddings(runner.api)
        audit = CostAudit(runner.api)
        op = ChunkSample(
            runner,
            {
                "name": "pick",
                "type": "sample",
                "method": "top_embedding",
                "samples": 1,
                "stratify_key": ["doc"],
                "samples_per_group": False,
                "method_kwargs": {
                    "keys": ["text"],
                    "query": "alpha",
                    "embedding_model": "vectors",
                },
                "am_chunk_order": ["doc", "pos"],
            },
            "gpt-4o-mini",
            1,
        )
        before = len(sent)
        rows = [{"doc": d, "pos": 0, "text": "alpha"} for d in (0, 1)]
        selected, cost = op.execute(rows)
        assert len(selected) == 1
        assert len(sent) > before
        assert cost > 0
        audit.verify(cost)
        assert all(r["resource"] == "vectors" for r in audit.records)
        calls = len(sent)
        assert op.execute(rows)[1] == 0
        assert len(sent) == calls
        with pytest.raises(ValueError, match="no runtime binding"):
            runner.api.gen_embedding("unconfigured", ["alpha"])


@pytest.mark.parametrize("failure", ["usage", "http", "budget", "route", "model"])
def test_budget_rejects_invalid_embedding_requests_and_halts_after_unknown_cost(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from agent_memory.adapters.docetl.moar_budget import RequestBudget

    bindings = deployment(price=0.001)
    budget = RequestBudget(
        max_usd=1e-9 if failure == "budget" else 100,
        max_requests=2,
        models=["vectors"],
        partitions={"search": (100, 2)},
        embedding_deployments=bindings,
    )
    sent = []

    def send(
        client: httpx.Client, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            500 if failure == "http" else 200, request=request, json={}
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    url = (
        "http://127.0.0.1:9123/v1/embeddings"
        if failure != "route"
        else "http://127.0.0.1:9124/v1/embeddings"
    )
    model = "team/encoder" if failure != "model" else "another-model"
    with budget.install():
        for _ in range(2):
            try:
                httpx.post(url, json={"model": model, "input": ["text"]})
            except (RuntimeError, ValueError):
                pass
    assert len(sent) == (1 if failure in {"usage", "http"} else 0)
    if sent:
        assert not budget.snapshot()["complete"]
        assert budget.snapshot()["reserved_or_spent_usd"] > 0


def test_configured_embedding_failure_propagates_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from docetl.runner import DSLRunner
    from am_docetl_runner.embeddings import configure_embeddings

    monkeypatch.setenv("AM_TEST_VECTOR_KEY", "offline-vector-key")
    sent: list[httpx.Request] = []

    def fail(client: httpx.Client, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        sent.append(request)
        return httpx.Response(503, request=request, json={
            "error": {"message": "offline service unavailable", "type": "server_error"},
        })

    monkeypatch.setattr(httpx.Client, "send", fail)
    native = DSLRunner({
        "default_model": "gpt-4o-mini", "operations": [], "datasets": {},
        "pipeline": {"steps": []}, "embedding_model_list": deployment(),
    })
    configure_embeddings(native.api)
    with pytest.raises(litellm.ServiceUnavailableError, match="offline service unavailable"):
        native.api.gen_embedding("vectors", ["business text"])
    # SDK retries are not a fallback. Every actual attempt must retain the
    # configured destination, credential, model and input. The zero-retry
    # contract is checked independently against native LiteLLM.
    assert sent
    for request in sent:
        assert str(request.url) == "http://127.0.0.1:9123/v1/embeddings"
        assert request.headers["authorization"] == "Bearer offline-vector-key"
        body = json.loads(request.content)
        assert body["model"] == "team/encoder"
        assert body["input"] == ["business text"]


def test_native_proposal_inherits_deployments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml
    from unittest.mock import patch
    from adapter_support import build_docetl_adapter, canned_model
    from agent_memory.adapters.docetl.moar_search import AdaptedSearch
    from moar_test_support import query
    from moar_test_support import chunk_proposal, expand

    monkeypatch.setenv("AM_TEST_VECTOR_KEY", "offline-vector")
    # Keep business model calls on the existing canned service; intercept only
    # the explicitly configured embedding route before any transport is opened.
    original_send = httpx.Client.send
    sent = []

    def send(
        client: httpx.Client, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        if str(request.url) != "https://vectors.example.test/v1/embeddings":
            return original_send(client, request, **kwargs)
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer offline-vector"
        sent.append(body)
        return httpx.Response(
            200,
            request=request,
            json={
                "object": "list",
                "model": body["model"],
                "data": [
                    {
                        "object": "embedding",
                        "index": i,
                        "embedding": [1.0, 0.0] if "alpha" in text else [0.0, 1.0],
                    }
                    for i, text in enumerate(body["input"])
                ],
                "usage": {
                    "prompt_tokens": len(body["input"]),
                    "total_tokens": len(body["input"]),
                },
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)

    def priced(response: Any) -> float:
        response._completion_cost = 0.125
        return response._completion_cost

    with (
        canned_model(map_answers={"summary": "ok"}) as endpoint,
        patch(
            "docetl.operations.utils.api.completion_cost",
            side_effect=priced,
        ),
    ):
        cfg = build_docetl_adapter(endpoint.base_url).export_pipeline(query("map"))
        rows = [
            {"g": "G", "text": "alpha beta gamma delta", "id": 2**53 + i}
            for i in (1, 2)
        ]
        for spec in cfg["datasets"].values():
            spec["path"] = rows
        cfg["embedding_model_list"] = deployment(
            "https://vectors.example.test/v1", 0.001
        )
        cfg["pipeline"]["output"]["path"] = str(tmp_path / "out.json")
        path = tmp_path / "pipeline.yaml"
        path.write_text(yaml.safe_dump(cfg))
        scored = []

        def score(path: str) -> dict[str, float]:
            result = json.loads(Path(path).read_text())
            assert result == [{**r, "summary": "ok"} for r in rows]
            scored.append(result)
            return {"exact": 1.0}

        driver = AdaptedSearch(
            str(path),
            models=["openai/canned-model"],
            planning_model="offline-planner",
            sample=rows,
            evaluate=score,
            metric="exact",
            output_dir=str(tmp_path / "search"),
            strategies=["doc_chunking_topk"],
            max_iterations=1,
        )
        assert driver.embedding_models == ("vectors",)
        assert driver.simulate(driver.root)[0] >= 0, driver.failures
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        payload = chunk_proposal("doc_chunking_topk")
        payload["topk_config"].update(method="embedding", embedding_model="vectors")
        child = expand(driver, driver.root, "doc_chunking_topk", [target], payload)
        assert child.parsed_yaml["embedding_model_list"] == cfg["embedding_model_list"]
        assert driver.simulate(child)[0] >= 0, driver.failures
        assert sent and len(scored) == 2


def test_zero_api_charge_does_not_invent_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_memory.adapters.docetl.moar_budget import RequestBudget

    budget = RequestBudget(
        max_usd=1,
        max_requests=1,
        models=["vectors"],
        partitions={"search": (1, 1)},
        embedding_deployments=deployment(),
    )
    monkeypatch.setattr(
        httpx.Client,
        "send",
        lambda client, request, **kwargs: httpx.Response(
            200, request=request, json={"data": []}
        ),
    )
    with budget.install():
        httpx.post(
            "http://127.0.0.1:9123/v1/embeddings",
            json={"model": "team/encoder", "input": ["text"]},
        )
    record = budget.snapshot()["records"][0]
    assert record["cost_usd"] == 0 and record["usage"] is None
    assert record["cost_basis"] == "configured_api_price"


def test_missing_resource_key_does_not_use_official_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from am_docetl_runner.embeddings import EmbeddingResources

    monkeypatch.delenv("AM_TEST_VECTOR_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-used")
    with pytest.raises(ValueError, match="AM_TEST_VECTOR_KEY"):
        EmbeddingResources(deployment()).bind(object())


@pytest.mark.parametrize("suffix", ["", "/"])
def test_official_deployment_uses_catalog_price(suffix: str) -> None:
    from am_docetl_runner.embeddings import EmbeddingResources
    import litellm

    config = deployment("https://api.openai.com/v1" + suffix)
    config[0]["litellm_params"]["model"] = "openai/text-embedding-3-small"
    config[0]["model_info"] = {}
    resources = EmbeddingResources(config)
    assert (
        resources.price("vectors")["input_cost_per_token"]
        == litellm.model_cost["text-embedding-3-small"]["input_cost_per_token"]
    )


def test_paid_response_without_usage_fails_without_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from am_docetl_runner.embeddings import configure_embeddings
    from docetl.runner import DSLRunner
    import litellm

    monkeypatch.setenv("AM_TEST_VECTOR_KEY", "offline-vector")
    sent = []

    def send(
        client: httpx.Client, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            request=request,
            json={
                "object": "list",
                "model": "team/encoder",
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}],
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    native = DSLRunner(
        {
            "default_model": "gpt-4o-mini",
            "operations": [],
            "datasets": {},
            "pipeline": {"steps": []},
            "embedding_model_list": deployment(price=0.001),
        }
    )
    configure_embeddings(native.api)
    with pytest.raises(litellm.APIError):
        native.api.gen_embedding("vectors", ["text"])
    assert len(sent) == 1
