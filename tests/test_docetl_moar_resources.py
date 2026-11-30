"""Resource choices constrain proposals, not the native optimization algorithm."""

from pathlib import Path
from types import SimpleNamespace
import json
from unittest.mock import patch

import httpx
import litellm
import pytest

pytest.importorskip("am_docetl_runner")

from agent_memory.adapters.docetl.moar_budget import RequestBudget
from moar_test_support import offline as offline


def test_embedding_budget_has_no_generation_output_bound() -> None:
    model = "text-embedding-3-small"
    endpoint = "https://api.openai.com/v1/embeddings"
    budget = RequestBudget(
        max_usd=1, max_requests=3, models=[model], partitions={"search": (1, 3)},
        embedding_endpoints={model: endpoint},
    )
    request = httpx.Request("POST", endpoint, json={"model": model, "input": ["one", "two"]})
    sent, name, body, reservation, bound = budget._request(request)
    assert sent is request
    assert body == {"model": model, "input": ["one", "two"]}
    assert reservation > 0
    record = {"model": name, "reservation_usd": reservation,
              "input_token_bound": bound, "started_at": "2026-11-26T00:00:00+00:00"}
    budget._settle(record, {"usage": {"prompt_tokens": 2, "total_tokens": 2}}, body)
    assert record["cost_usd"] == pytest.approx(2 * 0.02 / 1_000_000)


def test_chunk_resource_schema_is_instance_local() -> None:
    from agent_memory.adapters.docetl.moar_resources import chunk_schema

    proposal = {"chunk_size": 10, "split_key": "text", "reduce_prompt": "{% for input in inputs %}{{ input.text_chunk }}{% endfor %}",
                "topk_config": {"method": "embedding", "k": 1, "keys": ["text_chunk"],
                                "query": "test", "embedding_model": "openai/vector-a"}}
    enabled = chunk_schema("doc_chunking_topk", ("openai/vector-a",))
    disabled = chunk_schema("doc_chunking_topk", ())
    enabled.model_validate(proposal)
    with pytest.raises(ValueError, match="embedding"):
        disabled.model_validate(proposal)
    proposal["topk_config"]["embedding_model"] = "openai/vector-b"
    with pytest.raises(ValueError, match="embedding"):
        enabled.model_validate(proposal)


def vectors(**kwargs):
    """Deterministic vectors; alpha matches the query, beta does not."""
    response = litellm.EmbeddingResponse(
        model="text-embedding-3-small",
        data=[{"index": i, "object": "embedding", "embedding":
               [1.0, 0.0] if "alpha" in text else [0.0, 1.0]}
              for i, text in enumerate(kwargs["input"])],
        usage={"prompt_tokens": len(kwargs["input"]), "total_tokens": len(kwargs["input"])},
    )
    response._completion_cost = 0.01
    return response


@pytest.mark.parametrize("mode", ["unconfigured", "allowed_default", "no_embedding"])
def test_resolve_checks_actual_default_embedding_call(tmp_path: Path, mode: str) -> None:
    import yaml
    from agent_memory.adapters.docetl.moar_search import AdaptedSearch
    from moar_test_support import graph

    cfg = graph()
    rows = [{"text": "alpha"}, {"text": "beta"}]
    cfg["datasets"]["raw"]["path"] = rows
    cfg["operations"] = [{
        "name": "resolve", "type": "am_resolve", "blocking_keys": ["text"],
        "comparison_prompt": "Compare {{ input1.text }} and {{ input2.text }}",
        "resolution_prompt": "Normalize {% for input in inputs %}{{ input.text }}{% endfor %}",
        "output": {"schema": {"text": "string"}},
        **({"blocking_conditions": ["False"]} if mode == "no_embedding" else {"blocking_threshold": 0.9}),
    }]
    cfg["pipeline"]["steps"] = [{"name": "last", "input": "raw", "operations": ["resolve"]}]
    cfg["pipeline"]["output"]["path"] = str(tmp_path / "result.json")
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(cfg))
    driver = AdaptedSearch(
        str(plan), models=[cfg["default_model"]], planning_model="offline-planner",
        sample=rows, evaluate=lambda _: {"quality": 1.0}, metric="quality", output_dir=str(tmp_path),
        strategies=["arbitrary_rewrite"], initialize_models=False,
        embedding_models=["text-embedding-3-small"] if mode == "allowed_default" else [],
    )
    with patch("docetl.operations.utils.api.embedding", side_effect=vectors) as embedding:
        if mode == "unconfigured":
            with pytest.raises(ValueError, match="embedding model .* is not configured"):
                driver.root.execute_plan()
            embedding.assert_not_called()
        else:
            assert driver.root.execute_plan() >= 0
            assert driver.root.result_path is not None
            assert json.loads(Path(driver.root.result_path).read_text()) == rows
            assert embedding.call_count == (1 if mode == "allowed_default" else 0)


@pytest.mark.parametrize("method", ["topk_embedding", "top_embedding", "top_fts", "outliers"])
def test_native_resource_proposal_executes_complete_query(tmp_path: Path, method: str) -> None:
    from adapter_support import build_docetl_adapter, canned_model
    from moar_test_support import chunk_proposal, expand
    from moar_test_support import query, setup_search

    strategy = "doc_chunking_topk" if method == "topk_embedding" else "doc_chunking"
    model = "text-embedding-3-small"
    rows = [{"g": "G", "text": "alpha beta gamma delta", "id": 2**53 + i} for i in (1, 2)]
    rows.append({"g": "G", "text": "", "id": 2**53 + 3})
    with canned_model(map_answers={"summary": "ok"}) as endpoint, patch(
        "docetl.operations.utils.api.embedding", side_effect=vectors,
    ) as embedding:
        driver, _, scored = setup_search(tmp_path, build_docetl_adapter(endpoint.base_url),
                                         query("map"), strategy, rows, embedding_models=[model])
        assert driver.simulate(driver.root)[0] >= 0
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        payload = chunk_proposal(strategy)
        if method == "topk_embedding":
            payload["topk_config"].update(method="embedding", embedding_model=model)
        else:
            options = {"keys": ["text_chunk"], "query": "alpha", "embedding_model": model}
            if method == "outliers":
                options = {"embedding_keys": ["text_chunk"], "std": 100,
                           "keep": False, "embedding_model": model}
            payload["sampling_config"] = {"method": method, "samples": 1,
                                           "samples_per_group": True,
                                           "method_kwargs": json.dumps(options)}
        child = expand(driver, driver.root, strategy, [target], payload)
        assert driver.simulate(child)[0] >= 0, driver.failures
        assert scored[-1] == [{**r, "summary": "ok"} for r in rows]
        split = next(op for op in child.op_dict.values() if op["type"] == "split")
        reduce_name = next(n for n, op in child.op_dict.items() if op["type"] == "reduce")
        inputs = next(v for k, v in child.operation_inputs.items() if k.endswith("/" + reduce_name))
        assert {r[split["am_chunk_key"]] for r in inputs} == {0, 1, 2}
        if method in {"top_embedding", "topk_embedding"}:
            assert all("alpha" in r["text_chunk"] for r in inputs if r["text_chunk"])
        assert (embedding.call_count > 0) == (method != "top_fts")
        # Repeat a frozen candidate: no new proposal or upstream regeneration.
        before = embedding.call_count
        assert driver.simulate(child)[0] >= 0
        assert embedding.call_count - before == before


def test_selection_second_pass_cost_and_cache(tmp_path: Path) -> None:
    from docetl.runner import DSLRunner
    from agent_memory.adapters.docetl.chunks import ChunkSample
    from agent_memory.adapters.docetl.pricing import CostAudit
    from contextlib import nullcontext
    from unittest.mock import Mock

    runner = DSLRunner({"default_model": "openai/canned-model", "operations": [],
                        "datasets": {}, "pipeline": {"steps": [], "output": {
                            "type": "file", "path": str(tmp_path / "out.json")}}}, max_threads=1)
    audit = CostAudit(runner.api)
    op = ChunkSample(runner, {"name": "pick", "type": "sample", "method": "top_embedding",
                             "samples": 1, "stratify_key": ["doc"], "samples_per_group": False,
                             "method_kwargs": {"keys": ["text"], "query": "alpha",
                                               "embedding_model": "text-embedding-3-small"},
                             "am_chunk_order": ["doc", "pos"]}, "openai/canned-model", 1)
    rows = [{"doc": d, "pos": 0, "text": "alpha"} for d in (0, 1)]
    with patch("docetl.operations.utils.api.embedding", side_effect=vectors) as provider:
        selected, cost = op.execute(rows)
    assert len(selected) == 1  # Do not silently turn global sampling into per-group sampling.
    assert provider.call_count == 6
    assert cost == pytest.approx(0.06)
    audit.verify(cost)
    cache = {}
    with patch("docetl.operations.utils.api.cache", nullcontext(Mock(get=cache.get, set=lambda k, v: cache.__setitem__(k, v)))), patch(
        "docetl.operations.utils.api.embedding", side_effect=vectors,
    ) as provider:
        op.execute(rows)
        calls = provider.call_count
        _, cached_cost = op.execute(rows)
        assert provider.call_count == calls and cached_cost == 0


def test_embedding_budget_real_litellm_send(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "offline-key")
    endpoint = "https://api.openai.com/v1/embeddings"
    model = "text-embedding-3-small"
    b = RequestBudget(max_usd=1, max_requests=3, models=[model], partitions={"search": (1, 3)},
                      embedding_endpoints={model: endpoint})
    sent = []

    def respond(client, request, **kwargs):
        sent.append(json.loads(request.content))
        return httpx.Response(200, request=request, json={"object": "list", "model": model,
            "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2}})

    with patch.object(httpx.Client, "send", respond), b.install():
        response = litellm.embedding(model=model, input=["hello"], num_retries=0)
    assert b.snapshot()["requests"] == 1 and b.snapshot()["complete"]
    assert response._completion_cost == b.snapshot()["known_cost_usd"]
    assert "max_tokens" not in sent[0]


@pytest.mark.parametrize("failure", ["usage", "http", "budget"])
def test_embedding_budget_failures_stop_sends(failure: str) -> None:
    endpoint = "https://api.openai.com/v1/embeddings"
    model = "text-embedding-3-small"
    b = RequestBudget(max_usd=1e-12 if failure == "budget" else 1, max_requests=2,
                      models=[model], partitions={"search": (1, 2)}, embedding_endpoints={model: endpoint})
    sent = []

    def respond(client, request, **kwargs):
        sent.append(request)
        return httpx.Response(500 if failure == "http" else 200, request=request, json={})

    with patch.object(httpx.Client, "send", respond), b.install():
        for _ in range(2):
            try:
                httpx.post(endpoint, json={"model": model, "input": "hi"})
            except (ValueError, RuntimeError):
                pass
    assert len(sent) == (0 if failure == "budget" else 1)
    assert b.stopped
    if failure != "budget":
        assert not b.snapshot()["complete"] and b.snapshot()["reserved_or_spent_usd"] > 0


def test_fusion_does_not_require_sample_records(tmp_path: Path) -> None:
    from agent_memory.adapters.docetl.moar_directives import ACTIVE_EXPANSION, Expansion, adapted_directive
    from docetl.reasoning_optimizer.directives.operator_fusion import OperatorFusionDirective
    from moar_test_support import reply

    ops = [{"name": name, "type": "map", "prompt": "Read {{ input.text }}",
            "output": {"schema": {field: "string"}}} for name, field in (("a", "x"), ("b", "y"))]
    node = SimpleNamespace(parsed_yaml={"operations": ops, "default_model": "openai/canned-model"})
    token = ACTIVE_EXPANSION.set(Expansion(node, tmp_path, None, lambda *args: None))
    try:
        with patch("docetl.reasoning_optimizer.directives.operator_fusion.completion",
                   return_value=reply({"fused_prompt": "Read {{ input.text }}"})):
            result, _, _ = adapted_directive(OperatorFusionDirective).instantiate(
                operators=ops, target_ops=["a", "b"], agent_llm="offline-planner",
                global_default_model="openai/canned-model", message_history=[])
        assert len(result) == 1
        assert not list(tmp_path.glob("*.inputs.json"))
    finally:
        ACTIVE_EXPANSION.reset(token)
