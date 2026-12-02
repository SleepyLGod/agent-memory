"""No-network verification of actual-send budgets and all native call entrances."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import json
from contextlib import nullcontext
from pathlib import Path
from threading import Event, Thread, Timer
from unittest.mock import patch

import httpx
import litellm
import pytest

from agent_memory.adapters.docetl.moar_budget import BudgetStopped, RequestBudget


MODEL = "openai/responses/gpt-6.1-terra"


def test_planning_options_do_not_restart_nested_provider_retries(monkeypatch) -> None:
    from am_docetl_runner.providers import planning_route
    from agent_memory.adapters.docetl.moar_calls import planning_calls

    route = planning_route("deepseek/deepseek-flash")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-key")
    monkeypatch.setattr("time.sleep", lambda _: None)
    options = {"num_retries": 2, "max_retries": 0, "caching": False}
    counts = []
    for configured in (False, True):
        requests = []

        def fail(client, request, **kwargs):
            requests.append(request)
            return httpx.Response(500, request=request, json={"error": {
                "message": "offline failure", "type": "server_error", "code": "server_error",
            }})

        with patch.object(httpx.Client, "send", fail):
            with planning_calls(options) if configured else nullcontext():
                with pytest.raises(litellm.InternalServerError):
                    litellm.completion(model=route, messages=[{"role": "user", "content": "test"}],
                                       **options)
        counts.append(len(requests))
    assert counts == [3, 3]


def test_planning_options_apply_once_and_reset_after_failure() -> None:
    from agent_memory.adapters.docetl.moar_calls import planning_calls

    seen = []

    def provider(**kwargs):
        seen.append(kwargs)
        if kwargs["model"] == "outer":
            return litellm.completion(model="inner", num_retries=0, caching=False)
        raise RuntimeError("offline")

    with patch.object(litellm, "completion", provider):
        with planning_calls({"num_retries": 2, "caching": True}):
            for _ in range(2):
                with pytest.raises(RuntimeError, match="offline"):
                    litellm.completion(model="outer")
        assert litellm.completion is provider
    assert seen == [
        {"model": "outer", "num_retries": 2, "caching": True},
        {"model": "inner", "num_retries": 0, "caching": False},
    ] * 2


def test_planning_cache_accounting_with_isolated_dependency_hook(monkeypatch) -> None:
    from litellm.caching.caching import Cache
    from am_docetl_runner.providers import planning_route
    from agent_memory.adapters.docetl.moar_calls import planning_calls

    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-key")
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    # Only verify AM's outer-call ownership/accounting here. The unmodified
    # dependency path is recorded separately in the archived LiteLLM diagnostics.
    monkeypatch.setattr(
        "litellm.caching.caching_handler._should_defer_streaming_cache_hit_callbacks",
        lambda **_: False,
    )
    requests = []

    def respond(client, request, **kwargs):
        requests.append(request)
        return httpx.Response(200, request=request, json={
            "id": "resp_cache_test", "object": "response", "created_at": 1,
            "status": "completed", "model": "deepseek-flash",
            "output": [{"id": "msg_cache_test", "type": "message", "role": "assistant",
                        "status": "completed", "content": [{"type": "output_text",
                        "text": '{"ok":true}', "annotations": []}]}],
            "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        })

    route = planning_route("deepseek/deepseek-flash")
    b = budget()
    with patch.object(httpx.Client, "send", respond), b.install():
        with planning_calls({"caching": True, "num_retries": 0, "max_tokens": 64}):
            first = litellm.completion(model=route, messages=[{"role": "user", "content": "cache test"}])
            second = litellm.completion(model=route, messages=[{"role": "user", "content": "cache test"}])
    assert len(requests) == b.snapshot()["requests"] == 1
    assert second.choices[0].message.content == first.choices[0].message.content
    assert second._hidden_params.get("cache_hit") is True
    assert getattr(second, "_completion_cost") == 0
    assert b.snapshot()["complete"]


def test_budget_preserves_request_bytes_and_extensions() -> None:
    request = httpx.Request(
        "POST", "https://api.openai.com/v1/chat/completions",
        json={"model": "gpt-6.1-terra", "messages": [],
              "max_completion_tokens": 12000, "store": True,
              "prompt_cache_retention": "24h", "service_tier": "priority"},
        extensions={"timeout": {"read": 180}},
    )
    original = request.content
    sent, _, body, reservation, bound = budget()._request(request)
    assert sent is request and sent.content == original
    assert sent.extensions == {"timeout": {"read": 180}}
    assert body["max_completion_tokens"] == 12000
    assert reservation == pytest.approx(bound * 2.5e-6 + 12000 * 10e-6)


def test_missing_output_bound_uses_metadata_without_editing_request(monkeypatch) -> None:
    b = budget()
    info = dict(litellm.model_cost["gpt-6.1-terra"], max_output_tokens=16000)
    monkeypatch.setitem(litellm.model_cost, "gpt-6.1-terra", info)
    request = httpx.Request("POST", "https://api.openai.com/v1/responses",
                            json={"model": "gpt-6.1-terra", "input": "hello"})
    sent, _, body, reservation, bound = b._request(request)
    assert sent is request and "max_output_tokens" not in body
    assert reservation == pytest.approx(bound * 1.25e-6 + 16000 * 5e-6)
    monkeypatch.setitem(litellm.model_cost, "gpt-6.1-terra",
                        {k: v for k, v in info.items() if k != "max_output_tokens"})
    with pytest.raises(BudgetStopped, match="output bound"):
        b._request(request)


def test_completion_options_are_not_budget_defaults() -> None:
    seen = []

    def configured(**kwargs):
        seen.append(dict(kwargs))
        return fake_completion(**kwargs)

    options = dict(model=MODEL, timeout=180, num_retries=2, max_retries=2, caching=True)
    with patch.object(litellm, "completion", configured), patch.object(
        httpx.Client, "send", successful_send,
    ), budget().install():
        litellm.completion(**options)
    assert seen == [options]


def test_verified_local_cache_hit_has_no_provider_charge() -> None:
    result = litellm.ModelResponse(choices=[{"message": {"content": "cached"}}])
    result._hidden_params["cache_hit"] = True
    b = budget()
    with patch.object(litellm, "completion", return_value=result), patch.object(
        httpx.Client, "send", side_effect=AssertionError("cache must not send"),
    ), b.install():
        assert litellm.completion(model=MODEL, caching=True)._completion_cost == 0
    assert b.snapshot()["complete"] and b.snapshot()["requests"] == 0


def test_multiple_sends_in_one_completion_are_all_counted() -> None:
    def retry(**kwargs):
        fake_completion(**kwargs)
        return fake_completion(**kwargs)

    b = budget()
    with patch.object(litellm, "completion", retry), patch.object(
        httpx.Client, "send", successful_send,
    ), b.install():
        assert litellm.completion(model=MODEL)._completion_cost == pytest.approx(0.0004)
    assert b.snapshot()["requests"] == 2
    assert b.snapshot()["known_cost_usd"] == pytest.approx(0.0004)


def test_unpriced_service_tier_is_rejected_not_rewritten() -> None:
    request = httpx.Request("POST", "https://api.openai.com/v1/responses", json={
        "model": "gpt-6.1-terra", "max_output_tokens": 1000, "service_tier": "unknown",
    })
    original = request.content
    with pytest.raises(BudgetStopped, match="service tier price"):
        budget()._request(request)
    assert request.content == original


def test_requested_tier_and_multiple_completions_are_priced() -> None:
    b = budget()
    body = {"model": "gpt-6.1-terra", "max_completion_tokens": 1000, "n": 2,
            "service_tier": "priority"}
    _, _, _, reservation, bound = b._request(httpx.Request(
        "POST", "https://api.openai.com/v1/chat/completions", json=body,
    ))
    assert reservation == pytest.approx(bound * 2.5e-6 + 2000 * 10e-6)
    record = {"model": body["model"], "started_at": datetime.now(UTC).isoformat(),
              "reservation_usd": reservation, "input_token_bound": bound}
    b._settle(record, {"usage": {"prompt_tokens": 100, "completion_tokens": 20},
                       "service_tier": "priority"}, body)
    assert record["cost_usd"] == pytest.approx(0.0004)


def test_timeout_worker_is_drained_before_restoring_provider_hooks() -> None:
    from docetl.operations.utils import api as docetl_api

    b = budget()
    resume, finished, first_done = Event(), Event(), Event()
    errors = []

    def timeout_after_first_call(seconds):
        def decorate(func):
            def invoke(*args, **kwargs):
                Thread(target=func, args=args, kwargs=kwargs).start()
                assert first_done.wait(10)
                raise TimeoutError("Function call timed out")

            return invoke

        return decorate

    def work():
        litellm.completion(model=MODEL)
        first_done.set()
        resume.wait()
        try:
            litellm.completion(model=MODEL)
        except BudgetStopped as exc:
            errors.append(str(exc))
        finally:
            finished.set()

    with (
        patch.object(litellm, "completion", fake_completion),
        patch.object(docetl_api, "timeout", timeout_after_first_call),
        patch.object(
            httpx.Client, "send", autospec=True, side_effect=successful_send
        ) as send,
    ):
        release = Timer(0.25, resume.set)
        with b.install():
            with pytest.raises(TimeoutError):
                docetl_api.timeout(0.1)(work)()
            release.start()
        release.join()
        assert finished.is_set()
        assert errors == ["request scope is closing"]
        assert send.call_count == 1
        assert litellm.completion is fake_completion
    assert b.snapshot()["requests"] == 1


def budget(**kwargs) -> RequestBudget:
    return RequestBudget(
        max_usd=10,
        max_requests=200,
        models=[MODEL, "deepseek/deepseek-flash"],
        partitions={"search": (7, 140), "validation": (3, 60)},
        **kwargs,
    )


def fake_completion(*args, **kwargs):
    model = kwargs["model"].rsplit("/", 1)[-1]
    host = "api.deepseek.com" if model == "deepseek-flash" else "api.openai.com"
    with httpx.Client() as client:
        response = client.post(
            f"https://{host}/v1/responses",
            json={
                "model": model,
                "input": kwargs.get("input", "test"),
                "max_output_tokens": 100000,
            },
        )
        response.raise_for_status()
        raw = response.json()
    return litellm.ModelResponse(
        model=model,
        usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        choices=[{"message": {"role": "assistant", "content": json.dumps(raw)}}],
    )


def successful_send(client, request, **kwargs):
    body = json.loads(request.read())
    assert body["max_output_tokens"] == 100000
    assert kwargs["follow_redirects"] is False
    return httpx.Response(
        200,
        request=request,
        json={
            "usage": {
                "input_tokens": 100,
                "output_tokens": 20,
                "input_tokens_details": {"cached_tokens": 0},
            },
            "output": [],
        },
    )


def test_call_aliases_stage_and_cost(tmp_path: Path) -> None:
    import docetl.reasoning_optimizer.directives.base as base

    b = budget(ledger_path=tmp_path / "ledger.jsonl")
    with (
        patch.object(litellm, "completion", fake_completion),
        patch.object(base, "completion", fake_completion),
        patch.object(httpx.Client, "send", successful_send),
    ):
        with b.install():
            with b.stage("proposal"):
                first = base.completion(model=MODEL)
            with b.stage("judge"):
                second = litellm.completion(model=MODEL)
        assert base.completion is fake_completion
    assert (
        getattr(first, "_completion_cost")
        == getattr(second, "_completion_cost")
        == pytest.approx(0.0002)
    )
    snap = b.snapshot()
    assert snap["requests"] == 2 and snap["complete"]
    assert [r["stage"] for r in snap["records"]] == ["proposal", "judge"]
    assert snap["known_cost_usd"] == pytest.approx(0.0004)
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 4


def test_parallel_requests_keep_candidate_stage_and_partition() -> None:
    from threading import Barrier

    b = budget()
    barrier = Barrier(2)

    def evaluate(name: str, partition: str, stage: str) -> None:
        with b.candidate(name), b.partition(partition), b.stage(stage):
            barrier.wait(timeout=10)
            # Native operations may create another pool inside an agent.
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(litellm.completion, model=MODEL).result()

    with patch.object(litellm, "completion", fake_completion), patch.object(
        httpx.Client, "send", successful_send,
    ), b.install(), ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(evaluate, "a", "search", "proposal")
        second = pool.submit(evaluate, "b", "validation", "judge")
        first.result()
        second.result()
    snap = b.snapshot()
    assert {(r["candidate"], r["partition"], r["stage"]) for r in snap["records"]} == {
        ("a", "search", "proposal"), ("b", "validation", "judge"),
    }
    assert snap["requests"] == 2 and snap["complete"]
    assert snap["known_cost_usd"] == pytest.approx(0.0004)


@pytest.mark.parametrize("strategy", ["gleaning", "reduce_gleaning"])
def test_self_check_generation_retries_are_budgeted(strategy: str) -> None:
    from importlib import import_module
    from agent_memory.adapters.docetl.moar_directives import adapted_gleaning
    from agent_memory.adapters.docetl.moar_search import P1_STRATEGIES

    action = adapted_gleaning(P1_STRATEGIES[strategy][0], [MODEL])
    b = budget()
    calls = []

    def generate(*args, **kwargs):
        response = fake_completion(*args, **kwargs)
        payload = {"validation_prompt": "Check factual accuracy.", "num_rounds": 1}
        if calls:
            payload["model"] = MODEL
        calls.append(payload)
        response.choices[0].message.content = json.dumps(payload)
        return response

    module = import_module(P1_STRATEGIES[strategy][0].__module__)
    with (
        patch.object(litellm, "completion", generate),
        patch.object(module, "completion", generate),
        patch.object(httpx.Client, "send", successful_send),
    ):
        with b.install(), b.stage("proposal"):
            rewrite, _, cost = action.llm_instantiate({"name": "summary"}, MODEL, [])
    assert rewrite.model == MODEL
    assert cost == pytest.approx(0.0004)
    assert b.snapshot()["known_cost_usd"] == pytest.approx(cost)
    assert b.snapshot()["requests"] == 2 and b.snapshot()["complete"]
    assert [r["stage"] for r in b.records] == ["proposal", "proposal"]


def test_failure_stops_retries_and_keeps_reservation() -> None:
    b = budget()

    def rejected(client, request, **kwargs):
        return httpx.Response(
            400, request=request, json={"error": {"message": "invalid parameter"}}
        )

    with (
        patch.object(litellm, "completion", fake_completion),
        patch.object(httpx.Client, "send", autospec=True, side_effect=rejected) as send,
    ):
        with b.install():
            with pytest.raises(httpx.HTTPStatusError, match="400"):
                litellm.completion(model=MODEL)
            with pytest.raises(BudgetStopped):
                litellm.completion(model=MODEL)
            with b.partition("validation"), pytest.raises(BudgetStopped):
                litellm.completion(model=MODEL)
        assert send.call_count == 1
    snap = b.snapshot()
    assert not snap["complete"] and snap["known_cost_usd"] == 0
    assert snap["records"][0]["http_status"] == 400
    assert snap["reserved_or_spent_usd"] > 0


def test_partition_exhaustion_leaves_validation_reserved() -> None:
    b = RequestBudget(
        max_usd=10,
        max_requests=3,
        models=[MODEL],
        partitions={"search": (7, 1), "validation": (3, 2)},
    )
    with (
        patch.object(litellm, "completion", fake_completion),
        patch.object(
            httpx.Client, "send", autospec=True, side_effect=successful_send
        ) as send,
    ):
        with b.install():
            litellm.completion(model=MODEL)
            with pytest.raises(BudgetStopped, match="partition"):
                litellm.completion(model=MODEL)
            assert b.stopped
            with b.partition("validation"):
                assert not b.stopped
                litellm.completion(model=MODEL)
        assert send.call_count == 2


def test_concurrent_reservations_cannot_exceed_budget() -> None:
    b = RequestBudget(
        max_usd=1, max_requests=20, models=[MODEL], partitions={"search": (1, 20)}
    )

    def reserve(_):
        try:
            b._reserve(
                "gpt-6.1-terra",
                0.3,
                datetime.now(UTC),
                input_token_bound=131072,
                request_bytes=100000,
            )
            return True
        except BudgetStopped:
            return False

    with ThreadPoolExecutor(max_workers=10) as pool:
        assert sum(pool.map(reserve, range(20))) == 3
    assert b.snapshot()["reserved_or_spent_usd"] == pytest.approx(0.9)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "unknown"),
        ("stream", True),
        ("background", True),
        ("previous_response_id", "old"),
        ("tools", [{"type": "web_search"}]),
    ],
)
def test_unsafe_or_unbounded_request_rejected_before_send(field, value) -> None:
    b = budget()
    body = {"model": "gpt-6.1-terra", "input": "hello", field: value}
    with pytest.raises(BudgetStopped):
        b._request(
            httpx.Request("POST", "https://api.openai.com/v1/responses", json=body)
        )
    assert b.snapshot()["requests"] == 0


@pytest.mark.parametrize("field", ["input", "instructions", "tools", "text"])
def test_reservation_covers_complete_request(field: str) -> None:
    body = {"model": "gpt-6.1-terra", "input": "hello", "max_output_tokens": 100000}
    content = "planning context " * 5000
    body[field] = {
        "input": content,
        "instructions": content,
        "tools": [{"type": "function", "name": "submit", "description": content}],
        "text": {"format": {"type": "json_schema", "description": content}},
    }[field]
    request = httpx.Request("POST", "https://api.openai.com/v1/responses", json=body)
    bounded, _, sent, reservation, input_bound = budget()._request(request)
    assert len(bounded.content) > 65536
    assert sent[field] == body[field]
    assert input_bound == len(bounded.content) + 4096
    # Terra's maximum standard/cache-write input rate is $1.25 per million.
    assert reservation == pytest.approx(input_bound * 1.25e-6 + 100000 * 5e-6)


@pytest.mark.parametrize("size", [168794, 300000])
def test_large_request_is_sent_and_settled(size: int) -> None:
    b = budget()
    with (
        patch.object(litellm, "completion", fake_completion),
        patch.object(httpx.Client, "send", autospec=True, side_effect=successful_send) as send,
    ):
        with b.install():
            response = litellm.completion(model=MODEL, input="x" * size)
    assert response._completion_cost == pytest.approx(0.0002) and send.call_count == 1
    sent = json.loads(send.call_args.args[1].content)
    assert sent["input"] == "x" * size
    record = b.snapshot()["records"][0]
    assert b.snapshot()["complete"]
    assert record["cost_usd"] == pytest.approx(0.0002)
    multiplier = 2 if size > 272000 else 1
    output_multiplier = 1.5 if size > 272000 else 1
    assert record["reservation_usd"] == pytest.approx(
        record["input_token_bound"] * 1.25e-6 * multiplier
        + 100000 * 5e-6 * output_multiplier
    )


def test_configured_model_is_not_a_hardcoded_experiment_list() -> None:
    b = RequestBudget(
        max_usd=10, max_requests=2, models=["openai/gpt-6.1-sol"],
        partitions={"search": (10, 2)},
    )
    _, model, _, reservation, _ = b._request(httpx.Request(
        "POST", "https://api.openai.com/v1/responses",
        json={"model": "gpt-6.1-sol", "input": "test", "max_output_tokens": 1000},
    ))
    assert model == "gpt-6.1-sol" and reservation > 0
    with pytest.raises(BudgetStopped, match="unapproved model"):
        b._request(httpx.Request(
            "POST", "https://api.openai.com/v1/responses",
            json={"model": "gpt-6.1-terra", "input": "test"},
        ))


def test_settlement_checks_this_requests_reserved_input_bound() -> None:
    b = budget()
    record = {
        "model": "gpt-6.1-terra",
        "started_at": datetime.now(UTC).isoformat(),
        "reservation_usd": 1,
        "input_token_bound": 5000,
    }
    with pytest.raises(ValueError, match="token bounds"):
        b._settle(
            record,
            {"usage": {"input_tokens": 5001, "output_tokens": 1}},
            {"max_output_tokens": 4096},
        )


def test_large_planning_request_still_needs_available_dollars() -> None:
    b = RequestBudget(
        max_usd=0.01, max_requests=2, models=[MODEL], partitions={"search": (0.01, 2)}
    )
    request = httpx.Request(
        "POST",
        "https://api.openai.com/v1/responses",
        json={"model": "gpt-6.1-terra", "input": "x" * 80000, "max_output_tokens": 1000},
    )
    bounded, model, _, reservation, input_bound = b._request(request)
    with pytest.raises(BudgetStopped, match="remaining total budget.*reservation"):
        b._reserve(
            model,
            reservation,
            datetime.now(UTC),
            input_token_bound=input_bound,
            request_bytes=len(bounded.content),
        )
    assert b.snapshot()["requests"] == 0


def test_unknown_usage_stops_and_restores_installation() -> None:
    b = budget()
    with (
        patch.object(litellm, "completion", fake_completion),
        patch.object(httpx.Client, "send", return_value=httpx.Response(200, json={})),
    ):
        with b.install():
            with pytest.raises(ValueError, match="usage"):
                litellm.completion(model=MODEL)
    assert b.stopped and not b.snapshot()["complete"]
    with budget().install():
        pass


@pytest.mark.parametrize("problem", ["unknown_price", "wrong_route"])
def test_model_configuration_does_not_bypass_price_or_route(problem: str) -> None:
    model = "unknown-model" if problem == "unknown_price" else "deepseek-flash"
    b = RequestBudget(max_usd=1, max_requests=1, models=[model],
                      partitions={"search": (1, 1)})
    with pytest.raises(BudgetStopped, match="price unavailable|provider route"):
        b._request(httpx.Request("POST", "https://api.openai.com/v1/responses",
                                json={"model": model, "input": "test"}))
    assert b.snapshot()["requests"] == 0


def test_deepseek_nested_planner_only_counts_real_send() -> None:
    from am_docetl_runner.providers import planning_route

    route = planning_route("deepseek/deepseek-flash")

    def dispatch(*args, **kwargs):
        if kwargs["model"] == route:
            return litellm.completion(model="openai/responses/deepseek-flash")
        return fake_completion(*args, **kwargs)

    b = budget()
    with (
        patch.object(litellm, "completion", dispatch),
        patch.object(httpx.Client, "send", successful_send),
    ):
        with b.install():
            result = litellm.completion(model=route)
    assert b.snapshot()["requests"] == 1
    assert getattr(result, "_completion_cost") > 0


def test_settlement_uses_request_time_not_review_time() -> None:
    b = budget()
    values = []
    for hour in (2, 5):
        record = {
            "model": "deepseek-flash",
            "started_at": datetime(2026, 11, 24, hour, tzinfo=UTC).isoformat(),
            "reservation_usd": 1,
            "input_token_bound": 131072,
        }
        b._settle(
            record,
            {"usage": {"prompt_tokens": 100000, "completion_tokens": 1000}},
            {"max_tokens": 4096},
        )
        values.append(record["cost_usd"])
    assert values[0] == pytest.approx(values[1] * 2)


@pytest.mark.parametrize(
    "model", ["deepseek/deepseek-flash", MODEL, "am_deepseek_planner/deepseek-flash"]
)
def test_real_litellm_routes_use_guarded_http(
    model: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import yaml
    from agent_memory.adapters.docetl.adapter import DocetlAdapter
    from am_docetl_runner.providers import planning_route
    from agent_memory.adapters.docetl.moar_search import AdaptedSearch, STRATEGIES
    from agent_memory.adapters.docetl.moar_calls import planning_calls
    from moar_test_support import topics_case

    planning_route("deepseek/deepseek-flash")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    observed = []
    q, old, fresh, _ = topics_case()
    config = DocetlAdapter(model="deepseek/deepseek-flash").export_pipeline(q)
    join = q.inputs[0]
    sample = {
        join.inputs[1].params["name"]: old,
        join.inputs[0].inputs[0].inputs[0].params["name"]: fresh,
    }
    for name, rows in sample.items():
        config["datasets"][name]["path"] = rows
    config["pipeline"]["output"]["path"] = str(tmp_path / "result.json")
    path = tmp_path / "baseline.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    search = AdaptedSearch(
        str(path),
        models=[MODEL, "deepseek/deepseek-flash"],
        planning_model="deepseek/deepseek-flash",
        sample=sample,
        evaluate=lambda _: {"quality": 1.0},
        metric="quality",
        output_dir=str(tmp_path / "search"),
        strategies=tuple(STRATEGIES),
        prefilter_model=MODEL,
    )
    options = search._build_action_options(search.root, "acc")
    prompt, _ = search._expansion_prompt(search.root, options, "acc")

    def respond(client, request, **kwargs):
        body = json.loads(request.read())
        observed.append(body)
        if request.url.path.endswith("responses"):
            result = {
                "id": "resp_test",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": body["model"],
                "output": [
                    {
                        "id": "msg_test",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"ok":true}',
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120,
                },
            }
        else:
            result = {
                "id": "chat_test",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"ok":true}'},
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                },
            }
        return httpx.Response(200, request=request, json=result)

    b = budget()
    with patch.object(httpx.Client, "send", autospec=True, side_effect=respond):
        with b.install(), planning_calls({"max_tokens": 100000, "timeout": 180}):
            response = litellm.completion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "test",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"],
                            "additionalProperties": False,
                        },
                    },
                },
            )
    assert len(observed) == 1
    assert observed[0].get("max_output_tokens", observed[0].get("max_tokens")) == 100000
    assert b.snapshot()["complete"] and b.snapshot()["requests"] == 1
    assert getattr(response, "_completion_cost") == b.snapshot()["known_cost_usd"]
    record = b.snapshot()["records"][0]
    assert 65536 < record["request_bytes"] < record["input_token_bound"] <= 131072
    encoded = json.dumps(observed[0], ensure_ascii=False)
    assert json.dumps(prompt, ensure_ascii=False)[1:-1] in encoded
