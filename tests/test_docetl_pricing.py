"""Offline prices and unknown-cost protection for MOAR candidates."""

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest


@pytest.fixture
def pricing() -> Any:
    pytest.importorskip("litellm")
    from agent_memory.adapters.docetl import pricing

    return pricing


def response(model: str, prompt: int = 521, output: int = 110) -> Any:
    """Construct an offline completion with explicit token usage."""
    from litellm import ModelResponse

    return ModelResponse(
        model=model,
        usage={
            "prompt_tokens": prompt,
            "completion_tokens": output,
            "total_tokens": prompt + output,
        },
        choices=[{"message": {"role": "assistant", "content": "saved answer"}}],
    )


@pytest.mark.parametrize(
    "model,input_rate,output_rate",
    [
        ("gpt-6.1-terra", 1, 5),
        ("gpt-6-luna", 0.1, 0.5),
        ("gpt-6.2-astra", 8, 40),
        ("gpt-6-astra", 10, 50),
        ("gpt-6.2-sol", 2, 10),
        ("gpt-6.1-sol", 2, 10),
    ],
)
def test_official_standard_rates(
    pricing: Any, model: str, input_rate: float, output_rate: float
) -> None:
    import litellm

    pricing.register_prices()
    for name in (model, f"openai/{model}"):
        assert litellm.completion_cost(response(name)) == pytest.approx(
            (521 * input_rate + 110 * output_rate) / 1e6
        )


def test_unknown_cost_cannot_score(pricing: Any) -> None:
    api = SimpleNamespace(_track_token_usage=lambda *args: None)
    audit = pricing.CostAudit(api)
    api._track_token_usage(
        "openai/unknown-priced-model", response("unknown-priced-model")
    )
    with pytest.raises(ValueError, match="unavailable"):
        audit.verify(0)


def test_zero_calls_and_explicit_zero_cost(pricing: Any) -> None:
    api = SimpleNamespace(_track_token_usage=lambda *args: None)
    audit = pricing.CostAudit(api)
    audit.verify(0)
    r = response("offline")
    r._completion_cost = 0.0
    api._track_token_usage("offline", r)
    audit.verify(0)
    assert len(audit.records) == 1


def test_missing_charge_detected(pricing: Any) -> None:
    pricing.register_prices()
    api = SimpleNamespace(_track_token_usage=lambda *args: None)
    audit = pricing.CostAudit(api)
    api._track_token_usage("openai/gpt-6.1-terra", response("gpt-6.1-terra"))
    with pytest.raises(ValueError, match="total"):
        audit.verify(0)
    audit.verify(0.001071)
    assert audit.records[0]["usage"]["prompt_tokens"] == 521
    assert audit.records[0]["recorded_at"]


@pytest.mark.parametrize("hour,rate", [(2, 1), (16, 0.5)])
def test_deepseek_peak_and_cache(
    pricing: Any, monkeypatch: pytest.MonkeyPatch, hour: int, rate: float
) -> None:
    import litellm
    from litellm.types.utils import PromptTokensDetailsWrapper

    pricing.register_prices()
    monkeypatch.setattr(
        "litellm.litellm_core_utils.llm_cost_calc.utils.current_billing_time",
        lambda: datetime(2026, 11, 24, hour, tzinfo=UTC),
    )
    r = response("deepseek-flash", 1000, 100)
    r.usage.prompt_tokens_details = PromptTokensDetailsWrapper(cached_tokens=400)
    assert litellm.completion_cost(r, custom_llm_provider="deepseek") == pytest.approx(
        (600 * 0.3 + 400 * 0.006 + 100 * 1.2) * rate / 1e6
    )


def test_terra_cached_and_long_context(pricing: Any) -> None:
    import litellm
    from litellm.types.utils import PromptTokensDetailsWrapper

    pricing.register_prices()
    r = response("gpt-6.1-terra", 300000, 100)
    r.usage.prompt_tokens_details = PromptTokensDetailsWrapper(cached_tokens=100000)
    assert litellm.completion_cost(r) == pytest.approx(
        (200000 * 2 + 100000 * 0.1 + 100 * 7.5) / 1e6
    )


def test_registration_preserves_capabilities(pricing: Any) -> None:
    import litellm
    from copy import deepcopy

    old = deepcopy(litellm.model_cost["gpt-6-luna"])
    ds = deepcopy(litellm.model_cost["deepseek/deepseek-flash"])
    pricing.register_prices()
    pricing.register_prices()
    for key, value in old.items():
        if "cost" not in key:
            assert litellm.model_cost["gpt-6-luna"][key] == value
    assert litellm.model_cost["deepseek/deepseek-flash"] == ds


def test_failed_accounting_does_not_publish_candidate(
    pricing: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pytest.importorskip("am_docetl_runner")
    from agent_memory.adapters.docetl.moar import _run_candidate

    class Runner:
        total_cost = 0.0

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._native = SimpleNamespace(
                api=SimpleNamespace(
                    _track_token_usage=lambda *a: None, default_lm_api_base="offline"
                )
            )
            kwargs["on_api"](self._native.api)

        def run(self) -> tuple[list[dict[str, str]], float]:
            self._native.api._track_token_usage("openai/no-price", response("no-price"))
            return [{"body": "valid output, unknown cost"}], 1.0

    monkeypatch.setattr("agent_memory.adapters.docetl.moar.AdaptedDSLRunner", Runner)
    path = tmp_path / "candidate.json"
    config = {
        "datasets": {"raw": {"type": "memory", "path": []}},
        "operations": [{"name": "identity", "type": "am_rows", "action": "identity"}],
        "pipeline": {
            "steps": [
                {
                    "name": "output",
                    "inputs": {"source": "raw"},
                    "operations": ["identity"],
                }
            ]
        },
    }
    node = SimpleNamespace(
        cost=5, sample_result=["old"], result_path=str(path), parsed_yaml=config
    )
    with pytest.raises(ValueError, match="unavailable"):
        _run_candidate(cast(Any, node), None)
    assert node.cost == -1 and node.sample_result == [] and not path.exists()


@pytest.mark.parametrize(
    "failure", ["execution", "before", "score", "unknown", "audit"]
)
def test_failed_candidate_retains_known_spend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: str,
) -> None:
    from agent_memory.adapters.docetl.moar import AdaptedCandidate
    from agent_memory.adapters.docetl.moar_search import AdaptedSearch
    from moar_test_support import graph
    import json
    import yaml

    class Runner:
        total_cost = 0.125
        operation_inputs: dict = {}

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._native = SimpleNamespace(
                api=SimpleNamespace(
                    _track_token_usage=lambda *a: None, default_lm_api_base="offline"
                )
            )
            kwargs["on_api"](self._native.api)

        def run(self) -> Any:
            if failure == "before":
                raise RuntimeError("before calls")
            r = response("offline")
            r._completion_cost = float("nan") if failure == "unknown" else 0.125
            self._native.api._track_token_usage("offline", r)
            if failure in {"score", "unknown"}:
                return [], 0.0
            raise RuntimeError("later step failed")

    monkeypatch.setattr("agent_memory.adapters.docetl.moar.AdaptedDSLRunner", Runner)
    cfg = graph()
    cfg["pipeline"]["output"] = {"type": "file", "path": str(tmp_path / "out.json")}
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(cfg))
    node = AdaptedCandidate(str(plan))
    from threading import RLock

    def score(path: str) -> dict:
        assert failure == "score", "failed execution reached evaluator"
        raise RuntimeError("score failed")

    search = SimpleNamespace(
        max_threads=1,
        tree_lock=RLock(),
        execution_cost=0.0,
        total_search_cost=0.0,
        execution_cost_complete=True,
        failures=[],
        evaluate_func=score,
        evaluation=None,
        budget=None,
    )
    if failure == "audit":
        write = Path.write_text

        def fail_audit(path: Path, *args: Any, **kwargs: Any) -> int:
            if path.name.endswith(".cost.json"):
                raise PermissionError("audit unavailable")
            return write(path, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", fail_audit)
    assert AdaptedSearch._simulate(cast(Any, search), node) == (-1.0, -float("inf"))
    expected = 0.0 if failure in {"before", "unknown"} else 0.125
    assert search.execution_cost == search.total_search_cost == expected
    assert search.execution_cost_complete is (failure != "unknown")
    assert node.cost == -1 and node.sample_result == []
    assert node.operation_inputs == {}
    if failure == "audit":
        assert search.failures[0]["error"] == "later step failed"
        return
    audit = json.loads((tmp_path / "out.cost.json").read_text())
    assert audit["known_cost_usd"] == expected
    assert audit["cost_complete"] is (failure != "unknown")
    assert audit["execution_succeeded"] is (failure == "score")
    assert (tmp_path / "out.json").exists() is (failure == "score")
