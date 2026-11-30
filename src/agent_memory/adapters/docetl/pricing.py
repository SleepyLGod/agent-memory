"""Verified price supplements and per-call accounting for MOAR evaluation."""

from datetime import UTC, datetime
import math
from threading import Lock
from typing import Any

import litellm


VERIFIED_ON = "2026-11-24"
# USD per million tokens: input, cache read, output. Sources:
# https://developers.openai.com/api/docs/models/<model>
_OPENAI = {
    "gpt-6.1-terra": (1.0, .05, 5.0),
    "gpt-6-luna": (.1, .01, .5),
    "gpt-6-astra": (10.0, 1.0, 50.0),
    "gpt-6.2-astra": (8.0, .4, 40.0),
    "gpt-6.1-sol": (2.0, .1, 10.0),
    "gpt-6.2-sol": (2.0, .1, 10.0),
}
_catalog_lock = Lock()


def register_prices() -> None:
    """Supplement LiteLLM prices without replacing model capabilities or routes."""
    updates = {}
    for model, (incoming, cached, outgoing) in _OPENAI.items():
        rates = {
            "input_cost_per_token": incoming / 1e6,
            "cache_read_input_token_cost": cached / 1e6,
            "cache_creation_input_token_cost": incoming * 1.25 / 1e6,
            "output_cost_per_token": outgoing / 1e6,
        }
        rates.update({
            f"{key}_above_272k_tokens": value * (1.5 if key.startswith("output") else 2)
            for key, value in list(rates.items())
        })
        for suffix, multiplier in (("batches", .5), ("priority", 2)):
            rates.update({f"{key}_{suffix}": value * multiplier
                          for key, value in list(rates.items())
                          if not key.endswith(("_batches", "_priority"))})
        # Flex is documented for the earlier generations, not the 6.2 releases.
        if not model.startswith("gpt-6.2"):
            rates.update({f"{key}_flex": value * .5 for key, value in list(rates.items())
                          if not key.endswith(("_batches", "_priority"))})
        updates[model] = {"litellm_provider": "openai", **rates}
    with _catalog_lock:
        changed = {model: rates for model, rates in updates.items()
                   if any(litellm.model_cost.get(model, {}).get(k) != v for k, v in rates.items())}
        if changed:
            litellm.register_model(changed)


class CostAudit:
    """Check actual provider calls before a candidate's total is used for scoring."""

    def __init__(self, api: Any = None) -> None:
        self.records: list[dict[str, Any]] = []
        self._lock = Lock()
        self._apis: list[Any] = []
        if api is not None:
            self.attach(api)

    def attach(self, api: Any) -> None:
        """Observe each root or nested API once within this candidate."""
        with self._lock:
            if any(bound is api for bound in self._apis):
                return
            self._apis.append(api)
            track = api._track_token_usage
            # Instance-local: cached answers do not invoke this native usage hook.
            api._track_token_usage = lambda model, response: self._record(model, response, track)

    def _record(self, model: str, response: Any, track: Any) -> None:
        usage = getattr(response, "usage", None)
        record: dict[str, Any] = {
            "model": model, "response_model": getattr(response, "model", None),
            "recorded_at": datetime.now(UTC).isoformat(),
            "usage": usage.model_dump(mode="json") if usage is not None else None,
            "cost_usd": None,
        }
        metadata = getattr(response, "_hidden_params", {})
        if "am_embedding_resource" in metadata:
            record["resource"] = metadata["am_embedding_resource"]
            record["price_fields"] = metadata["am_embedding_price"]
            record["cost_basis"] = "configured_api_price"
        try:
            price = getattr(response, "_completion_cost", None)
            if price is None:
                if usage is None:
                    raise ValueError("missing usage")
                price = litellm.completion_cost(completion_response=response)
                key = (record["response_model"] or model).removeprefix("openai/")
                entry = litellm.model_cost.get(key, litellm.model_cost.get(model, {}))
                record["price_fields"] = {k: v for k, v in entry.items()
                                          if "cost" in k or k == "off_peak_pricing"}
                record["cost_source"] = "litellm"
            else:
                record["cost_source"] = "response._completion_cost"
            if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price) or price < 0:
                raise ValueError("invalid cost")
            record["cost_usd"] = price
        except Exception as exc:
            # Do not trigger another paid model call for an accounting failure.
            # Keep the failure sticky even if an operator catches an exception.
            record["error"] = type(exc).__name__
        with self._lock:
            self.records.append(record)
        # A response hook may reject its content. Its usage has already occurred.
        track(model, response)

    def verify(self, total: float) -> None:
        """Reject incomplete or inconsistent accounting, including swallowed errors."""
        if any(r["cost_usd"] is None for r in self.records):
            raise ValueError("candidate cost is unavailable; cannot compare costs")
        expected = sum(r["cost_usd"] for r in self.records)
        if not math.isfinite(total) or not math.isclose(total, expected, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("candidate total does not match its priced provider calls")

    @property
    def known_cost(self) -> float:
        """Return priced calls only; completeness is reported separately."""
        return sum(r["cost_usd"] for r in self.records if r["cost_usd"] is not None)

    @property
    def complete(self) -> bool:
        """Whether every recorded call has a known price."""
        return all(r["cost_usd"] is not None for r in self.records)
