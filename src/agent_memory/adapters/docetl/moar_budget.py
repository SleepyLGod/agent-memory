"""Process-scoped accounting for explicitly authorized search experiment calls."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import sys
from threading import Event, Lock, local
from contextvars import ContextVar, copy_context
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import patch

import httpx
import litellm
from litellm.litellm_core_utils.llm_cost_calc.utils import (
    _get_service_tier_cost_key,
    generic_cost_per_token,
)
from litellm.types.utils import ModelInfo, Usage

from .pricing import register_prices


class BudgetStopped(RuntimeError):
    """No additional provider request may be sent in this budget scope."""


_installation = Lock()
_INPUT_FRAMING_ALLOWANCE = 4096


def _model_price(model: str) -> ModelInfo:
    info = (litellm.model_cost.get(model)
            or litellm.model_cost.get(f"deepseek/{model}")
            or litellm.model_cost.get(f"openai/{model}"))
    if not info or "input_cost_per_token" not in info or (
        info.get("mode") != "embedding" and "output_cost_per_token" not in info
    ):
        raise BudgetStopped("verified model price unavailable")
    return info


def embedding_routes(models: Sequence[str], endpoints: Mapping[str, str]) -> dict[str, httpx.URL]:
    """Validate experiment routes before persisting them or installing the budget."""
    allowed = {m.rsplit("/", 1)[-1] for m in models}
    routes = {}
    for model, value in endpoints.items():
        name = model.rsplit("/", 1)[-1]
        if not isinstance(value, str) or name not in allowed:
            raise ValueError("embedding endpoints require an authorized model and URL")
        url = httpx.URL(value)
        if url != httpx.URL("https://api.openai.com/v1/embeddings"):
            raise ValueError("embedding endpoints must use the approved official HTTPS embeddings route")
        if name in routes and routes[name] != url:
            raise ValueError("ambiguous embedding route")
        routes[name] = url
    return routes


def _output_bound(body: dict, info: ModelInfo) -> int:
    limits = [body[k] for k in ("max_output_tokens", "max_completion_tokens", "max_tokens")
              if k in body]
    if len(limits) > 1:
        raise BudgetStopped("ambiguous model output bound")
    limit = limits[0] if limits else info.get("max_output_tokens")
    count = body.get("n", 1)
    if type(limit) is not int or limit < 1 or type(count) is not int or count < 1:
        raise BudgetStopped("verified output bound unavailable; configure the call explicitly")
    return limit * count


def _service_tier(body: dict, info: ModelInfo) -> str | None:
    tier = body.get("service_tier")
    if tier in (None, "default"):
        return None
    if not isinstance(tier, str):
        raise BudgetStopped("verified service tier price unavailable")
    for base in ("input_cost_per_token", "output_cost_per_token"):
        key = _get_service_tier_cost_key(base, tier)
        if key == base or key not in info:
            raise BudgetStopped(f"verified service tier price unavailable: {tier}")
    return tier


class RequestBudget:
    """Reserve before each HTTP send, then settle using provider-reported usage.

    Install only in a dedicated synchronous experiment process. This is not a
    default provider configuration or a general network sandbox. Unknown usage
    retains its reservation and stops the entire experiment.
    """

    def __init__(
        self,
        *,
        max_usd: float,
        max_requests: int,
        models: Sequence[str],
        partitions: Mapping[str, tuple[float, int]],
        ledger_path: Path | None = None,
        embedding_endpoints: Mapping[str, str] | None = None,
        embedding_deployments: list[dict] | None = None,
        model_deployments: list[dict] | None = None,
    ) -> None:
        if (
            not math.isfinite(max_usd)
            or max_usd <= 0
            or type(max_requests) is not int
            or max_requests < 1
        ):
            raise ValueError("budget limits must be positive")
        if not partitions or any(
            not math.isfinite(v[0]) or v[0] <= 0 or type(v[1]) is not int or v[1] < 1
            for v in partitions.values()
        ):
            raise ValueError("partition limits must be positive")
        self.max_usd, self.max_requests = max_usd, max_requests
        self.partitions = dict(partitions)
        if not models or any(not isinstance(m, str) or not m.rsplit("/", 1)[-1] for m in models):
            raise ValueError("budget requires explicit nonempty model names")
        self.models = {m.rsplit("/", 1)[-1] for m in models}
        self.embedding_endpoints = embedding_routes(models, embedding_endpoints or {})
        self.embedding_resources = None
        self.completion_resources = None
        if model_deployments:
            from am_docetl_runner.completions import CompletionResources

            self.completion_resources = CompletionResources(model_deployments)
            if not set(self.completion_resources.models) <= set(models):
                raise ValueError("completion deployments require authorized model aliases")
        if embedding_deployments:
            from am_docetl_runner.embeddings import EmbeddingResources

            self.embedding_resources = EmbeddingResources(embedding_deployments)
            if not set(self.embedding_resources.models) <= set(models):
                raise ValueError("embedding deployments require authorized model aliases")
        self.records: list[dict[str, Any]] = []
        self._partition_context: ContextVar[str] = ContextVar("budget_partition", default=next(iter(partitions)))
        self._stage_context: ContextVar[str] = ContextVar("budget_stage", default="preflight")
        self._candidate_context: ContextVar[str | None] = ContextVar("budget_candidate", default=None)
        self._lock = Lock()
        self._local = local()
        self._halt: str | None = None
        self._exhausted: set[str] = set()
        self.ledger_path = ledger_path
        if ledger_path is not None:
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation prevents a restart from resetting the same bill.
            with ledger_path.open("x"):
                pass
        register_prices()

    @property
    def _partition(self) -> str:
        return self._partition_context.get()

    @property
    def _stage(self) -> str:
        return self._stage_context.get()

    @contextmanager
    def candidate(self, name: str) -> Iterator[None]:
        """Attribute nested synchronous calls to their evaluated or expanded plan."""
        token = self._candidate_context.set(name)
        try:
            yield
        finally:
            self._candidate_context.reset(token)

    @property
    def stopped(self) -> bool:
        """Whether the current partition or entire experiment has stopped."""
        return self._halt is not None or self._partition in self._exhausted

    @contextmanager
    def partition(self, name: str) -> Iterator[None]:
        """Select a predeclared allocation without resetting its spent amount."""
        if name not in self.partitions:
            raise ValueError("unknown budget partition")
        token = self._partition_context.set(name)
        try:
            yield
        finally:
            self._partition_context.reset(token)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Label calls, including calls in a native operator's worker threads."""
        if name not in {"preflight", "proposal", "execution", "judge"}:
            raise ValueError("unknown request stage")
        token = self._stage_context.set(name)
        try:
            if self.stopped:
                raise BudgetStopped(self._halt or "partition budget exhausted")
            yield
        finally:
            self._stage_context.reset(token)

    def snapshot(self) -> dict[str, Any]:
        """Return auditable spend, unresolved reservations and request labels."""
        with self._lock:
            return {
                "max_usd": self.max_usd,
                "max_requests": self.max_requests,
                "known_cost_usd": sum(r.get("cost_usd", 0.0) for r in self.records),
                "reserved_or_spent_usd": sum(self._charge(r) for r in self.records),
                "requests": len(self.records),
                "complete": all("cost_usd" in r for r in self.records),
                "stop_reason": self._halt,
                "exhausted_partitions": sorted(self._exhausted),
                "records": deepcopy(self.records),
            }

    @staticmethod
    def _charge(record: dict) -> float:
        return record.get("cost_usd", record["reservation_usd"])

    def _persist(self, record: dict) -> None:
        if self.ledger_path is not None:
            try:
                with self.ledger_path.open("a") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
            except OSError:
                self._halt = "request ledger could not be saved"
                raise

    def _reserve(
        self,
        model: str,
        reservation: float,
        started: datetime,
        *,
        input_token_bound: int,
        request_bytes: int,
    ) -> dict:
        with self._lock:
            if self.stopped:
                raise BudgetStopped(self._halt or "partition budget exhausted")
            current = [r for r in self.records if r["partition"] == self._partition]
            dollars, requests = self.partitions[self._partition]
            if len(self.records) >= self.max_requests:
                self._halt = "total request budget exhausted"
                raise BudgetStopped(self._halt)
            if sum(self._charge(r) for r in self.records) + reservation > self.max_usd:
                self._halt = "remaining total budget cannot cover request reservation"
                raise BudgetStopped(self._halt)
            if len(current) >= requests:
                self._exhausted.add(self._partition)
                raise BudgetStopped("partition request budget exhausted")
            if sum(self._charge(r) for r in current) + reservation > dollars:
                self._exhausted.add(self._partition)
                raise BudgetStopped("remaining partition budget cannot cover request reservation")
            record = {
                "id": len(self.records),
                "model": model,
                "partition": self._partition,
                "stage": self._stage,
                "candidate": self._candidate_context.get(),
                "started_at": started.isoformat(),
                "reservation_usd": reservation,
                "input_token_bound": input_token_bound,
                "request_bytes": request_bytes,
                "status": "reserved",
            }
            self.records.append(record)
            self._persist(record)
            return record

    def _request(
        self, request: httpx.Request
    ) -> tuple[httpx.Request, str, dict, float, int]:
        host = request.url.host
        body = json.loads(request.read())
        model = body.get("model")
        embedding_resource = self.embedding_resources.match(request.url, model) if self.embedding_resources else None
        completion_resource = self.completion_resources.match(request.url, model) if self.completion_resources else None
        resource = embedding_resource or completion_resource
        if request.method != "POST" or (resource is None and (
            request.url.scheme != "https" or request.url.port not in (None, 443)
        )):
            raise BudgetStopped(
                "only bounded official HTTPS model requests are allowed"
            )
        allowed_paths = {
            "api.openai.com": {"/v1/responses", "/v1/chat/completions"},
            "api.deepseek.com": {
                "/responses",
                "/v1/responses",
                "/chat/completions",
                "/v1/chat/completions",
                "/beta/chat/completions",
            },
        }
        embedding = embedding_resource is not None or self.embedding_endpoints.get(model) == request.url
        if resource is None and not embedding and (request.url.path not in allowed_paths.get(host, set()) or request.url.query):
            raise BudgetStopped(
                "request route is not an approved official model endpoint"
            )
        if resource is not None:
            model = resource
        elif model not in self.models:
            raise BudgetStopped("unapproved model or provider route")
        info = self._price(model)
        provider = info.get("litellm_provider")
        if resource is None and (not isinstance(provider, str) or {
            "openai": "api.openai.com", "deepseek": "api.deepseek.com",
        }.get(provider) != host):
            raise BudgetStopped("unapproved model or provider route")
        if embedding and (info.get("mode") != "embedding" or "input" not in body):
            raise BudgetStopped("verified embedding model and input are required")
        if (
            body.get("stream")
            or body.get("background")
            or body.get("previous_response_id")
        ):
            raise BudgetStopped(
                "streaming, background and hidden conversation inputs are disabled"
            )
        if any(t.get("type") != "function" for t in body.get("tools", [])):
            raise BudgetStopped("built-in tool costs are not in this experiment")
        raw = json.dumps(body, ensure_ascii=False).encode()
        if any(
            s in raw
            for s in (
                b'"image_url"',
                b'"input_image"',
                b'"input_audio"',
                b'"file_id"',
                b'"file_url"',
            )
        ):
            raise BudgetStopped("only inline text requests are supported")
        output_bound = 0 if embedding else _output_bound(body, info)
        tier = _service_tier(body, info)
        raw = request.content
        # Conservatively count every serialized UTF-8 byte as an input token,
        # including history, tools and schemas, plus provider framing headroom.
        # This is a reservation bound, not a tokenizer estimate or billed usage.
        input_bound = len(raw) + _INPUT_FRAMING_ALLOWANCE
        # Let LiteLLM price both standard input and cache writes, including tiers.
        # Reserve the more expensive case; do not assume a cache hit or discount.
        info.pop("off_peak_pricing", None)
        reservation = max(
            sum(generic_cost_per_token(
                model,
                Usage(
                    prompt_tokens=input_bound,
                    completion_tokens=output_bound,
                    total_tokens=input_bound + output_bound,
                    prompt_tokens_details={"cache_creation_tokens": writes},
                ),
                provider,
                model_info=info,
                service_tier=tier,
            ))
            for writes in ((0,) if embedding else (0, input_bound))
        )
        if not math.isfinite(reservation) or reservation < 0 or (reservation == 0 and resource is None):
            raise BudgetStopped("cannot reserve a verified request cost")
        return request, model, body, reservation, input_bound

    def _price(self, model: str) -> ModelInfo:
        if self.completion_resources and model in self.completion_resources.models:
            return self.completion_resources.price(model)
        if self.embedding_resources and model in self.embedding_resources.models:
            return self.embedding_resources.price(model)
        return deepcopy(_model_price(model))

    def _settle(self, record: dict, payload: dict, body: dict) -> None:
        info = self._price(record["model"])
        configured = any(resources is not None and record["model"] in resources.models
                         for resources in (self.embedding_resources, self.completion_resources))
        if configured:
            record.update(price=info, cost_basis="configured_api_price")
        usage = payload.get("usage")
        if usage is None and configured and record["reservation_usd"] == 0:
            # An explicitly free API needs no invented token count to settle.
            record.update(cost_usd=0.0, usage=None, status="settled")
            return
        if not isinstance(usage, dict):
            raise ValueError("provider usage unavailable")
        incoming = usage.get("prompt_tokens", usage.get("input_tokens"))
        embedding = self._price(record["model"]).get("mode") == "embedding"
        outgoing = 0 if embedding else usage.get("completion_tokens", usage.get("output_tokens"))
        if (
            type(incoming) is not int
            or type(outgoing) is not int
            or incoming < 0
            or outgoing < 0
        ):
            raise ValueError("invalid provider token counts")
        limit = 0 if embedding else _output_bound(body, self._price(record["model"]))
        if incoming > record["input_token_bound"] or outgoing > limit:
            raise ValueError("provider exceeded reserved token bounds")
        details = deepcopy(
            usage.get("prompt_tokens_details", usage.get("input_tokens_details", {}))
            or {}
        )
        if "prompt_cache_hit_tokens" in usage:
            details["cached_tokens"] = usage["prompt_cache_hit_tokens"]
        normalized = Usage(
            prompt_tokens=incoming,
            completion_tokens=outgoing,
            total_tokens=incoming + outgoing,
            prompt_tokens_details=details,
            completion_tokens_details=usage.get(
                "completion_tokens_details", usage.get("output_tokens_details")
            ),
        )
        model = record["model"]
        info = self._price(model)
        provider = info["litellm_provider"]
        cost = sum(
            generic_cost_per_token(
                model,
                normalized,
                provider,
                current_time=datetime.fromisoformat(record["started_at"]),
                model_info=info,
                service_tier=_service_tier(
                    {"service_tier": payload.get("service_tier", body.get("service_tier"))}, info,
                ),
            )
        )
        if not math.isfinite(cost) or cost < 0 or cost > record["reservation_usd"]:
            raise ValueError("unverifiable provider cost")
        record.update(cost_usd=cost, usage=usage, status="settled")

    @contextmanager
    def install(self) -> Iterator[None]:
        """Intercept actual sends and completion aliases in this process only."""
        if not _installation.acquire(blocking=False):
            raise RuntimeError("a budget is already installed in this process")
        original = litellm.completion
        original_embedding = litellm.embedding
        send = httpx.Client.send
        submit = ThreadPoolExecutor.submit
        from docetl.operations.utils import api as docetl_api

        native_timeout = docetl_api.timeout
        closing = Event()
        workers: list[Event] = []

        def tracked_timeout(seconds: float) -> Any:
            def decorate(func: Any) -> Any:
                def invoke(*args: Any, **kwargs: Any) -> Any:
                    context = copy_context()
                    with self._lock:
                        if closing.is_set():
                            raise BudgetStopped("request scope is closing")
                        done = Event()
                        workers.append(done)

                    def tracked(*args: Any, **kwargs: Any) -> Any:
                        try:
                            return context.run(func, *args, **kwargs)
                        finally:
                            done.set()

                    try:
                        return native_timeout(seconds)(tracked)(*args, **kwargs)
                    except Exception as exc:
                        # Native timeout leaves its worker alive. Other errors
                        # either finished the worker or failed to start it.
                        if isinstance(exc, TimeoutError):
                            self._halt = "DocETL worker timed out"
                        else:
                            done.set()
                        raise

                return invoke

            return decorate

        def guarded_send(
            client: httpx.Client, request: httpx.Request, **kwargs: Any
        ) -> httpx.Response:
            if closing.is_set():
                raise BudgetStopped("request scope is closing")
            try:
                bounded, model, body, reservation, input_bound = self._request(request)
                record = self._reserve(
                    model,
                    reservation,
                    datetime.now(UTC),
                    input_token_bound=input_bound,
                    request_bytes=len(bounded.content),
                )
            except BudgetStopped:
                raise
            except Exception as exc:
                self._halt = f"request preflight failed: {type(exc).__name__}"
                raise BudgetStopped(self._halt) from exc
            try:
                response = send(
                    client, bounded, **{**kwargs, "follow_redirects": False}
                )
                response.read()
                if response.status_code != 200:
                    record.update(status="unknown", http_status=response.status_code)
                    self._halt = "provider rejected request without confirmed usage"
                    # Let the SDK report the original provider error, rather
                    # than replacing a useful rejection with a generic 500.
                    # Any SDK retry still hits the stopped request ledger.
                    return response
                self._settle(record, response.json(), body)
                receipts = getattr(self._local, "receipts", None)
                if receipts is not None:
                    receipts.append(record)
                return response
            except Exception as exc:
                record.update(status="unknown", error=type(exc).__name__)
                self._halt = "provider call or usage could not be confirmed"
                raise
            finally:
                with self._lock:
                    self._persist(record)

        def provider_call(call: Any, response_type: type, *args: Any, **kwargs: Any) -> Any:
            if closing.is_set():
                raise BudgetStopped("request scope is closing")
            if self.stopped:
                raise BudgetStopped(self._halt or "partition budget exhausted")
            previous = getattr(self._local, "receipts", None)
            self._local.receipts = []
            try:
                result: Any = call(*args, **kwargs)
                if not isinstance(result, response_type):
                    raise BudgetStopped("expected a non-streaming model response")
                receipts = self._local.receipts
                if not receipts and result._hidden_params.get("cache_hit") is not True:
                    self._halt = "completion bypassed the request ledger"
                    raise BudgetStopped(self._halt)
                cost = sum(r["cost_usd"] for r in receipts)
                setattr(result, "_completion_cost", cost)
                result._hidden_params["response_cost"] = cost
                return result
            finally:
                # Forward actual sends, not child totals, through nested providers.
                # Outer cache hits have no child call and are settled above as zero.
                if previous is not None:
                    previous.extend(self._local.receipts)
                self._local.receipts = previous

        def completion(*args: Any, **kwargs: Any) -> Any:
            return provider_call(original, litellm.ModelResponse, *args, **kwargs)

        def embedding(*args: Any, **kwargs: Any) -> Any:
            return provider_call(original_embedding, litellm.EmbeddingResponse, *args, **kwargs)

        def no_async(*args: Any, **kwargs: Any) -> Any:
            raise BudgetStopped("asynchronous provider calls are not enabled")

        def contextual_submit(pool: ThreadPoolExecutor, call: Any, *args: Any, **kwargs: Any) -> Any:
            return submit(pool, copy_context().run, call, *args, **kwargs)

        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(ThreadPoolExecutor, "submit", contextual_submit))
                for module in list(sys.modules.values()):
                    if module is not None and getattr(
                        module, "__name__", ""
                    ).startswith("docetl."):
                        if getattr(module, "completion", None) is original:
                            stack.enter_context(
                                patch.object(module, "completion", completion)
                            )
                        if getattr(module, "embedding", None) is original_embedding:
                            stack.enter_context(patch.object(module, "embedding", embedding))
                stack.enter_context(patch.object(litellm, "completion", completion))
                stack.enter_context(patch.object(litellm, "embedding", embedding))
                stack.enter_context(patch.object(httpx.Client, "send", guarded_send))
                stack.enter_context(patch.object(httpx.AsyncClient, "send", no_async))
                stack.enter_context(
                    patch.object(docetl_api, "timeout", tracked_timeout)
                )
                try:
                    yield
                finally:
                    # A timed-out DocETL worker can still start a gleaning call.
                    # Reject new calls and drain those workers before restoring
                    # any provider hook or moving to the next budget partition.
                    with self._lock:
                        closing.set()
                        pending = tuple(workers)
                    for done in pending:
                        done.wait()
        finally:
            _installation.release()
