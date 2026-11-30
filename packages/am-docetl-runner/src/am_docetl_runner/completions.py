"""Runtime planning-model deployments using LiteLLM's synchronous Router."""

from contextvars import ContextVar
from functools import wraps
from typing import Any

from litellm.router import Router
from litellm.litellm_core_utils.llm_cost_calc.utils import generic_cost_per_token
from openai import DefaultHttpxClient, OpenAI

from .resources import DeploymentResources


class CompletionResources(DeploymentResources):
    """Share configured destinations and prices with the request ledger."""

    def __init__(self, deployments: list[dict]) -> None:
        super().__init__(deployments, mode="chat")
        self._router: Any = None
        self._clients: dict[str, Any] = {}
        self._usage: ContextVar[list[Any] | None] = ContextVar("planning_usage", default=None)

    def _observe_usage(self, client: OpenAI) -> None:
        create: Any = client.chat.completions.with_raw_response.create

        @wraps(create)
        def observed(*args: Any, **kwargs: Any) -> Any:
            response = create(*args, **kwargs)
            usage = self._usage.get()
            if usage is not None:
                # Read the SDK answer before LiteLLM supplies a zero-usage default.
                usage.append(response.parse().usage)
            return response

        client.chat.completions.with_raw_response.create = observed

    def completion(self, *, model: str, **kwargs: Any) -> Any:
        """Resolve credentials at call time, never while saving a configuration."""
        if self._router is None:
            deployments = self.runtime_deployments()
            for item in deployments:
                params = item["litellm_params"]
                self._clients[item["model_name"]] = OpenAI(
                    api_key=params["api_key"], base_url=params["api_base"],
                    http_client=DefaultHttpxClient(follow_redirects=False),
                    **{key: params[key] for key in ("max_retries", "timeout") if key in params},
                )
                self._observe_usage(self._clients[item["model_name"]])
            self._router = Router(model_list=deployments, num_retries=0, fallbacks=[])
        usage: list[Any] = []
        token = self._usage.set(usage)
        try:
            response = self._router.completion(model=model, client=self._clients[model], **kwargs)
        finally:
            self._usage.reset(token)
        info = self.price(model)
        if usage and usage[-1] is None and (info["input_cost_per_token"] or info["output_cost_per_token"]):
            raise ValueError("completion provider usage unavailable")
        if not hasattr(response, "_completion_cost"):
            if response.usage is None:
                if info["input_cost_per_token"] or info["output_cost_per_token"]:
                    raise ValueError("completion provider usage unavailable")
                response._completion_cost = 0.0
            else:
                response._completion_cost = sum(generic_cost_per_token(
                    model, response.usage, info["litellm_provider"], model_info=info,
                    service_tier=kwargs.get("service_tier"),
                ))
        response._hidden_params["response_cost"] = response._completion_cost
        return response
