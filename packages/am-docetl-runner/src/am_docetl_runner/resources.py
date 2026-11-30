"""Shared runtime deployment bindings for generation and embedding APIs."""

from copy import deepcopy
import math
import os
from typing import cast

import httpx
import litellm
from litellm.types.router import Deployment
from litellm.types.utils import ModelInfo


class DeploymentResources:
    """Shared LiteLLM deployment identity, environment credentials and API prices."""

    def __init__(self, deployments: list[dict], *, mode: str) -> None:
        self.deployments = deepcopy(deployments)
        self._routes: dict[str, tuple[httpx.URL, str]] = {}
        self._prices: dict[str, ModelInfo] = {}
        for item in self.deployments:
            alias, params = item["model_name"], item["litellm_params"]
            if alias in self._routes:
                raise ValueError("deployment aliases must be unique")
            base = httpx.URL(params.get("api_base", ""))
            if (
                base.scheme not in {"http", "https"}
                or not base.host
                or base.userinfo
                or base.query
                or base.fragment
            ):
                raise ValueError(
                    "api_base must be an explicit service URL without credentials"
                )
            for value in [params.get("api_key"), *params.get("headers", {}).values()]:
                if (
                    not isinstance(value, str)
                    or not value.startswith("os.environ/")
                    or not value[11:]
                ):
                    raise ValueError(
                        "credentials must use environment references"
                    )
            Deployment.model_validate(item)
            model, provider, _, _ = litellm.get_llm_provider(params["model"])
            if provider != "openai":
                raise ValueError(
                    "deployments require the OpenAI-compatible API protocol"
                )
            endpoint = "embeddings" if mode == "embedding" else "chat/completions"
            route = (httpx.URL(str(base).rstrip("/") + "/" + endpoint), model)
            if route in self._routes.values():
                raise ValueError(
                    "route and model must have one unambiguous binding"
                )
            self._routes[alias] = route
            info = deepcopy(item.get("model_info", {}))
            if "input_cost_per_token" not in info and route[0] == httpx.URL(
                "https://api.openai.com/v1/" + endpoint
            ):
                info = {**litellm.model_cost.get(model, {}), **info}
            for key in (["input_cost_per_token"] if mode == "embedding" else
                        ["input_cost_per_token", "output_cost_per_token"]):
                rate = info.get(key)
                if isinstance(rate, bool) or not isinstance(rate, (float, int)) or not math.isfinite(rate) or rate < 0:
                    raise ValueError("API price must be explicit or available in the official catalog")
            self._prices[alias] = cast(
                ModelInfo,
                {
                    **info,
                    "mode": mode,
                    "litellm_provider": provider,
                    **({"output_cost_per_token": 0.0} if mode == "embedding" else {}),
                },
            )

    @property
    def models(self) -> tuple[str, ...]:
        """Return model aliases available to proposal generation."""
        return tuple(self._routes)

    def match(self, url: httpx.URL, model: str) -> str | None:
        """Resolve only an exact user-configured destination and wire model."""
        return next(
            (name for name, route in self._routes.items() if route == (url, model)),
            None,
        )

    def price(self, model: str) -> ModelInfo:
        """Return isolated pricing metadata for one configured alias."""
        return deepcopy(self._prices[model])

    def model(self, alias: str) -> str:
        """Return the provider model for capability and parameter checks."""
        return next(item["litellm_params"]["model"] for item in self.deployments
                    if item["model_name"] == alias)

    def runtime_deployments(self) -> list[dict]:
        """Resolve only explicit environment bindings into an ephemeral copy."""
        deployments = deepcopy(self.deployments)
        for item in deployments:
            params = item["litellm_params"]
            for container, key in [(params, "api_key"), *[(params["headers"], k) for k in params.get("headers", {})]]:
                variable = container[key][11:]
                if not os.environ.get(variable):
                    raise ValueError(f"credential environment variable is unset: {variable}")
                container[key] = os.environ[variable]
        return deployments
