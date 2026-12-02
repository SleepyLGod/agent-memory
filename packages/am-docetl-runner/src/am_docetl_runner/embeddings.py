"""Runtime-only embedding deployments shared by execution and request accounting."""

from collections.abc import Sequence
from hashlib import sha256
import json
from types import MethodType
from typing import Any

from litellm.litellm_core_utils.llm_cost_calc.utils import generic_cost_per_token
from litellm.router import Router
from litellm.types.utils import Usage
from openai import DefaultHttpxClient, OpenAI


from .resources import DeploymentResources


class EmbeddingResources(DeploymentResources):
    """Bind configured embedding services to DocETL's native cache and API."""

    def __init__(self, deployments: list[dict]) -> None:
        super().__init__(deployments, mode="embedding")

    def bind(self, api: Any) -> None:
        """Bind one API instance to native routing, caching and token accounting."""
        deployments = self.runtime_deployments()
        names = {}
        clients = {}
        for saved, item in zip(self.deployments, deployments, strict=True):
            alias = item["model_name"]
            # DocETL's cache otherwise keys only on model and text, not endpoint.
            identity = sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()
            names[alias] = item["model_name"] = f"am_embedding_{identity}"
            params = item["litellm_params"]
            clients[item["model_name"]] = OpenAI(
                api_key=params["api_key"],
                base_url=params["api_base"],
                http_client=DefaultHttpxClient(follow_redirects=False),
                _strict_response_validation=self.price(alias)["input_cost_per_token"]
                != 0,
                **{
                    key: params[key]
                    for key in ("max_retries", "timeout")
                    if key in params
                },
            )
        router = Router(model_list=deployments, num_retries=0, fallbacks=[])
        native = router.embedding
        aliases = {value: key for key, value in names.items()}

        def embedding(*, model: str, input: list[str], **kwargs: Any) -> Any:
            # Only this deployment's address may override the provider default.
            kwargs.pop("api_base", None)
            response: Any = native(
                model=model, input=input, client=clients[model], **kwargs
            )
            alias = aliases[model]
            info = self.price(alias)
            if not hasattr(response, "_completion_cost"):
                usage = getattr(response, "usage", None)
                tokens = getattr(usage, "prompt_tokens", None)
                if type(tokens) is not int or tokens < 0:
                    if info["input_cost_per_token"] != 0:
                        raise ValueError("embedding provider usage unavailable")
                    response._completion_cost = 0.0
                else:
                    response._completion_cost = sum(
                        generic_cost_per_token(
                            alias,
                            Usage(
                                prompt_tokens=tokens,
                                completion_tokens=0,
                                total_tokens=tokens,
                            ),
                            info["litellm_provider"],
                            model_info=info,
                        )
                    )
            response._hidden_params["am_embedding_resource"] = alias
            response._hidden_params["am_embedding_price"] = info
            return response

        setattr(router, "embedding", embedding)
        api.embedding_router = router
        api._am_embedding_names = names
        api._am_native_gen_embedding = type(api).gen_embedding
        rebind_embedding_api(api)


def _gen_embedding(api: Any, model: str, input: list[str]) -> Any:
    allowed = getattr(api, "_am_allowed_embeddings", None)
    if allowed is not None and model not in allowed:
        raise ValueError(f"embedding model {model!r} is not configured")
    names = getattr(api, "_am_embedding_names", None)
    if names:
        if model not in names:
            raise ValueError(f"embedding model has no runtime binding: {model}")
        model = names[model]
    return api._am_native_gen_embedding(api, model, input)


def rebind_embedding_api(api: Any, *, models: Sequence[str] | None = None) -> None:
    """Keep copied API handles' embedding calls attached to their own audit hook."""
    if models is not None:
        api._am_allowed_embeddings = tuple(models)
        api._am_native_gen_embedding = type(api).gen_embedding
    if hasattr(api, "_am_native_gen_embedding"):
        api.gen_embedding = MethodType(_gen_embedding, api)


def configure_embeddings(api: Any) -> None:
    """Leave the default path untouched unless deployments were supplied."""
    deployments = api.runner.config.get("embedding_model_list")
    if deployments:
        EmbeddingResources(deployments).bind(api)
