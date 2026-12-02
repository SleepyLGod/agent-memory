"""Provider parameter validation and scoped options for native MOAR calls."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
import json
import sys
from threading import Lock
from typing import Any
from unittest.mock import patch

import litellm
from litellm.types.llms.openai import ChatCompletionRequest
from litellm.utils import get_optional_params
from pydantic import TypeAdapter, ValidationError

# DocETL owns the answer protocol; authentication and routing are not proposals.
_OWNED = {"extra_headers", "response_format", "tools", "tool_choice", "functions",
          "function_call", "parallel_tool_calls", "stream", "stream_options"}
_CALL_OPTIONS = {"timeout", "num_retries", "max_retries", "caching"}
_options: ContextVar[Mapping[str, Any]] = ContextVar("moar_planning_options", default={})
_in_call: ContextVar[bool] = ContextVar("moar_planning_call_active", default=False)
_resources: ContextVar[Any] = ContextVar("moar_planning_resources", default=None)
_request = TypeAdapter(ChatCompletionRequest)
_lock = Lock()
_users = 0
_patches: ExitStack | None = None


def validate_parameters(model: str, params: Mapping[str, Any], *,
                        model_deployments: Sequence[Mapping[str, Any]] = ()) -> None:
    """Accept provider generation options without credentials or protocol overrides."""
    if not params:
        return
    model = next((item["litellm_params"]["model"] for item in model_deployments
                  if item["model_name"] == model), model)
    params = deepcopy(dict(params))
    canonical = model.replace("openai/responses/", "openai/", 1)
    canonical = canonical.replace("am_deepseek_planner/", "deepseek/", 1)
    name, provider, _, _ = litellm.get_llm_provider(canonical)
    supported = set(litellm.get_supported_openai_params(name, provider) or [])
    rejected = set(params) - ((supported | _CALL_OPTIONS) - _OWNED)
    if rejected:
        raise ValueError(f"unsupported or protected model parameter(s): {', '.join(sorted(rejected))}")
    try:
        json.dumps(params, allow_nan=False)
        _request.validate_python({"model": name, "messages": [],
                                  **{k: v for k, v in params.items() if v is not None}}, strict=True)
    except ValidationError as exc:
        fields = sorted({str(error["loc"][0]) for error in exc.errors(include_input=False)})
        raise ValueError(f"invalid model parameter(s): {', '.join(fields)}") from None
    except (TypeError, ValueError):
        raise ValueError(f"model parameters must be finite JSON values: {', '.join(params)}") from None
    # Unknown kwargs can otherwise bypass LiteLLM's normal parameter validation.
    # The provider supplies the accepted names, and its mapper checks values.
    generation = {k: v for k, v in params.items() if k not in _CALL_OPTIONS}
    mapped = get_optional_params(model=name, custom_llm_provider=provider,
                                 drop_params=False, **generation)
    # DocETL enables LiteLLM's global drop_params. Do not change that global or
    # trust it: a supplied value must survive the provider's parameter mapping.
    for key, value in generation.items():
        if value is not None and mapped == get_optional_params(
            model=name, custom_llm_provider=provider, drop_params=False,
            **{k: v for k, v in generation.items() if k != key},
        ):
            raise ValueError(f"provider would silently drop model parameter {key!r}")


def _configured(call: Any) -> Any:
    @wraps(call)
    def complete(*args: Any, **kwargs: Any) -> Any:
        if _in_call.get():
            return call(*args, **kwargs)
        token = _in_call.set(True)
        try:
            options = {**kwargs, **deepcopy(dict(_options.get()))}
            resources = _resources.get()
            if resources is not None and options.get("model") in resources.models:
                return resources.completion(*args, **options)
            return call(*args, **options)
        finally:
            _in_call.reset(token)
    return complete


@contextmanager
def planning_calls(params: Mapping[str, Any], resources: Any = None) -> Iterator[None]:
    """Supply instance options to native MOAR, whose calls lack a kwargs hook.

    Temporary wrappers are shared while scopes overlap, but options are local
    to each calling context. Other threads and business calls keep their args.
    """
    global _users, _patches
    if not params and resources is None:
        yield
        return
    with _lock:
        if _users == 0:
            stack = ExitStack()
            try:
                for module in tuple(sys.modules.values()):
                    name = getattr(module, "__name__", "")
                    if name.startswith(("docetl.moar.", "docetl.reasoning_optimizer.")):
                        call = getattr(module, "completion", None)
                        if callable(call):
                            stack.enter_context(patch.object(module, "completion", _configured(call)))
                stack.enter_context(patch.object(litellm, "completion", _configured(litellm.completion)))
            except BaseException:
                stack.close()
                raise
            _patches = stack
        _users += 1
    token = _options.set(deepcopy(dict(params)))
    resource_token = _resources.set(resources)
    try:
        yield
    finally:
        _options.reset(token)
        _resources.reset(resource_token)
        with _lock:
            _users -= 1
            if _users == 0 and _patches is not None:
                _patches.close()
                _patches = None
