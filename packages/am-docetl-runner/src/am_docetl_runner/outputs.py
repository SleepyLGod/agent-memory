"""Keep native output generation and parsing on the same explicit protocol."""

from copy import deepcopy
from collections.abc import Iterator
from functools import wraps
from hashlib import sha256
from inspect import signature
import json
import os
from typing import Any, cast

from docetl.operations.utils.validation import validate_output_types

from .providers import complete_model_metadata, planning_route, validate_mode
from .models import execution_models
from .completions import CompletionResources

_MODE = "am_output_mode"
_SEMANTIC = {"map", "filter", "reduce", "resolve", "equijoin", "topk", "extract", "parallel_map"}


def _validate_content(content: Any, schema: dict) -> dict:
    if not isinstance(content, str):
        raise ValueError("structured answer has no JSON content")
    answer = json.loads(content)
    if not isinstance(answer, dict) or not validate_output_types(answer, schema)[0]:
        raise ValueError("structured answer does not match the output schema")
    return answer


def _validate_answer(response: Any, schema: dict) -> list[dict]:
    if not response.choices:
        raise ValueError("structured answer has no choices")
    return [_validate_content(choice.message.content, schema) for choice in response.choices]


def _semantic_operations(operation: dict) -> Iterator[dict]:
    kind = "map" if operation["type"] == "am_join_rank" else operation["type"].removeprefix("am_")
    if kind in _SEMANTIC:
        yield operation
    if operation.get("type") == "am_rows":
        if operation.get("action") == "cap_matches":
            yield from _semantic_operations(operation["ranking"])
        elif operation.get("action") == "process_window":
            for child in operation["body"]["operations"]:
                yield from _semantic_operations(child)


def inherit_mode(operation: dict, mode: str) -> None:
    """Fill an absent output mode, including declared nested semantic work."""
    if mode not in {"tools", "structured_output"}:
        raise ValueError(f"unsupported DocETL output mode: {mode}")
    for child in _semantic_operations(operation):
        child.setdefault("output", {}).setdefault("mode", mode)


def with_output_mode(config: dict, mode: str) -> dict:
    """Return a serializable plan with defaults, preserving explicit modes."""
    config = deepcopy(config)
    for operation in config["operations"]:
        inherit_mode(operation, mode)
    return config


def validate_output_modes(config: dict) -> None:
    """Check declared execution models before any node makes a request."""
    deployments = config.get("model_deployments", [])
    resources = CompletionResources(deployments) if deployments else None
    for operation in config["operations"]:
        if operation.get("type") == "am_rows" and operation.get("action") == "process_window":
            validate_output_modes({"model_deployments": deployments, **operation["body"]})
            continue
        for child in _semantic_operations(operation):
            mode = child.get("output", {}).get("mode", "tools")
            params = child.get("litellm_completion_kwargs", {})
            for model in execution_models(child, config.get("default_model", "gpt-4o-mini")):
                actual = resources.model(model) if resources and model in resources.models else model
                validate_mode(cast(str, actual), mode, params)


def configure_execution_api(api: Any) -> None:
    """Adapt one runner handle; response-local metadata is safe across threads."""
    if getattr(api, "_am_output_configured", False):
        return
    api._am_output_configured = True
    deployments = api.runner.config.get("model_deployments", [])
    resources = CompletionResources(deployments) if deployments else None
    if resources is not None:
        resources.bind(api)
    original = api._cached_call_llm

    @wraps(original)
    def routed(cache_key: str, model: str, *args: Any, **kwargs: Any) -> Any:
        params = kwargs.get("litellm_completion_kwargs", {})
        mode = kwargs.get("op_config", {}).get("output", {}).get("mode", "tools")
        bound_model = resources is not None and model in resources.models
        validate_mode(resources.model(model) if resources is not None and bound_model else model, mode, params)
        gleaning = kwargs.get("gleaning_config")
        review_model = gleaning.get("model", model) if gleaning else model
        bound_review = resources is not None and review_model in resources.models
        if gleaning:
            complete_model_metadata(resources.model(review_model) if resources is not None and bound_review else review_model)
        if resources is not None:
            identities = {m: resources.identities[m] for m in (model, review_model)
                          if m in resources.models}
            if identities:
                cache_key = sha256((cache_key + json.dumps(identities, sort_keys=True)).encode()).hexdigest()
        if (
            not api.default_lm_api_base
            and not os.getenv("DEEPSEEK_API_BASE")
            and not any(
                params.get(key)
                for key in ("api_base", "api_key", "custom_llm_provider")
            )
        ):
            if not bound_model:
                model = planning_route(model)
            if gleaning and gleaning.get("model") and not bound_review:
                kwargs["gleaning_config"] = {
                    **gleaning,
                    "model": planning_route(gleaning["model"]),
                }
        result = original(cache_key, model, *args, **kwargs)
        # Older cache entries may predate the response-local marker.
        response = getattr(result, "response", None)
        if (
            mode == "structured_output"
            and response is not None
            and hasattr(response, "_hidden_params")
        ):
            response._hidden_params[_MODE] = mode
        return result

    api._cached_call_llm = routed
    native_call = api._call_llm_with_cache
    call_signature = signature(native_call)

    @wraps(native_call)
    def call(*args: Any, **kwargs: Any) -> Any:
        bound = call_signature.bind(*args, **kwargs)
        response = native_call(*args, **kwargs)
        if bound.arguments.get("use_structured_output", False):
            response._hidden_params[_MODE] = "structured_output"
            response._hidden_params["am_output_model"] = bound.arguments["model"]
        return response

    api._call_llm_with_cache = call
    native_track = api._track_token_usage

    @wraps(native_track)
    def track(model: str, response: Any) -> None:
        native_track(model, response)
        if hasattr(response, "_hidden_params"):
            response._hidden_params["am_usage_recorded"] = True
        # The native review loop parses outside parse_llm_response, for every
        # provider. Validate its reserved answer tool after recording usage.
        for choice in getattr(response, "choices", []):
            tools = choice.message.tool_calls or []
            if len(tools) == 1 and tools[0].function.name == "should_refine_answer":
                _validate_content(
                    tools[0].function.arguments,
                    {
                        "should_refine": "bool",
                        "improvements": "string",
                    },
                )

    api._track_token_usage = track
    native_parse = api.parse_llm_response
    parse_signature = signature(native_parse)

    @wraps(native_parse)
    def parse(*args: Any, **kwargs: Any) -> list:
        bound = parse_signature.bind(*args, **kwargs)
        response = bound.arguments["response"]
        mode = getattr(response, "_hidden_params", {}).get(_MODE)
        if mode == "structured_output":
            schema = bound.arguments.get("schema") or {}
            try:
                # Native parsing guesses nested JSON types even for declared strings.
                return _validate_answer(response, schema)
            except ValueError as exc:
                # Gleaning parses a refined answer before tracking its usage.
                # Record that paid response even when it cannot be parsed.
                if (
                    "am_output_model" in response._hidden_params
                    and not response._hidden_params.get("am_usage_recorded")
                ):
                    try:
                        api._track_token_usage(
                            response._hidden_params["am_output_model"], response
                        )
                    except Exception as accounting_error:
                        exc.add_note(
                            f"usage recording also failed: {type(accounting_error).__name__}"
                        )
                raise
        return native_parse(*bound.args, **bound.kwargs)

    api.parse_llm_response = parse
