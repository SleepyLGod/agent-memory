"""Provider wire compatibility, independent of query and operator semantics."""

import os
from threading import Lock
from typing import Any

import litellm
from litellm.llms.custom_llm import CustomLLM
from litellm.types.utils import ChatCompletionMessageToolCall

_PROVIDER = "am_deepseek_planner"
_lock = Lock()
# Missing catalog entries, verified 2026-11-25 against the official model pages:
# https://developers.openai.com/api/docs/models/gpt-6.1-terra
# https://developers.openai.com/api/docs/models/gpt-6.2-sol
_MODEL_METADATA = {
    name: {"litellm_provider": "openai", "mode": "chat",
           "supports_response_schema": True, "max_output_tokens": 128000,
           "max_input_tokens": input_tokens}
    for name, input_tokens in (("gpt-6.1-terra", 1050000), ("gpt-6.2-sol", 922000))
}
_MODEL_METADATA["gpt-6.1-terra"]["supports_tool_choice"] = True


def complete_model_metadata(model: str) -> None:
    """Fill verified catalog omissions without replacing prices or known fields."""
    if not model.startswith("openai/"):
        return
    name = model.removeprefix("openai/").removeprefix("responses/")
    with _lock:
        entry = litellm.model_cost.get(name, {})
        missing = {k: v for k, v in _MODEL_METADATA.get(name, {}).items() if entry.get(k) is None}
        if missing:
            litellm.register_model({name: {**entry, **missing}})


def _forced_tools_available(params: dict) -> bool:
    thinking = params.get("thinking", params.get("extra_body", {}).get("thinking", {}))
    return (
        thinking.get("type") == "disabled" or params.get("reasoning_effort") == "none"
    )


def validate_mode(model: str, mode: str, params: dict) -> None:
    """Reject unsupported formats without changing reasoning or falling back."""
    if mode not in {"tools", "structured_output"}:
        raise ValueError(f"unsupported DocETL output mode: {mode}")
    canonical = model.replace("openai/responses/", "openai/", 1)
    canonical = canonical.replace(f"{_PROVIDER}/", "deepseek/", 1)
    complete_model_metadata(canonical)
    if mode == "structured_output":
        if not litellm.supports_response_schema(
            model=canonical, custom_llm_provider=params.get("custom_llm_provider")
        ):
            raise ValueError(f"structured output capability is unknown for {model}")
    elif canonical == "deepseek/deepseek-flash":
        if not _forced_tools_available(params):
            raise ValueError(
                "DeepSeek thinking cannot use forced output tools; select structured_output"
            )


class _DeepSeekResponses(CustomLLM):
    """Use the official Responses transport, adapting only legacy review tools."""

    def completion(
        self,
        model: str,
        messages: list,
        api_base: str,
        custom_prompt_dict: dict,
        model_response: litellm.ModelResponse,
        print_verbose: Any,
        encoding: Any,
        api_key: Any,
        logging_obj: Any,
        optional_params: dict,
        acompletion: Any = None,
        litellm_params: Any = None,
        logger_fn: Any = None,
        headers: Any = None,
        timeout: Any = None,
        client: Any = None,
    ) -> litellm.ModelResponse:
        params = dict(optional_params)
        review = None
        tools = params.get("tools") or []
        if len(tools) == 1 and tools[0].get("type") == "function":
            function = tools[0]["function"]
            name = function.get("name")
            schema = function.get("parameters", {})
            is_review = (
                name == "should_refine_answer"
                and schema.get("type") == "object"
                and schema.get("properties")
                == {
                    "should_refine": {"type": "boolean"},
                    "improvements": {"type": "string"},
                }
                and set(schema.get("required", [])) == {"should_refine", "improvements"}
            )
            if (
                is_review
                and not _forced_tools_available(params)
                and params.get("tool_choice")
                in (
                    "required",
                    {"type": "function", "function": {"name": name}},
                )
            ):
                if params.get("response_format"):
                    raise ValueError("review tool conflicts with response_format")
                review = function
                params.pop("tools")
                params.pop("tool_choice")
                params.pop("parallel_tool_calls", None)
                params["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": name,
                        "schema": function["parameters"],
                        "strict": True,
                    },
                }
                messages = [
                    *messages,
                    {
                        "role": "system",
                        "content": "Return the review as a JSON object matching the supplied schema. Do not call a tool.",
                    },
                ]
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError("DeepSeek Responses requires DEEPSEEK_API_KEY")
        result = litellm.completion(
            model=f"openai/responses/{model}",
            api_base="https://api.deepseek.com",
            api_key=key,
            messages=messages,
            num_retries=0,
            caching=False,
            timeout=timeout,
            **params,
        )
        if not isinstance(result, litellm.ModelResponse):
            raise TypeError("DeepSeek Responses requires a non-streaming response")
        # The native gleaning loop still consumes a tool envelope. Preserve raw
        # arguments: native parsing must fail on invalid JSON, never repair it.
        if review is not None:
            for choice in result.choices:
                message = choice.message
                content = message.content
                message.tool_calls = [
                    ChatCompletionMessageToolCall(
                        id=f"{result.id}_{choice.index}",
                        type="function",
                        function={
                            "name": review["name"],
                            "arguments": content if isinstance(content, str) else "",
                        },
                    )
                ]
        cost = getattr(result, "_completion_cost", None)
        if cost is None:
            cost = sum(
                litellm.cost_per_token(
                    model=model,
                    custom_llm_provider="deepseek",
                    usage_object=getattr(result, "usage", None),
                )
            )
        result._hidden_params["response_cost"] = cost
        setattr(result, "_completion_cost", cost)
        return result


def planning_route(model: str) -> str:
    """Choose the official DS transport; do not change other providers."""
    if model != "deepseek/deepseek-flash":
        return model
    with _lock:
        for provider in litellm.custom_provider_map:
            if provider["provider"] == _PROVIDER:
                if not isinstance(provider["custom_handler"], _DeepSeekResponses):
                    raise ValueError(f"LiteLLM provider {_PROVIDER} is already in use")
                break
        else:
            litellm.custom_provider_map.append(
                {
                    "provider": _PROVIDER,
                    "custom_handler": _DeepSeekResponses(),
                }
            )
    return f"{_PROVIDER}/deepseek-flash"
