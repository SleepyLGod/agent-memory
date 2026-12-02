"""Native requests and strict parsing share one response-local output contract."""

from copy import deepcopy
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

pytest.importorskip("am_docetl_runner")

from am_docetl_runner import AdaptedDSLRunner
from am_docetl_runner.outputs import with_output_mode
from agent_memory.adapters.docetl.moar_graph import CandidateGraph
from agent_memory.adapters.docetl.reserved import INDEX_KEY
from moar_test_support import graph


@pytest.mark.parametrize("answer", ["answer", '{"rows":[]}', '[1,"007",null]'])
def test_adapter_settings_reach_direct_and_exported_calls(monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
    import pandas as pd

    from agent_memory import Log, Memory, compile
    from agent_memory.adapters.docetl.adapter import DocetlAdapter
    from agent_memory.adapters.docetl.context import DocetlExecutionConfig
    from agent_memory.adapters.docetl.pricing import register_prices

    class Notes(Memory):
        log = Log({"text": "string"})
        notes = log.sem_map(instruction="Summarize {text}", output_cols=["summary"])

    register_prices()
    sent = []

    def send(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        sent.append(json.loads(request.content))
        assert str(request.url) == "https://api.deepseek.com/responses"
        assert sent[-1]["text"]["format"]["type"] == "json_schema"
        return httpx.Response(200, request=request, json={
            "id": "resp_direct", "object": "response", "created_at": 1,
            "status": "completed", "model": "deepseek-flash",
            "output": [{"id": "msg_direct", "type": "message", "role": "assistant",
                        "status": "completed", "content": [{"type": "output_text",
                        "text": json.dumps({"summary": answer}), "annotations": []}]}],
            "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20},
        })

    monkeypatch.setattr(httpx.Client, "send", send)
    deployment = [{"model_name": "openai/text-embedding-3-small", "litellm_params": {
        "model": "openai/text-embedding-3-small", "api_base": "https://api.openai.com/v1",
        "api_key": "os.environ/OPENAI_API_KEY",
    }}]
    adapter = DocetlAdapter(model="deepseek/deepseek-flash", config=DocetlExecutionConfig(
        output_mode="structured_output", embedding_model_list=deployment,
    ))
    assert compile(Notes, adapter=adapter) is adapter
    query = Notes.notes.expr
    direct = adapter.execute(query, {"log": pd.DataFrame({"text": ["business"]}, index=[7])})
    assert direct["summary"].tolist() == [answer]
    assert list(direct.index) == [7]
    cfg = adapter.export_pipeline(query)
    assert cfg["embedding_model_list"] == deployment
    assert adapter._context.handle.config["embedding_model_list"] == deployment
    for value in cfg["datasets"].values():
        value["path"] = [{"text": "business"}]
    rows, _ = AdaptedDSLRunner(cfg).run()
    assert rows[0]["summary"] == answer
    assert len(sent) == 2
    assert adapter._context.with_op_defaults({
        "type": "map", "output": {"mode": "tools"},
    })["output"]["mode"] == "tools"


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "gpt-offline")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-offline")
    monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
    monkeypatch.setattr(
        "docetl.operations.utils.api.cache", nullcontext(Mock(get=lambda _: None))
    )


def operation(kind: str) -> tuple[dict, dict]:
    spec = {"name": "task", "type": kind, "prompt": "Read {{ input.text }}"}
    answer = {"summary": "answer"}
    if kind == "am_filter":
        answer = {"keep": False}
    elif kind == "reduce":
        spec.update(reduce_key=["g"], prompt="Summarize {{ inputs }}")
    elif kind == "am_equijoin":
        spec.pop("prompt")
        spec.update(
            comparison_prompt="Match {{ left.text }} and {{ right.text }}?",
            blocking_conditions=["True"],
        )
        answer = {"is_match": False}
    elif kind == "am_extract":
        spec.update(document_keys=["text"], extraction_key_suffix="_excerpt")
        answer = {"line_ranges": []}
    elif kind == "am_parallel_map":
        spec.pop("prompt")
        spec["prompts"] = [
            {"prompt": "Read {{ input.text }}", "output_keys": ["summary"]}
        ]
    elif kind == "am_topk":
        spec.pop("prompt")
        spec.update(method="llm_compare", query="Rank text", keys=["text"], k=3)
        answer = {"top_picks": [2, 1, 0]}
    schema = {
        k: "bool"
        if isinstance(v, bool)
        else "list[int]"
        if isinstance(v, list)
        else "string"
        for k, v in answer.items()
    }
    if kind == "am_extract":
        schema = {"text_excerpt": "string"}
    spec["output"] = {"schema": schema}
    return spec, answer


@pytest.mark.parametrize("route", ["ds", "gpt", "custom", "terra", "luna"])
@pytest.mark.parametrize(
    "kind",
    [
        "am_map",
        "am_filter",
        "reduce",
        "am_equijoin",
        "am_extract",
        "am_parallel_map",
        "am_topk",
    ],
)
def test_native_operator_http_contract(
    monkeypatch: pytest.MonkeyPatch, route: str, kind: str
) -> None:
    import litellm
    from agent_memory.adapters.docetl.pricing import CostAudit, register_prices

    cfg = graph()
    spec, answer = operation(kind)
    register_prices()
    cfg["default_model"] = {
        "ds": "deepseek/deepseek-flash",
        "gpt": "openai/gpt-4o-mini",
        "custom": "openai/gpt-4o-mini",
        "terra": "openai/responses/gpt-6.1-terra",
        "luna": "openai/responses/gpt-6-luna",
    }[route]
    spec["model"] = cfg["default_model"]
    spec["litellm_completion_kwargs"] = {"max_tokens": 128, "num_retries": 0}
    if route == "custom":
        spec["litellm_completion_kwargs"].update(
            api_base="https://custom.invalid/v1", api_key="custom-key"
        )
    cfg["operations"] = [spec]
    rows = [
        {INDEX_KEY: i, "text": f"business-{i}", "g": "A"}
        for i in range(3 if kind == "am_topk" else 1)
    ]
    cfg["datasets"]["raw"]["path"] = rows
    step = {"name": "final", "input": "raw", "operations": ["task"]}
    if kind == "am_equijoin":
        cfg["datasets"]["raw"]["path"] = [{"left_id": 0, "text": "business-left"}]
        cfg["datasets"]["right"] = {
            "type": "memory",
            "path": [{"right_id": 0, "text": "business-right"}],
        }
        step.pop("input")
        step["inputs"] = {"left": "raw", "right": "right"}
    cfg["pipeline"]["steps"] = [step]
    cfg = with_output_mode(cfg, "structured_output")
    requests = []

    def send(
        client: httpx.Client, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        assert not payload.get("tools") and not payload.get("tool_choice")
        if route in {"ds", "terra", "luna"}:
            assert str(request.url) == (
                "https://api.deepseek.com/responses"
                if route == "ds"
                else "https://api.openai.com/v1/responses"
            )
            assert request.headers["authorization"] == (
                "Bearer ds-offline" if route == "ds" else "Bearer gpt-offline"
            )
            fmt = payload["text"]["format"]
            assert "JSON object" in payload["instructions"]
            assert "send_output" not in payload["instructions"]
            body = {
                "id": "resp_test",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": cfg["default_model"].rsplit("/", 1)[-1],
                "output": [
                    {
                        "id": "msg_test",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(answer),
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20},
            }
        else:
            assert str(request.url) == (
                "https://custom.invalid/v1/chat/completions"
                if route == "custom"
                else "https://api.openai.com/v1/chat/completions"
            )
            assert request.headers["authorization"] == (
                "Bearer custom-key" if route == "custom" else "Bearer gpt-offline"
            )
            fmt = payload["response_format"]["json_schema"]
            assert "JSON object" in payload["messages"][0]["content"]
            assert "send_output" not in payload["messages"][0]["content"]
            body = {
                "id": "chat_test",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(answer)},
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 10,
                    "total_tokens": 20,
                },
            }
        assert set(fmt["schema"]["properties"]) == set(answer)
        assert "business-" in request.content.decode()
        return httpx.Response(200, request=request, json=body)

    monkeypatch.setattr(httpx.Client, "send", send)

    # TopK's vector pre-order stays native; no embedding endpoint is contacted.
    def embedding(*, input: list[str], **kwargs: object) -> object:
        result = litellm.EmbeddingResponse(
            model="text-embedding-3-small",
            data=[
                {"index": i, "object": "embedding", "embedding": [1.0, 0.0]}
                for i in range(len(input))
            ],
            usage={"prompt_tokens": 1, "total_tokens": 1},
        )
        result._completion_cost = 0.001
        return result

    monkeypatch.setattr("docetl.operations.utils.api.embedding", embedding)
    runner = AdaptedDSLRunner(json.loads(json.dumps(cfg)))
    audit = CostAudit(runner._native.api)
    result, _ = runner.run()
    assert len(requests) == 1
    assert audit.complete and audit.known_cost > 0
    if kind in {"am_filter", "am_equijoin"}:
        assert result == []
    elif kind == "am_topk":
        assert [r[INDEX_KEY] for r in result] == [2, 1, 0]
    elif kind == "am_extract":
        assert result[0]["text_excerpt"] == ""
    else:
        assert result[0]["summary"] == "answer"


def test_mode_is_response_local(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    from am_docetl_runner.outputs import configure_execution_api

    def native_call(model: str, *, use_structured_output: bool = False) -> object:
        return litellm.ModelResponse(choices=[{"message": {"content": '{"ok":false}'}}])

    seen = []

    def native_parse(
        response: object, schema: dict, use_structured_output: bool = False
    ) -> list:
        seen.append(use_structured_output)
        return []

    api = SimpleNamespace(
        runner=SimpleNamespace(config={}),
        _cached_call_llm=Mock(),
        _call_llm_with_cache=native_call,
        parse_llm_response=native_parse,
        _track_token_usage=Mock(),
    )
    configure_execution_api(api)
    structured = api._call_llm_with_cache(
        "openai/gpt-4o-mini", use_structured_output=True
    )
    tools = api._call_llm_with_cache("openai/gpt-4o-mini")
    api.parse_llm_response(tools, {"ok": "bool"})
    assert api.parse_llm_response(structured, {"ok": "bool"}) == [{"ok": False}]
    assert seen == [False]


@pytest.mark.parametrize("content", ["", "not-json", "{}", '{"ok":"false"}', "null"])
def test_raw_answer_cannot_be_defaulted(content: str) -> None:
    import litellm
    from am_docetl_runner.outputs import configure_execution_api

    response = litellm.ModelResponse(choices=[{"message": {"content": content}}])

    def native_call(model: str, *, use_structured_output: bool = False) -> object:
        return response

    def native_parse(
        response: object, schema: dict, use_structured_output: bool = False
    ) -> list:
        pytest.fail("invalid raw answer reached the default-filling parser")

    api = SimpleNamespace(
        runner=SimpleNamespace(config={}),
        _cached_call_llm=Mock(),
        _call_llm_with_cache=native_call,
        parse_llm_response=native_parse,
        _track_token_usage=Mock(),
    )
    configure_execution_api(api)
    result = api._call_llm_with_cache("openai/gpt-4o-mini", use_structured_output=True)
    with pytest.raises(ValueError):
        api.parse_llm_response(result, {"ok": "bool"})
    api._track_token_usage.__wrapped__.assert_called_once()


def test_rewrites_inherit_terminal_mode() -> None:
    cfg = graph()
    cfg["operations"] = [
        {
            "name": name,
            "type": "map",
            "prompt": "Read {{ input.x }}",
            "output": {"schema": {name: "string"}},
        }
        for name in ("a", "b")
    ]
    cfg = with_output_mode(cfg, "structured_output")
    original = deepcopy(cfg)
    split = [
        {
            "name": "prepare",
            "type": "map",
            "prompt": "Prepare {{ input.x }}",
            "output": {"schema": {"a": "string"}},
        },
        {**deepcopy(cfg["operations"][0]), "name": "finish"},
    ]
    split[1]["output"].pop("mode")
    changed = CandidateGraph(cfg).replace(["a"], [*split, cfg["operations"][1]])
    assert all(
        op["output"]["mode"] == "structured_output" for op in changed["operations"]
    )
    final = {
        "name": "fused",
        "type": "map",
        "prompt": "Read {{ input.x }}",
        "output": {"schema": {"a": "string", "b": "string"}},
    }
    fused = CandidateGraph(changed).replace(["prepare", "finish", "b"], [final])
    assert fused["operations"][0]["output"]["mode"] == "structured_output"
    assert cfg == original
    final["output"]["mode"] = "tools"
    assert (
        CandidateGraph(cfg).replace(["a", "b"], [final])["operations"][0]["output"][
            "mode"
        ]
        == "tools"
    )


def test_nested_modes_and_capabilities() -> None:
    from am_docetl_runner.providers import validate_mode

    cfg = {
        "operations": [
            {"type": "am_rows", "action": "cap_matches", "ranking": {"type": "map"}},
            {
                "type": "am_rows",
                "action": "process_window",
                "body": {
                    "operations": [{"type": "reduce", "output": {"mode": "tools"}}]
                },
            },
        ]
    }
    updated = with_output_mode(cfg, "structured_output")
    assert updated["operations"][0]["ranking"]["output"]["mode"] == "structured_output"
    assert (
        updated["operations"][1]["body"]["operations"][0]["output"]["mode"] == "tools"
    )
    assert "output" not in cfg["operations"][0]["ranking"]
    with pytest.raises(ValueError, match="unknown"):
        validate_mode("openai/unknown", "structured_output", {})
    with pytest.raises(ValueError, match="forced"):
        validate_mode("deepseek/deepseek-flash", "tools", {})
    validate_mode("deepseek/deepseek-flash", "structured_output", {})
    validate_mode("openai/responses/gpt-6-luna", "structured_output", {})


@pytest.mark.parametrize("review", [False, "false"])
def test_native_gpt_review_is_not_converted(
    monkeypatch: pytest.MonkeyPatch, review: object
) -> None:
    from agent_memory.adapters.docetl.pricing import CostAudit

    cfg = graph()
    spec, _ = operation("reduce")
    spec.update(
        model="openai/gpt-4o-mini",
        gleaning={"num_rounds": 1, "validation_prompt": "Check completeness"},
    )
    cfg["operations"] = [spec]
    cfg["datasets"]["raw"]["path"] = [{"g": "A", "text": "business-text"}]
    cfg["pipeline"]["steps"] = [
        {"name": "last", "input": "raw", "operations": ["task"]}
    ]
    requests = []

    def send(
        client: httpx.Client, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        message = {"role": "assistant", "content": '{"summary":"answer"}'}
        if len(requests) == 1:
            assert not payload.get("tools")
            assert payload["response_format"]["type"] == "json_schema"
        else:
            assert len(requests) == 2
            assert payload["tool_choice"] == "required"
            assert payload["tools"][0]["function"]["name"] == "should_refine_answer"
            assert "additionalProperties" not in payload["tools"][0]["function"]
            assert payload["tools"][0]["function"]["parameters"]["additionalProperties"] is False
            assert "response_format" not in payload
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "review",
                        "type": "function",
                        "function": {
                            "name": "should_refine_answer",
                            "arguments": json.dumps(
                                {"should_refine": review, "improvements": ""}
                            ),
                        },
                    }
                ],
            }
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 10,
                    "total_tokens": 20,
                },
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    runner = AdaptedDSLRunner(with_output_mode(cfg, "structured_output"))
    audit = CostAudit(runner._native.api)
    if review is False:
        assert runner.run()[0] == [
            {"g": "A", "summary": "answer", "_counts_prereduce_task": 1}
        ]
        audit.verify(runner.total_cost)
    else:
        with pytest.raises(ValueError, match="schema"):
            runner.run()
    assert len(requests) == len(audit.records) == 2
    assert audit.complete and audit.known_cost > 0


@pytest.mark.parametrize("review", [False, True, None])
def test_responses_gleaning_preserves_required_tool_choice(
    monkeypatch: pytest.MonkeyPatch, review: bool | None
) -> None:
    import litellm
    from agent_memory.adapters.docetl.pricing import CostAudit, register_prices

    register_prices()
    reviewer = "gpt-6.1-terra"
    # Model catalogs may be refreshed independently of the installed package.
    monkeypatch.setitem(litellm.model_cost, reviewer, {
        k: v for k, v in litellm.model_cost.get(reviewer, {}).items()
        if k != "supports_tool_choice"
    })
    cfg = graph()
    spec, _ = operation("am_map")
    spec.update(model="openai/responses/gpt-6-luna", gleaning={
        "model": f"openai/responses/{reviewer}", "num_rounds": 1,
        "validation_prompt": "Check completeness",
    })
    cfg["operations"] = [spec]
    cfg["datasets"]["raw"]["path"] = [{"text": "business-text"}]
    cfg["pipeline"]["steps"] = [{"name": "last", "input": "raw", "operations": ["task"]}]
    requests = []

    def send(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        assert str(request.url) == "https://api.openai.com/v1/responses"
        assert len(requests) <= (3 if review is True else 2)
        if len(requests) == 2:
            assert payload["model"] == reviewer
            assert payload["tool_choice"] == "required"
            assert payload["tools"][0]["name"] == "should_refine_answer"
            assert payload["tools"][0]["parameters"]["required"] == ["should_refine", "improvements"]
            assert "text" not in payload
            output = [{
                "id": "msg_review", "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "annotations": [], "text": "The answer looks complete."}],
            }] if review is None else [{
                "id": "fc_review", "type": "function_call", "status": "completed",
                "call_id": "review", "name": "should_refine_answer",
                "arguments": json.dumps({"should_refine": review, "improvements": "Keep all facts"}),
            }]
        else:
            assert payload["model"] == "gpt-6-luna"
            assert not payload.get("tools")
            assert payload["text"]["format"]["type"] == "json_schema"
            output = [{"id": "msg_answer", "type": "message", "role": "assistant", "status": "completed",
                       "content": [{"type": "output_text", "annotations": [],
                                    "text": json.dumps({"summary": "revised" if len(requests) == 3 else "answer"})}]}]
        return httpx.Response(200, request=request, json={
            "id": "resp_test", "object": "response", "created_at": 1,
            "status": "completed", "model": payload["model"], "output": output,
            "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20},
        })

    monkeypatch.setattr(httpx.Client, "send", send)
    runner = AdaptedDSLRunner(with_output_mode(cfg, "structured_output"))
    audit = CostAudit(runner._native.api)
    if review is None:
        with pytest.raises(ValueError, match="gleaning response has no tool call"):
            runner.run()
    else:
        assert runner.run()[0] == [{"text": "business-text", "summary": "revised" if review else "answer"}]
        audit.verify(runner.total_cost)
    assert len(requests) == len(audit.records) == (3 if review is True else 2)
    assert audit.complete and audit.known_cost > 0


@pytest.mark.parametrize("kind", ["am_map", "am_parallel_map"])
def test_incompatible_model_fails_before_empty_execution(kind: str) -> None:
    cfg = graph()
    spec, _ = operation(kind)
    spec["model"] = "openai/gpt-4o-mini"
    if kind == "am_parallel_map":
        spec["prompts"][0]["model"] = "openai/unknown-output-support"
    else:
        spec["model"] = "openai/unknown-output-support"
    cfg["operations"] = [spec]
    cfg["datasets"]["raw"]["path"] = []
    cfg["pipeline"]["steps"] = [
        {"name": "last", "input": "raw", "operations": ["task"]}
    ]
    with pytest.raises(ValueError, match="capability is unknown"):
        AdaptedDSLRunner(with_output_mode(cfg, "structured_output"))


@pytest.mark.parametrize("external", [False, True])
def test_wire_shim_leaves_supported_and_external_tools_alone(
    monkeypatch: pytest.MonkeyPatch, external: bool
) -> None:
    import litellm
    from am_docetl_runner.providers import _DeepSeekResponses

    function = {
        "name": "send_email" if external else "should_refine_answer",
        "parameters": {
            "type": "object",
            "properties": {
                "should_refine": {"type": "boolean"},
                "improvements": {"type": "string"},
            },
            "required": ["should_refine", "improvements"],
        },
    }
    params = {
        "tools": [{"type": "function", "function": function}],
        "tool_choice": "required",
    }
    if not external:
        params["reasoning_effort"] = "none"
    messages = [{"role": "user", "content": "Unchanged task"}]
    response = litellm.ModelResponse(choices=[{"message": {"content": "unchanged"}}])
    response._completion_cost = 0.125
    completion = Mock(return_value=response)
    monkeypatch.setattr(litellm, "completion", completion)
    result = _DeepSeekResponses().completion(
        model="deepseek-flash",
        messages=messages,
        api_base=None,
        custom_prompt_dict={},
        model_response=None,
        print_verbose=None,
        encoding=None,
        api_key=None,
        logging_obj=None,
        optional_params=params,
    )
    assert completion.call_args.kwargs["tools"] == params["tools"]
    assert completion.call_args.kwargs["tool_choice"] == "required"
    assert "response_format" not in completion.call_args.kwargs
    assert completion.call_args.kwargs["messages"] == messages
    assert result is response and result.choices[0].message.tool_calls is None


def test_verified_catalog_supplements_preserve_existing_metadata(monkeypatch) -> None:
    import litellm
    from am_docetl_runner.providers import validate_mode

    for model in ("gpt-6.2-sol", "gpt-6.1-terra"):
        monkeypatch.setitem(litellm.model_cost, model, {"input_cost_per_token": 0.123})
        validate_mode(f"openai/responses/{model}", "structured_output", {})
        entry = litellm.model_cost[model]
        assert entry["supports_response_schema"] is True
        assert entry["max_output_tokens"] == 128000
        assert entry["input_cost_per_token"] == 0.123
        monkeypatch.setitem(litellm.model_cost, model, {**entry, "max_output_tokens": 64000})
        validate_mode(f"openai/responses/{model}", "structured_output", {})
        assert litellm.model_cost[model]["max_output_tokens"] == 64000
