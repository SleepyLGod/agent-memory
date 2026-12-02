"""Check the planner's HTTP contract without contacting a provider."""

from datetime import UTC, datetime
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest


# Exact non-JSON content retained from the D2:5 failure diagnostic (2026-11-24).
D25_INVALID_ANSWER = """

<｜｜DSML｜｜ calls>
<｜｜DSML｜｜ invoke name="send_output">
<｜｜DSML｜｜ parameter name="name" string="true">Melanie self-care and family routine</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="description" string="true">Melanie protects daily me-time (running, reading, violin) to recharge and stay present for her family.</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="type" string="true">user</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="body" string="true">Melanie carves out me-time every day — running, reading, or playing her violin — which she says refreshes her and helps her stay present for her family. (First described 2023-05-25.)

**How to apply:** Respect her need for balance between personal recharge and family responsibilities; offer suggestions that fit around this daily routine rather than competing with it.</｜｜DSML｜｜ parameter>
</｜｜DSML｜｜ invoke>
</｜｜DSML｜｜ calls>"""


@pytest.mark.parametrize(
    "expand", [True, False], ids=["select-rewrite", "select-model"]
)
def test_deepseek_planning_schema(
    monkeypatch: pytest.MonkeyPatch, expand: bool
) -> None:
    litellm = pytest.importorskip("litellm")
    pytest.importorskip("docetl")
    from docetl.moar.search_utils import ExpandResponseFormat
    from docetl.reasoning_optimizer.instantiate_schemas import (
        ChangeModelInstantiateSchema,
    )

    from am_docetl_runner.providers import planning_route

    schema = ExpandResponseFormat if expand else ChangeModelInstantiateSchema
    answer = (
        {"directive": "change", "operators": ["summary"]}
        if expand
        else {"model": "alt"}
    )
    requests = []
    # Monday 02:00 UTC is outside Flash's off-peak billing windows.
    monkeypatch.setattr(
        "litellm.litellm_core_utils.llm_cost_calc.utils.current_billing_time",
        lambda: datetime(2026, 11, 23, 2, tzinfo=UTC),
    )
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-provider")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test-only")
    monkeypatch.setattr(
        litellm, "custom_provider_map", list(litellm.custom_provider_map)
    )

    def send(
        client: httpx.Client, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "deepseek-flash",
                "output": [
                    {
                        "id": "msg_1",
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
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    assert planning_route("openai/gpt-6-luna") == "openai/gpt-6-luna"
    result = litellm.completion(
        model=planning_route("deepseek/deepseek-flash"),
        messages=[{"role": "user", "content": "Plan"}],
        response_format=schema,
    )
    (request,) = requests
    assert str(request.url) == "https://api.deepseek.com/responses"
    assert request.headers["authorization"] == "Bearer ds-test-only"
    payload = json.loads(request.content)
    assert payload["model"] == "deepseek-flash"
    fmt = payload["text"]["format"]
    assert (fmt["type"], fmt["strict"], fmt["name"]) == (
        "json_schema",
        True,
        schema.__name__,
    )
    assert set(fmt["schema"]["properties"]) == set(answer)
    assert fmt["schema"]["additionalProperties"] is False
    assert json.loads(result.choices[0].message.content) == answer
    price = litellm.model_cost["deepseek/deepseek-flash"]
    assert result._hidden_params["response_cost"] == pytest.approx(
        100 * price["input_cost_per_token"] + 20 * price["output_cost_per_token"]
    )


@pytest.mark.parametrize(
    ("glean", "answer_kind"),
    [
        (False, "valid"),
        (True, "valid"),
        (False, "bad-json"),
        (False, "missing"),
        (False, "dsml"),
        (True, "bad-review"),
        (True, "bad-refinement"),
    ],
)
def test_native_reduce_uses_responses_without_changing_plan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    glean: bool,
    answer_kind: str,
) -> None:
    import yaml
    from am_docetl_runner.outputs import with_output_mode
    from agent_memory import Log
    from agent_memory.adapters.docetl.adapter import DocetlAdapter
    from agent_memory.adapters.docetl.context import DocetlExecutionConfig
    from agent_memory.adapters.docetl.moar import AdaptedCandidate

    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test-only")
    monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
    requests = []

    def send(
        client: httpx.Client, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        assert not payload.get("tools")
        assert not payload.get("tool_choice")
        tool_name = payload["text"]["format"]["name"]
        answer = (
            {"summary": "A and B"}
            if tool_name == "structured_output"
            else {"should_refine": False, "improvements": ""}
        )
        if answer_kind == "bad-refinement" and tool_name == "should_refine_answer":
            answer = {"should_refine": True, "improvements": "Add detail"}
        content = (
            D25_INVALID_ANSWER
            if answer_kind == "dsml"
            else "not-json"
            if answer_kind == "bad-refinement" and len(requests) == 3
            else '{"should_refine": "false", "improvements": ""}'
            if answer_kind == "bad-review" and tool_name == "should_refine_answer"
            else "not-json"
            if answer_kind == "bad-json"
            else "{}"
            if answer_kind == "missing"
            else json.dumps(answer)
        )
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "deepseek-flash",
                "output": [
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": content,
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    q = (
        Log({"text": "string"})
        .sem_agg(instruction="Summarize", input_cols=["text"], output_cols=["summary"])
        .expr
    )
    cfg = DocetlAdapter(
        model="deepseek/deepseek-flash",
        config=DocetlExecutionConfig(
            lm_api_base=None,
            litellm_completion_kwargs={"max_tokens": 128, "temperature": 0.2},
        ),
    ).export_pipeline(q)
    cfg = with_output_mode(cfg, "structured_output")
    for table in cfg["datasets"].values():
        table["path"] = [{"text": "A"}, {"text": "B"}]
    for op in cfg["operations"]:
        op["num_retries_on_validate_failure"] = 0
    if glean:
        next(op for op in cfg["operations"] if op["type"] == "reduce")["gleaning"] = {
            "num_rounds": 1,
            "validation_prompt": "Check completeness.",
            "model": "deepseek/deepseek-flash",
        }
    cfg["pipeline"]["output"]["path"] = str(tmp_path / "answer.json")
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(cfg))
    node = AdaptedCandidate(str(path))
    before = deepcopy(node.parsed_yaml)
    if answer_kind == "valid":
        assert node.execute_plan(max_threads=1) > 0
        assert json.loads(Path(node.result_path).read_text()) == [
            {"summary": "A and B"}
        ]
    else:
        with pytest.raises(Exception):
            node.execute_plan(max_threads=1)
        assert node.cost == -1
        assert node.execution_spend > 0
        if answer_kind == "bad-refinement":
            audit = json.loads(
                Path(node.result_path).with_suffix(".cost.json").read_text()
            )
            assert len(audit["calls"]) == 3
            assert audit["cost_complete"]
        assert not (tmp_path / "answer.json").exists()
    assert node.parsed_yaml == before
    assert len(requests) == (
        3 if answer_kind == "bad-refinement" else 2 if glean else 1
    )
    assert all(str(r.url) == "https://api.deepseek.com/responses" for r in requests)
    request = requests[0]
    assert str(request.url) == "https://api.deepseek.com/responses"
    assert request.headers["authorization"] == "Bearer ds-test-only"
    payload = json.loads(request.content)
    assert payload["text"]["format"]["name"] == "structured_output"
    assert "send_output" not in payload.get("instructions", "")
    assert "JSON object" in payload["instructions"]
    assert payload["max_output_tokens"] == 128
    assert payload["temperature"] == 0.2
    assert payload.get("reasoning", {}).get("effort") != "none"
    assert payload["text"]["format"]["schema"]["properties"] == {
        "summary": {"type": "string"}
    }


def test_execution_route_is_local_and_preserves_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from am_docetl_runner.outputs import configure_execution_api
    from am_docetl_runner.providers import planning_route

    monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
    original = Mock(return_value=SimpleNamespace(response=None))
    api = SimpleNamespace(
        runner=SimpleNamespace(config={}),
        default_lm_api_base=None,
        _cached_call_llm=original,
        parse_llm_response=Mock(),
        _call_llm_with_cache=Mock(),
        _track_token_usage=Mock(),
    )
    configure_execution_api(api)
    gleaning = {"model": "deepseek/deepseek-flash"}
    config = {"output": {"mode": "structured_output"}}
    api._cached_call_llm(
        "key", "deepseek/deepseek-flash", gleaning_config=gleaning, op_config=config
    )
    assert original.call_args.args == ("key", planning_route("deepseek/deepseek-flash"))
    assert original.call_args.kwargs["gleaning_config"]["model"] != gleaning["model"]
    assert gleaning == {"model": "deepseek/deepseek-flash"}
    api._cached_call_llm(
        "key",
        "deepseek/deepseek-flash",
        litellm_completion_kwargs={"api_base": "http://local"},
        op_config=config,
    )
    assert original.call_args.args == ("key", "deepseek/deepseek-flash")
    api._cached_call_llm("key", "openai/responses/gpt-6-luna")
    assert original.call_args.args == ("key", "openai/responses/gpt-6-luna")
    other = SimpleNamespace(
        runner=SimpleNamespace(config={}),
        default_lm_api_base="http://local",
        _cached_call_llm=original,
        _call_llm_with_cache=Mock(),
        _track_token_usage=Mock(),
        parse_llm_response=Mock(),
    )
    configure_execution_api(other)
    other._cached_call_llm("key", "deepseek/deepseek-flash", op_config=config)
    assert original.call_args.args == ("key", "deepseek/deepseek-flash")
