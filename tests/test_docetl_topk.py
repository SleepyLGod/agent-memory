"""Exercise native TopK/Rank and Claude retrieval without provider requests."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from adapter_support import TopKProvider as Provider, topk_backend as topk_backend
from agent_memory import ClaudeMemory
from agent_memory.adapters.docetl.adapter import DocetlAdapter
from agent_memory.planner import PolicyDifferentiator
from agent_memory.policy.logical import QueryExpr
from agent_memory.runtime.executor import PolicyExecutor


def _rank(adapter: DocetlAdapter, frame: pd.DataFrame, k: int) -> pd.DataFrame:
    q = QueryExpr(
        "sem_topk", (QueryExpr("log"),), {"instruction": "Rank by {_rank}", "k": k}
    )
    return adapter.execute(q, {"log": frame})


def test_claude_retrieval(topk_backend: tuple[DocetlAdapter, Provider]) -> None:
    adapter, provider = topk_backend
    plan = PolicyDifferentiator().differentiate(ClaudeMemory.spec())
    executor = PolicyExecutor(plan, adapter=adapter)
    topics = pd.DataFrame(
        {
            "name": list("abcdef"),
            "description": ["desc"] * 6,
            "type": ["user"] * 6,
            "body": [f"private-body-{n}" for n in range(6)],
        }
    )
    executor.replace_public_state({"topics": topics})
    result = executor.execute_retrieval_query("default", "Which topic is relevant?")
    assert result["body"].tolist() == [f"private-body-{n}" for n in (2, 3, 0, 1, 4)]
    assert provider.embeddings[0] == ["Which topic is relevant?"]
    assert len(provider.embeddings) == 2
    assert len(provider.messages) == 2
    model_input = str((provider.messages, provider.embeddings))
    assert "private-body" not in model_input and "__index__" not in model_input
    assert adapter._context.handle.total_cost == 1.25


@pytest.mark.parametrize("invalid", [False, True])
def test_exported_claude_query(topk_backend: tuple[DocetlAdapter, Provider], invalid: bool) -> None:
    named = pytest.importorskip("am_docetl_runner")
    adapter, provider = topk_backend
    executor = PolicyExecutor(PolicyDifferentiator().differentiate(ClaudeMemory.spec()), adapter=adapter)
    rows = [{"name": name, "description": "desc", "type": "user", "body": f"private-{i}"}
            for i, name in enumerate("abcdef")]
    executor.replace_public_state({"topics": pd.DataFrame(rows, index=[7] * 6)})
    text = "Which topic is relevant?"
    # Retrieval leaves refer to views by name. Use the policy's declared schema, not the fixture.
    query = executor._bind_materialized_columns(executor._bind_user_query(
        executor.policy.retrieval_queries["default"], text
    ))
    cfg = json.loads(json.dumps(adapter.export_pipeline(query)))
    cfg["datasets"]["topics"]["path"] = rows
    runner = named.AdaptedDSLRunner(cfg)
    if invalid:
        provider.picks = [0, 0, 1]
        with pytest.raises(ValueError, match="invalid window picks"):
            executor.execute_retrieval_query("default", text)
    else:
        expected = executor.execute_retrieval_query("default", text).to_dict("records")
        assert [r["body"] for r in expected] == [f"private-{i}" for i in (2, 3, 0, 1, 4)]
    direct_calls = (provider.embeddings.copy(), provider.messages.copy())
    provider.cache.clear()
    provider.messages.clear()
    provider.embeddings.clear()
    if invalid:
        with pytest.raises(ValueError, match="invalid window picks"):
            runner.run()
    else:
        assert runner.run()[0] == expected
    assert (provider.embeddings, provider.messages) == direct_calls
    assert runner.total_cost == adapter._context.handle.total_cost == (0.75 if invalid else 1.25)


@pytest.mark.parametrize("size", [0, 1, 3])
def test_exported_rank_preserves_occurrences(topk_backend: tuple[DocetlAdapter, Provider], size: int) -> None:
    named = pytest.importorskip("am_docetl_runner")
    adapter, provider = topk_backend
    rows = [{"_rank": "same", "_docetl_id": "x", "id": 2**53 + i} for i in range(size)]
    source = QueryExpr("materialized_view", params={"name": "docs", "columns": ("_rank", "_docetl_id", "id")})
    query = QueryExpr("sem_topk", (source,), {"instruction": "Rank by {_rank}", "k": 9})
    cfg = adapter.export_pipeline(query)
    cfg["datasets"]["docs"]["path"] = rows
    runner = named.AdaptedDSLRunner(cfg)
    assert runner.run()[0] == rows[::-1]
    assert runner.total_cost == (0.75 if size == 3 else 0)
    if size == 3:
        assert runner.run()[0] == rows[::-1]
        assert runner.total_cost == 1.25
        assert len(provider.embeddings) == 2


def test_cached_embeddings_are_not_charged_again(
    topk_backend: tuple[DocetlAdapter, Provider],
) -> None:
    adapter, provider = topk_backend
    frame = pd.DataFrame({"_rank": list("abc")})
    _rank(adapter, frame, 3)
    _rank(adapter, frame, 3)
    assert len(provider.embeddings) == 2
    assert len(provider.messages) == 2
    assert adapter._context.handle.total_cost == 1.25
    assert adapter._context.usage_snapshot()["prompt_tokens"] == 20


@pytest.mark.parametrize("size", [0, 1, 3])
def test_original_occurrences(
    topk_backend: tuple[DocetlAdapter, Provider], size: int
) -> None:
    adapter, provider = topk_backend
    frame = pd.DataFrame(
        {
            "_rank": ["same"] * 3,
            "_docetl_id": ["x"] * 3,
            "id": [2**53, 2**53 + 1, 2**53 + 2],
        },
        index=pd.Index([7] * 3),
    ).iloc[:size]
    before = frame.copy()
    ranked = _rank(adapter, frame, 9)
    pd.testing.assert_frame_equal(ranked, before.iloc[::-1])
    pd.testing.assert_frame_equal(frame, before)
    assert "_docetl_id" not in str(provider.embeddings)
    assert adapter._context.handle.total_cost == (0.75 if size == 3 else 0)


@pytest.mark.parametrize(
    "invalid", [None, [], [0, 1], [0, 1, 1], [0, 1, 3], [0, 1, True]]
)
def test_bad_window_keeps_known_cost(
    topk_backend: tuple[DocetlAdapter, Provider], invalid: Any
) -> None:
    adapter, provider = topk_backend
    provider.picks = invalid
    from docetl.operations.utils.llm import InvalidOutputError

    with pytest.raises(InvalidOutputError if invalid is None else ValueError):
        _rank(adapter, pd.DataFrame({"_rank": list("abcdef")}), 5)
    assert len(provider.messages) == 1
    assert adapter._context.handle.total_cost == 0.75


def test_interrupted_second_call_keeps_only_known_charges(
    topk_backend: tuple[DocetlAdapter, Provider], monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, provider = topk_backend
    first = provider.call_llm

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        if provider.messages:
            raise TimeoutError("no billing information")
        return first(*args, **kwargs)

    monkeypatch.setattr(adapter._context.handle.api, "call_llm", interrupted)
    with pytest.raises(TimeoutError) as failure:
        _rank(adapter, pd.DataFrame({"_rank": list("abcdef")}), 5)
    assert "calls with unknown cost 1" in str(failure.value.__notes__)
    assert adapter._context.handle.total_cost == 0.75
