"""Row-preserving window reduction through the public API and compiled delta plan."""

import json
import re
from typing import Any

import pandas as pd
import pytest

import agent_memory as am
from agent_memory.runtime.executor import PolicyExecutor
from adapter_support import build_adapters, build_docetl_adapter, canned_model


def _members(request: dict[str, Any]) -> str:
    prompt = request["messages"][-1]["content"]
    assert "PRIVATE" not in prompt
    return ",".join(re.findall(r"ROW_([ABC])\b", prompt))


def test_window_reduce_full_delta_and_restore() -> None:
    class Recent(am.Memory):
        log = am.Log({"note": "Message", "tag": "Metadata"})
        recent = log.over(rows=(-1, 0)).sem_agg(
            input_cols=["note"], output_cols={"seen": "Members in order"},
            instruction="List the window members in order.",
        )

    q = Recent.spec().views["recent"].query
    plan = Recent.differentiate_policy()
    source = pd.DataFrame({
        "note": ["ROW_A", "ROW_B", "ROW_C", "ROW_C"],
        "tag": ["PRIVATE"] * 4,
    }, index=pd.Index([7, 7, 7, 7]))
    with canned_model(map_answers={"seen": lambda raw: _members(json.loads(raw))}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        full = adapter.execute(q, {"log": source})
        expected = source.reset_index(drop=True).assign(seen=["A", "A,B", "B,C", "C,C"])
        pd.testing.assert_frame_equal(full, expected)

        executor = PolicyExecutor(plan, adapter=adapter)
        executor.apply_delta(source.iloc[:2])
        checkpoint = executor.snapshot_state()
        restored = PolicyExecutor(plan, adapter=adapter)
        restored.restore_state(checkpoint)
        first = len(endpoint.requests)
        restored.apply_delta(source.iloc[2:3])
        assert [_members(r) for r in endpoint.requests[first:]] == ["B,C"]
        pd.testing.assert_frame_equal(restored.read_view("recent"), full.iloc[:3])
        first = len(endpoint.requests)
        restored.apply_delta(source.iloc[3:])
        assert [_members(r) for r in endpoint.requests[first:]] == ["C,C"]
        pd.testing.assert_frame_equal(restored.read_view("recent"), full)


@pytest.mark.parametrize("size", [0, 1, 3])
def test_preceding_window_matches_lotus(size: int) -> None:
    log = am.Log({"note": "Message"})
    q = log.over(rows=(-1, -1)).sem_agg(
        output_cols={"seen": "Prior summary", "detail": "Explanation"},
        instruction="Summarize previous messages.",
    ).expr
    frame = pd.DataFrame({"note": ["A", "B", "B"]}).iloc[:size]
    with canned_model(map_answers={"seen": "prior", "detail": "explained"}) as endpoint:
        lotus, docetl = build_adapters(endpoint.base_url)
        reference = lotus.execute(q, {"log": frame})
        before = len(endpoint.requests)
        actual = docetl.execute(q, {"log": frame})
        pd.testing.assert_frame_equal(actual, reference)
        assert len(endpoint.requests) - before == max(0, size - 1)
        assert actual["seen"].tolist() == ([None, "prior", "prior"][:size])
        assert actual["detail"].tolist() == ([None, "explained", "explained"][:size])
