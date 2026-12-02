"""Built-in lifecycles through frozen exports, not new MOAR search experiments."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest

import agent_memory as am
from agent_memory.adapters.docetl.adapter import DocetlAdapter
from agent_memory.adapters.docetl.compiled import CompiledDocetlAdapter, compilation_queries
from agent_memory.adapters.docetl.moar_graph import CandidateGraph
from agent_memory.compilation import compile_policy
from agent_memory.runtime.queries import bind_materialized_columns, bind_user_query
from agent_memory.storage import StorageDeployment
from policy_test_support import (
    MEM0_GEAR_QUERY,
    MEM0_SEAT_QUERY,
    run_claude_lifecycle,
    run_mem0_lifecycle,
    run_zep_lifecycle,
)
from moar_test_support import offline  # noqa: F401 - reuse offline fixture

FrozenRun = tuple[CompiledDocetlAdapter, set[str]]


@pytest.fixture(autouse=True)
def forbid_search(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "agent_memory.adapters.docetl.compiled.AdaptedSearch",
        Mock(side_effect=AssertionError("frozen lifecycle tests must not run search")),
    )


def _freeze(
    monkeypatch: pytest.MonkeyPatch,
    policy: type[am.Memory],
    adapter: DocetlAdapter,
    *,
    storage: StorageDeployment | None = None,
    retrieval_texts: tuple[str, ...] = ("",),
) -> FrozenRun:
    logical = compile_policy(policy, storage)
    if storage is not None:
        assert logical.fingerprint != compile_policy(policy).fingerprint
    tasks = compilation_queries(logical)
    frozen = {task.query: task for task in tasks if task.kind != "retrieval"}
    plans = {
        query: CandidateGraph(adapter.export_pipeline(query)).executable()
        for query in frozen
    }
    compiled = CompiledDocetlAdapter(logical, adapter, plans, [])
    allowed_retrieval = {
        bind_user_query(task.query, text)
        for task in tasks if task.kind == "retrieval"
        for text in retrieval_texts
    }
    direct_execute = adapter.execute
    in_retrieval = False

    def retrieval_only(query: am.QueryExpr, inputs: Mapping[str, Any]) -> pd.DataFrame:
        nonlocal in_retrieval
        if in_retrieval:
            return direct_execute(query, inputs)
        normalized = bind_materialized_columns(query, logical)
        assert normalized in allowed_retrieval, f"uncompiled maintenance fell back: {query.op}"
        in_retrieval = True
        try:
            return direct_execute(query, inputs)
        finally:
            in_retrieval = False

    monkeypatch.setattr(adapter, "execute", retrieval_only)
    execute = compiled.execute
    seen: set[str] = set()

    def record(query: am.QueryExpr, inputs: Mapping[str, Any]) -> pd.DataFrame:
        normalized = bind_materialized_columns(query, logical)
        if normalized in frozen:
            seen.add(frozen[normalized].kind)
        return execute(query, inputs)

    monkeypatch.setattr(compiled, "execute", record)
    return compiled, seen


def _frozen_builder[MemoryT: am.Memory](
    monkeypatch: pytest.MonkeyPatch, policy: type[MemoryT],
    *, retrieval_texts: tuple[str, ...] = ("",),
) -> tuple[Callable[..., MemoryT], list[FrozenRun]]:
    built: list[FrozenRun] = []

    def construct(
        *, adapter: DocetlAdapter, storage: StorageDeployment | None = None,
    ) -> MemoryT:
        result = _freeze(
            monkeypatch, policy, adapter, storage=storage, retrieval_texts=retrieval_texts,
        )
        built.append(result)
        return policy(adapter=result[0], storage=storage)

    return construct, built


def _assert_restored(built: list[FrozenRun], *, window: bool = False, maintenance: bool = True) -> None:
    assert len(built) == 2
    (original, before), (restored, after) = built
    assert restored is not original
    assert restored.maintenance_execution_fingerprint == original.maintenance_execution_fingerprint
    assert before and after
    expected = {"initial", "maintenance"} if maintenance else {"initial"}
    assert expected <= before | after
    if window:
        assert "window_update" in before and "window_update" in after


def test_frozen_claude_add_restore_update_and_query(monkeypatch: pytest.MonkeyPatch) -> None:
    construct, built = _frozen_builder(
        monkeypatch, am.ClaudeMemory,
        retrieval_texts=("Which deployment topic should I check?",),
    )
    run_claude_lifecycle(monkeypatch, create_memory=construct)
    _assert_restored(built, maintenance=False)


def test_frozen_mem0_add_reopen_restore_and_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    construct, built = _frozen_builder(
        monkeypatch, am.Mem0Memory, retrieval_texts=(MEM0_SEAT_QUERY, MEM0_GEAR_QUERY),
    )
    run_mem0_lifecycle(tmp_path, create_memory=construct)
    _assert_restored(built, window=True)


def test_frozen_zep_add_restore_deduplicate_and_invalidate(monkeypatch: pytest.MonkeyPatch) -> None:
    construct, built = _frozen_builder(monkeypatch, am.ZepMemory)
    run_zep_lifecycle(create_memory=construct)
    _assert_restored(built, window=True)
