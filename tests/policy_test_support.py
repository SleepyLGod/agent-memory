"""Shared policy lifecycle scenarios with explicit memory construction."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import pickle
import re
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from adapter_support import build_docetl_adapter, canned_model
from agent_memory import ClaudeMemory, Log, Mem0Memory, Memory, ZepMemory
from agent_memory.memories.mem0.storage import MEM0_BGE_M3, MEM0_QDRANT_STATEMENTS
from agent_memory.storage import EmbeddingSpec, StorageDeployment
from agent_memory.storage.qdrant import QdrantConnector


class Blocks(Memory):
    """Shared overlapping count-window query for export and compiled execution."""

    log = Log({"note": "message"})
    blocks = log.count_window(size=3, slide=2).process_window(
        lambda window: window.select(["note"]).sem_agg(
            input_cols=["note"],
            output_cols=["seen"],
            instruction="Read the notes in order.",
        )
    )


def neo4j_driver(uri: str | None) -> Any:
    """Open the explicitly configured integration-test service."""
    neo4j = pytest.importorskip("neo4j")
    return neo4j.GraphDatabase.driver(
        uri,
        auth=(
            os.environ.get("AGENT_MEMORY_NEO4J_USER", "neo4j"),
            os.environ.get("AGENT_MEMORY_NEO4J_PASSWORD", "phase3-test"),
        ),
    )


def clear_neo4j_namespace(driver: Any, namespace: str) -> None:
    """Remove only the records created in one integration-test namespace."""
    with driver.session(database="neo4j") as session:
        session.run(
            "MATCH ()-[r]->() WHERE r.group_id = $namespace DELETE r",
            namespace=namespace,
        ).consume()
        session.run(
            "MATCH (n) WHERE n.group_id = $namespace DETACH DELETE n",
            namespace=namespace,
        ).consume()


def _claude_prompt(raw: str) -> str:
    return json.loads(raw)["messages"][-1]["content"]


def _claude_topic(number: str, body: str) -> dict[str, str]:
    return dict(name=f"topic-{number}", description=f"reference-{number}", type="project", body=body)


def _claude_extract(raw: str) -> list[dict[str, str]]:
    return [_claude_topic(n, f"detail-{n}-{v}") for n, v in re.findall(r"NOTE_(\d)_(\d)", _claude_prompt(raw))]


def _claude_consolidate(raw: str) -> dict[str, str]:
    prompt = _claude_prompt(raw)
    number, = set(re.findall(r"topic-(\d)", prompt))
    return _claude_topic(number, " ".join(sorted(set(re.findall(r"detail-\d-\d", prompt)))))


def _claude_memberships(raw: str) -> list[dict[str, int]]:
    payload = json.JSONDecoder().raw_decode(_claude_prompt(raw).rsplit("Input: ", 1)[1])[0]
    return [{"record": row["record"], "group": int(row["content"]["name"].split("-")[1])}
            for row in payload["records"]]


def _claude_check_views(memory: ClaudeMemory, expected: list[dict[str, str]]) -> None:
    state = memory._runtime._state
    assert state["topics"].sort_values("name").to_dict("records") == expected
    assert state["catalog"].sort_values("name").to_dict("records") == [
        dict(catalog_title=row["name"], name=row["name"], hook="index: " + row["body"])
        for row in expected
    ]


def run_claude_lifecycle(monkeypatch: pytest.MonkeyPatch, *, create_memory: Callable[..., ClaudeMemory]) -> None:
    """Exercise the claude lifecycle using the supplied memory constructor."""
    from docetl.operations.utils import api as engine

    class Embeddings(dict):
        _completion_cost = 0.0
        usage = SimpleNamespace(prompt_tokens=1)

    def embed(*, input: list[str], **kwargs: Any) -> Embeddings:
        vectors = []
        for item in input:
            match = re.search(r"topic-(\d)", item)
            vectors.append({"embedding": [1, int(match[1]) if match else 0]})
        return Embeddings(data=vectors)

    cache: dict = {}
    monkeypatch.setattr(engine, "cache", nullcontext(SimpleNamespace(get=cache.get, set=cache.__setitem__)))
    monkeypatch.setattr(engine, "embedding", embed)
    answers = {
        "rows": _claude_memberships,
        "output_rows": _claude_extract,
        "keep_row": False,  # The first message contains two distinct topics.
        "is_match": lambda raw: len(set(re.findall(r"topic-(\d)", _claude_prompt(raw)))) == 1,
        **{key: lambda raw, key=key: _claude_consolidate(raw)[key] for key in ("name", "description", "type", "body")},
        "hook": lambda raw: "index: " + _claude_consolidate(raw)["body"],
        "top_picks": [0, 1, 2],
    }
    with canned_model(map_answers=answers) as endpoint:
        memory = create_memory(adapter=build_docetl_adapter(endpoint.base_url))
        expected = [_claude_topic(str(n), f"detail-{n}-1") for n in range(6)]
        memory.add("Remember NOTE_0_1 and NOTE_1_1")
        _claude_check_views(memory, expected[:2])
        for n in range(2, 6):
            memory.add(f"Remember NOTE_{n}_1")
            _claude_check_views(memory, expected[: n + 1])

        snapshot = pickle.dumps(memory._runtime.snapshot_state())
        requests_before = len(endpoint.requests)
        restored = create_memory(adapter=build_docetl_adapter(endpoint.base_url))
        restored._runtime.restore_state(pickle.loads(snapshot))
        _claude_check_views(restored, expected)
        assert len(endpoint.requests) == requests_before

        restored.add("Update NOTE_0_2")
        expected[0] = _claude_topic("0", "detail-0-1 detail-0-2")
        _claude_check_views(restored, expected)
        requests_before = len(endpoint.requests)
        result = restored.query("Which deployment topic should I check?")
        assert result.to_dict("records") == expected[:5]
        ranking = str(endpoint.requests[requests_before:])
        assert "Which deployment topic should I check?" in ranking
        assert "detail-" not in ranking and "index: " not in ranking


MEM0_OLD = "Rin preferred aisle seats in March."


MEM0_REPEAT = "In March, Rin preferred the aisle."


MEM0_NEW = "Since April, Rin prefers window seats."


MEM0_OTHER = "The assistant recommended a plug adapter."


MEM0_SEAT_QUERY = "What are Rin's seat preferences?"


MEM0_GEAR_QUERY = "What travel gear was recommended?"


class _mem0_Embeddings:
    def embed(self, spec: EmbeddingSpec, texts: list[str]) -> list[list[float]]:
        assert spec == MEM0_BGE_M3
        coords = {
            MEM0_OLD: (0.8, 0.6, 0.0), MEM0_NEW: (1.0, 0.0, 0.0), MEM0_OTHER: (0.0, 0.0, 1.0),
            MEM0_SEAT_QUERY: (1.0, 0.0, 0.0), MEM0_GEAR_QUERY: (0.0, 0.0, 1.0),
        }
        return [list(coords[text]) + [0.0] * (spec.dimensions - 3) for text in texts]


@contextmanager
def _mem0_open(path: Path, endpoint: str, create_memory: Callable[..., Mem0Memory]) -> Iterator[Mem0Memory]:
    connector = QdrantConnector(path=path, embedding_provider=_mem0_Embeddings())
    try:
        yield create_memory(
            adapter=build_docetl_adapter(endpoint),
            storage=StorageDeployment(
                connector=connector, statements=MEM0_QDRANT_STATEMENTS, namespace="offline-mem0"
            ),
        )
    finally:
        connector.close()


def _mem0_prompt(raw: str) -> str:
    return json.loads(raw)["messages"][-1]["content"]


def _mem0_extract(raw: str) -> list[dict[str, str]]:
    current = _mem0_prompt(raw).split("## Current Message\n", 1)[1].splitlines()
    role = next(line.removeprefix("Role: ") for line in current if line.startswith("Role: "))
    content = next(line.removeprefix("Content: ") for line in current if line.startswith("Content: "))
    return [{"memory": fact, "attributed_to": role} for fact in content.split(" / ")]


def _mem0_facts(memory: Mem0Memory) -> list[tuple[str, str]]:
    frame = memory._runtime._state["memories"]
    return sorted(frame[["memory", "attributed_to"]].itertuples(index=False, name=None))


def _mem0_add(memory: Mem0Memory, role: str, content: str) -> None:
    memory.add({"content": content, "role": role, "observation_date": "2026-04-01"})


def run_mem0_lifecycle(tmp_path: Path, *, create_memory: Callable[..., Mem0Memory]) -> None:
    """Exercise the mem0 lifecycle using the supplied memory constructor."""
    pytest.importorskip("qdrant_client")
    answers = {
        "output_rows": _mem0_extract,
        "keep_row": lambda raw: f"Existing Memory: {MEM0_OLD}\nNew Memory: {MEM0_REPEAT}" in _mem0_prompt(raw),
    }
    path = tmp_path / "index"
    original = [(MEM0_OLD, "user"), (MEM0_OTHER, "assistant")]
    with canned_model(map_answers=answers) as endpoint:
        with _mem0_open(path, endpoint.base_url, create_memory) as memory:
            _mem0_add(memory, "user", MEM0_OLD)
            assert _mem0_facts(memory) == [(MEM0_OLD, "user")]
            _mem0_add(memory, "assistant", MEM0_OTHER)
            assert _mem0_facts(memory) == sorted(original)
            request_count = len(endpoint.requests)
            before = memory.query(MEM0_SEAT_QUERY).channels["memories"].to_dict("records")
            assert [(r["memory"], r["attributed_to"]) for r in before] == [(MEM0_OLD, "user")]
            checkpoint = pickle.dumps(memory._runtime.snapshot_state())

        with _mem0_open(path, endpoint.base_url, create_memory) as restored:
            restored._runtime.restore_state(pickle.loads(checkpoint))
            assert _mem0_facts(restored) == sorted(original)
            reopened = restored.query(MEM0_SEAT_QUERY).channels["memories"].to_dict("records")
            assert reopened == [{**before[0], "score": pytest.approx(before[0]["score"], abs=1e-7)}]
            assert len(endpoint.requests) == request_count

            _mem0_add(restored, "user", f"{MEM0_REPEAT} / {MEM0_NEW}")
            assert _mem0_facts(restored) == sorted([*original, (MEM0_NEW, "user")])
            request_count = len(endpoint.requests)
            seats = restored.query(MEM0_SEAT_QUERY).channels["memories"]
            assert list(seats[["memory", "attributed_to", "rank"]].itertuples(index=False, name=None)) == [
                (MEM0_NEW, "user", 1), (MEM0_OLD, "user", 2),
            ]
            assert seats["record_id"].is_unique
            assert seats["record_id"].iloc[1] == before[0]["record_id"]
            gear = restored.query(MEM0_GEAR_QUERY).channels["memories"]
            assert list(gear[["memory", "attributed_to"]].itertuples(index=False, name=None)) == [
                (MEM0_OTHER, "assistant"),
            ]
            assert len(endpoint.requests) == request_count


ZEP_OLD = "Lira directs Orbin."


ZEP_REPEAT = "Lira is the director of Orbin."


ZEP_NEW = "Lira no longer directs Orbin."


ZEP_START = "2025-01-01T00:00:00Z"


ZEP_END = "2025-03-01T00:00:00Z"


ZEP_MESSAGES = ["Lira: I direct Orbin.", "Lira Vale: I am the director of Orbin.", "Lira Vale: I no longer direct Orbin."]


def _zep_prompt(raw: str) -> str:
    return json.loads(raw)["messages"][-1]["content"]


def _zep_extract(raw: str) -> list[dict[str, Any]]:
    prompt = _zep_prompt(raw)
    current = prompt.split("CURRENT MESSAGE ", 1)[1].splitlines()[0]
    n = next(i for i, message in enumerate(ZEP_MESSAGES) if message in current)
    if "entity extraction specialist" in prompt:
        return [{"name": "Lira" if n == 0 else "Lira Vale"}, {"name": "Orbin"}]
    return [dict(source_entity_ordinal=0, target_entity_ordinal=1, relation_type="LEFT_ROLE" if n == 2 else "DIRECTS",
                 fact=(ZEP_OLD, ZEP_REPEAT, ZEP_NEW)[n], valid_at=ZEP_END if n == 2 else ZEP_START, invalid_at=None)]


def _zep_canonical(raw: str, key: str, choices: tuple[str, ...]) -> str:
    values = re.findall(rf"^{key}: (.+)$", _zep_prompt(raw), re.MULTILINE)
    return next(choice for choice in choices if choice in values)


def _zep_match(raw: str) -> bool:
    prompt = _zep_prompt(raw)
    if any(fact in prompt for fact in (ZEP_OLD, ZEP_REPEAT, ZEP_NEW)):
        return ZEP_NEW not in prompt
    return ("Lira" in prompt) != ("Orbin" in prompt)


def _zep_add(memory: ZepMemory, n: int) -> None:
    memory.add(dict(content=ZEP_MESSAGES[n], speaker=ZEP_MESSAGES[n].split(":")[0], role="user",
                    reference_time=ZEP_END if n == 2 else ZEP_START, source_description="offline"))


def _zep_answers() -> dict[str, Any]:
    return {
        "output_rows": _zep_extract,
        "keep_row": lambda raw: f"Does {ZEP_NEW} explicitly contradict" in _zep_prompt(raw) and ZEP_OLD in _zep_prompt(raw),
        "is_match": _zep_match,
        "name": lambda raw: _zep_canonical(raw, "name", ("Lira Vale", "Lira", "Orbin")),
        "summary": "Known entity",
        "fact": lambda raw: _zep_canonical(raw, "fact", (ZEP_OLD, ZEP_REPEAT, ZEP_NEW)),
        "relation_type": lambda raw: _zep_canonical(raw, "relation_type", ("DIRECTS", "LEFT_ROLE")),
    }


def run_zep_lifecycle(create_memory: Callable[..., ZepMemory]) -> None:
    """Exercise the zep lifecycle using the supplied memory constructor."""
    with canned_model(map_answers=_zep_answers()) as endpoint:
        memory = create_memory(adapter=build_docetl_adapter(endpoint.base_url))
        _zep_add(memory, 0)
        state = memory._runtime._state
        ids = dict(zip(state["entities"]["name"], state["entities"]["entity_id"], strict=True))
        edge, = state["facts"].to_dict("records")
        assert (edge["fact"], edge["source_entity_id"], edge["target_entity_id"]) == (ZEP_OLD, ids["Lira"], ids["Orbin"])
        assert pd.isna(edge["invalid_at"])
        _zep_add(memory, 1)
        state = memory._runtime._state
        assert sorted(zip(state["entities"]["name"], state["entities"]["entity_id"], strict=True)) == [
            ("Lira Vale", ids["Lira"]), ("Orbin", ids["Orbin"]),
        ]
        duplicate, = state["facts"].to_dict("records")
        assert (duplicate["fact_id"], duplicate["fact"]) == (edge["fact_id"], ZEP_OLD)
        assert sorted(r["content"] for r in json.loads(duplicate["provenance"])) == sorted(ZEP_MESSAGES[:2])
        checkpoint = pickle.dumps(memory._runtime.snapshot_state())
        restored = create_memory(adapter=build_docetl_adapter(endpoint.base_url))
        restored._runtime.restore_state(pickle.loads(checkpoint))
        _zep_add(restored, 2)
        state = restored._runtime._state
        facts = state["facts"].set_index("fact", verify_integrity=True)
        assert set(facts.index) == {ZEP_OLD, ZEP_NEW}
        for src, dst in facts[["source_entity_id", "target_entity_id"]].itertuples(index=False, name=None):
            assert (src, dst) == (ids["Lira"], ids["Orbin"])
        assert facts.at[ZEP_OLD, "invalid_at"] == facts.at[ZEP_NEW, "valid_at"] == ZEP_END
        assert facts.at[ZEP_OLD, "expired_at"] == facts.at[ZEP_NEW, "created_at"]
        assert pd.isna(facts.at[ZEP_NEW, "invalid_at"]) and pd.isna(facts.at[ZEP_NEW, "expired_at"])
