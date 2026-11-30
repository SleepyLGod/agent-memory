"""Check the default Zep query against the graph written by the DocETL policy."""

import os
import pickle
from uuid import uuid4

import pandas as pd
import pytest

from adapter_support import build_docetl_adapter, canned_model
from agent_memory import ZepMemory
from agent_memory.memories.zep.storage import GRAPHITI_NEO4J_SCHEMA, GRAPHITI_NEO4J_STATEMENTS
from agent_memory.storage import StorageDeployment
from agent_memory.storage.neo4j import EmbeddingSpec, Neo4jConnector
from agent_memory.storage.neo4j.sink import physical_uuid
from policy_test_support import (
    ZEP_END as END,
    ZEP_NEW as NEW,
    ZEP_OLD as OLD,
    _zep_add as _add,
    _zep_answers as _answers,
    clear_neo4j_namespace as _clear_namespace,
    neo4j_driver as _driver,
)


class _OfflineRanking:
    def embed(self, spec: EmbeddingSpec, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (spec.dimensions - 1) for _ in texts]

    def rank(self, *, model: str, query: str, passages: list[str]) -> list[tuple[int, float]]:
        ordered = sorted(range(len(passages)), key=passages.__getitem__)
        return [(idx, 1.0 / rank) for rank, idx in enumerate(ordered, 1)]


@pytest.mark.skipif(not os.getenv("AGENT_MEMORY_NEO4J_URI"), reason="requires a real Neo4j server")
def test_default_query_returns_temporal_facts() -> None:
    namespace = f"zep-retrieval-{uuid4()}"
    driver = _driver(os.getenv("AGENT_MEMORY_NEO4J_URI"))
    models = _OfflineRanking()
    connector = Neo4jConnector(
        driver=driver, schema=GRAPHITI_NEO4J_SCHEMA,
        embedding_provider=models, reranker_provider=models,
    )
    storage = StorageDeployment(connector=connector, statements=GRAPHITI_NEO4J_STATEMENTS, namespace=namespace)
    try:
        with canned_model(map_answers=_answers()) as endpoint:
            memory = ZepMemory(adapter=build_docetl_adapter(endpoint.base_url), storage=storage)
            _add(memory, 0)
            _add(memory, 1)
            checkpoint = pickle.dumps(memory._runtime.snapshot_state())
            memory = ZepMemory(adapter=build_docetl_adapter(endpoint.base_url), storage=storage)
            memory._runtime.restore_state(pickle.loads(checkpoint))
            _add(memory, 2)
            state = memory._runtime._state
            count = len(endpoint.requests)
            result = memory.query("Lira Orbin")
            assert len(endpoint.requests) == count

        entities = result.channels["entities"].set_index("record_id", verify_integrity=True)
        facts = result.channels["facts"].set_index("record_id", verify_integrity=True)
        assert sorted(entities["name"]) == ["Lira Vale", "Orbin"]
        assert sorted(facts["fact"]) == sorted([OLD, NEW])
        assert set(result.metrics["facts"]["bfs_origins"]) == set(entities.index)
        for row in state["entities"].itertuples():
            uid = physical_uuid(namespace, "entity", (row.entity_id,))
            assert (entities.at[uid, "name"], entities.at[uid, "summary"]) == (row.name, row.summary)
        for row in state["facts"].itertuples():
            uid = physical_uuid(namespace, "fact", (row.fact_id,))
            assert facts.at[uid, "fact"] == row.fact
            for field in ("valid_at", "invalid_at", "expired_at"):
                actual, expected = facts.at[uid, field], getattr(row, field)
                if pd.isna(expected):
                    assert pd.isna(actual)
                else:
                    assert pd.Timestamp(str(actual)) == pd.Timestamp(str(expected))
        by_fact = facts.set_index("fact")
        assert pd.Timestamp(str(by_fact.at[OLD, "invalid_at"])) == pd.Timestamp(END)
        assert pd.isna(by_fact.at[NEW, "invalid_at"])
    finally:
        try:
            _clear_namespace(driver, namespace)
        finally:
            driver.close()
