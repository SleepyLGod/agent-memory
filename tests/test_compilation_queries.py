"""Prepared execution binds current windows and retrieval text, not compile samples."""

import json
from pathlib import Path
import pickle
import re
from unittest.mock import patch

import pandas as pd
import pytest
import yaml

import agent_memory as am
from adapter_support import build_docetl_adapter, canned_model
from agent_memory.adapters.docetl.compiled import CompiledDocetlAdapter, compilation_queries
from agent_memory.adapters.docetl.moar_graph import CandidateGraph
from agent_memory.adapters.docetl.frame_result import with_frame_result
from agent_memory.adapters.docetl.moar import AdaptedCandidate
from test_docetl_exported_count_windows import Blocks
from moar_test_support import offline  # noqa: F401 - offline prices and no answer cache
from adapter_support import topk_backend as topk_backend  # noqa: F401 - native TopK with offline responses


def _prepared(policy: type[am.Memory], adapter: object) -> CompiledDocetlAdapter:
    logical = policy.differentiate_policy()
    plans = {task.query: adapter.export_pipeline(task.query) for task in compilation_queries(logical)}
    return CompiledDocetlAdapter(logical, adapter, plans, [])


@pytest.mark.parametrize("end", [0, -1])
def test_prepared_window_add_restore_and_append(end: int) -> None:
    class Recent(am.Memory):
        log = am.Log({"note": "message", "tag": "metadata"})
        recent = log.over(rows=(-1, end)).sem_agg(
            input_cols=["note"], output_cols=["seen"], instruction="Read the notes in order."
        )

    def members(raw: str) -> str:
        prompt = json.loads(raw)["messages"][-1]["content"]
        return "".join(re.findall(r"^note: ([ABC])$", prompt, re.M))

    with canned_model(map_answers={"seen": members}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        compiled = _prepared(Recent, adapter)
        memory = Recent(adapter=compiled)
        direct = Recent(adapter=adapter)
        for note in "ABCC":
            if note == "C":
                saved = pickle.loads(pickle.dumps(memory._runtime.snapshot_state()))
                memory = Recent(adapter=compiled)
                memory._runtime.restore_state(saved)
            before = len(endpoint.requests)
            with patch.object(adapter, "execute", side_effect=AssertionError("unbound window query")):
                memory.add({"note": note, "tag": "private"})
            actual = endpoint.requests[before:]
            before = len(endpoint.requests)
            direct.add({"note": note, "tag": "private"})
            assert [members(json.dumps(r)) for r in actual] == [
                members(json.dumps(r)) for r in endpoint.requests[before:]
            ]
            pd.testing.assert_frame_equal(memory._runtime._state["recent"], direct._runtime._state["recent"])
        expected = ["A", "AB", "BC", "CC"] if end == 0 else [None, "A", "B", "C"]
        assert memory._runtime._state["recent"]["seen"].tolist() == expected


def test_prepared_count_window_restores_cursor_without_reprocessing() -> None:
    def members(raw: str) -> str:
        prompt = json.loads(raw)["messages"][-1]["content"]
        return "".join(re.findall(r"^note: ([ABCDEF])$", prompt, re.M))

    with canned_model(map_answers={"seen": members}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        compiled = _prepared(Blocks, adapter)
        memory = Blocks(adapter=compiled)
        with patch.object(adapter, "execute", side_effect=AssertionError("unbound callback")):
            for note in "ABCC":
                memory.add({"note": note})
            assert memory._runtime._state["blocks"].to_dict("records") == [{"seen": "ABC"}]
            assert len(endpoint.requests) == 1
            saved = pickle.loads(pickle.dumps(memory._runtime.snapshot_state()))
            memory = Blocks(adapter=compiled)
            memory._runtime.restore_state(saved)
            for note in "DEF":
                memory.add({"note": note})
        assert memory._runtime._state["blocks"]["seen"].tolist() == ["ABC", "CCD", "DEF"]
        assert len(endpoint.requests) == 3


def test_prepared_count_window_full_query_keeps_column_types() -> None:
    class Windows(am.Memory):
        log = am.Log({"n": "number"})
        windows = log.count_window(size=2, slide=1).process_window(lambda window: window.select(["n"]))

    q = Windows.spec().views["windows"].query
    adapter = build_docetl_adapter("http://127.0.0.1:9/v1")
    compiled = CompiledDocetlAdapter(Windows.differentiate_policy(), adapter,
                                     {q: adapter.export_pipeline(q)}, [])
    source = pd.DataFrame({"n": pd.array([2**53 + 1, None, 2**53 + 2], dtype="Int64")})
    for count in (0, 1, 3):
        inputs = {"log": source.iloc[:count]}
        pd.testing.assert_frame_equal(compiled.execute(q, inputs), adapter.execute(q, inputs))


def test_prepared_claude_retrieval_binds_each_question(topk_backend: tuple) -> None:  # noqa: F811
    adapter, provider = topk_backend
    policy = am.ClaudeMemory.differentiate_policy()
    task = next(t for t in compilation_queries(policy) if t.kind == "retrieval")
    compiled = CompiledDocetlAdapter(policy, adapter, {task.query: adapter.export_pipeline(task.query)}, [])
    memory, direct = am.ClaudeMemory(adapter=compiled), am.ClaudeMemory(adapter=adapter)
    topics = pd.DataFrame({
        "name": list("abcdef"), "description": ["desc"] * 6, "type": ["user"] * 6,
        "body": [f"private-{n}" for n in range(6)],
    }, index=pd.Index([7] * 6, name="occurrence"))
    for instance in (memory, direct):
        instance._runtime._state = {"topics": topics}
    for text in ("Which topic is relevant?", "Relevant to {name}"):
        provider.cache.clear()
        provider.embeddings.clear()
        provider.messages.clear()
        expected = direct.query(text)
        requests = (provider.embeddings.copy(), provider.messages.copy())
        provider.cache.clear()
        provider.embeddings.clear()
        provider.messages.clear()
        with patch.object(adapter, "execute", side_effect=AssertionError("unbound question")):
            actual = memory.query(text)
        pd.testing.assert_frame_equal(actual, expected)
        assert (provider.embeddings, provider.messages) == requests


def test_prepared_mixed_reduce_preserves_nullable_large_minimum() -> None:
    class Summary(am.Memory):
        log = am.Log({"g": "group", "n": "integer", "text": "text"})
        summaries = log.group_by("g").agg(
            am.min(column="n", output_col="smallest"),
            am.sem_agg(input_cols=["text"], output_cols=["summary"], instruction="Summarize."),
        )

    q = Summary.spec().views["summaries"].query
    frame = pd.DataFrame({"g": ["a", "b"], "n": pd.array([2**53 + 1, None], dtype="Int64"),
                          "text": ["A", "B"]})
    with canned_model(map_answers={"summary": "summary"}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        compiled = CompiledDocetlAdapter(Summary.differentiate_policy(), adapter,
                                         {q: adapter.export_pipeline(q)}, [])
        expected = adapter.execute(q, {"log": frame})
        actual = compiled.execute(q, {"log": frame})
    pd.testing.assert_frame_equal(actual, expected)
    assert actual["smallest"].tolist() == [2**53 + 1, None]


def _code_replacement(config: dict, code: str, schema: dict) -> dict:
    steps = config["pipeline"]["steps"]
    replaced = CandidateGraph(config).replace_subgraph(
        [step["name"] for step in steps],
        [{"name": "answer", "type": "code_map", "code": code,
          "output": {"schema": schema}}],
        [{"name": "answer", "input": next(iter(config["datasets"])), "operations": ["answer"]}],
        {steps[-1]["name"]: "answer"},
    )
    return CandidateGraph(replaced).executable()


def test_prepared_native_code_restores_source_metadata() -> None:
    class Projection(am.Memory):
        log = am.Log({"n": "integer"})
        selected = log.select(["n"])

    adapter = build_docetl_adapter("http://127.0.0.1:9/v1")
    query = Projection.spec().views["selected"].query
    config = _code_replacement(adapter.export_pipeline(query), "def transform(row):\n    return {}", {})
    compiled = CompiledDocetlAdapter(Projection.differentiate_policy(), adapter, {query: config}, [])
    source = pd.DataFrame({"n": pd.array([2**53 + 1, None], dtype="Int64")},
                          index=pd.Index([7, 7], name="occurrence"))
    source.attrs["origin"] = "input"
    for frame in (source, source.iloc[:0]):
        pd.testing.assert_frame_equal(compiled.execute(query, {"log": frame}), frame)


def test_prepared_native_code_add_keeps_runtime_row_identity() -> None:
    class Notes(am.Memory):
        log = am.Log({"text": "message"})
        summaries = log.sem_map(input_cols=["text"], output_cols=["summary"], instruction="Return ok.")

    adapter = build_docetl_adapter("http://127.0.0.1:9/v1")
    policy = Notes.differentiate_policy()
    task = next(t for t in compilation_queries(policy) if t.query.op == "sem_map")
    config = _code_replacement(adapter.export_pipeline(task.query),
                               "def transform(row):\n    return {'summary': 'ok'}", {"summary": "string"})
    compiled = CompiledDocetlAdapter(policy, adapter, {task.query: config}, [])
    memory = Notes(adapter=compiled)
    memory.add({"text": "A"})
    memory.add({"text": "B"})
    assert memory._runtime._state["summaries"].to_dict("records") == [
        {"text": "A", "summary": "ok"}, {"text": "B", "summary": "ok"}]


def test_prepared_filter_map_then_code_keeps_original_positions(tmp_path: Path) -> None:
    class Kept(am.Memory):
        log = am.Log({"body": "text", "n": "integer"})
        selected = log.sem_filter(instruction="Keep {body}?").sem_map(
            input_cols=["body"], output_cols=["tag"], instruction="Label {body}.")

    q = Kept.spec().views["selected"].query
    source = pd.DataFrame({"body": ["reject", "accept", "reject", "accept"],
                           "n": pd.array([None, 2**53 + 1, None, 2**53 + 3], dtype="Int64")},
                          index=pd.Index([7, 9, 7, 9], name="occurrence"))
    with canned_model("accept", map_answers={"tag": "kept"}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        config = with_frame_result(adapter.export_pipeline(q), q)
        last = config["pipeline"]["steps"][-1]["name"]
        config["operations"].append({"name": "finish", "type": "code_map", "code": "def transform(row):\n    return {}"})
        config["pipeline"]["steps"].append({"name": "finish", "input": last, "operations": ["finish"]})
        compiled = CompiledDocetlAdapter(Kept.differentiate_policy(), adapter, {q: config}, [])
        expected = source.iloc[[1, 3]].assign(tag="kept")
        pd.testing.assert_frame_equal(compiled.execute(q, {"log": source}), expected)
        # The evaluator consumes the same business result, not private transport keys.
        config["datasets"]["log"]["path"] = source.astype(object).where(source.notna(), None).to_dict("records")
        config["pipeline"]["output"]["path"] = str(tmp_path / "result.json")
        path = tmp_path / "plan.yaml"
        path.write_text(yaml.safe_dump(config))
        candidate = AdaptedCandidate(str(path))
        candidate.execute_plan()
        assert json.loads((tmp_path / "result.json").read_text()) == expected.to_dict("records")
        assert len(endpoint.requests) == 12
        assert all("__am_source_position__" not in r["messages"][-1]["content"] for r in endpoint.requests)


@pytest.mark.parametrize("operation", ["filter", "copy"])
def test_native_tail_preserves_deterministic_filter_and_column_copy(operation: str) -> None:
    class Values(am.Memory):
        log = am.Log({"x": "integer"})
        rows = log.select(["x"])

    relation = (Values.log.filter(Values.log.col("x") > 1).select(["x"]) if operation == "filter"
                else Values.log.assign(y=Values.log.col("x")))
    query = relation.expr
    source = pd.DataFrame({"x": pd.array([1, 2**53 + 1, 3, None], dtype="Int64")},
                          index=pd.Index([7, 7, 9, 9], name="original"))
    adapter = build_docetl_adapter("http://127.0.0.1:9/v1")
    config = adapter.export_pipeline(query)
    last = config["pipeline"]["steps"][-1]["name"]
    config["operations"].append({"name": "finish", "type": "code_map", "code": "def transform(row):\n    return {}"})
    config["pipeline"]["steps"].append({"name": "finish", "input": last, "operations": ["finish"]})
    compiled = CompiledDocetlAdapter(Values.differentiate_policy(), adapter, {query: config}, [])
    pd.testing.assert_frame_equal(compiled.execute(query, {"log": source}), adapter.execute(query, {"log": source}))
