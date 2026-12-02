"""Offline dataset selection, capture isolation, and complete sample evaluation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import yaml

# Wheel checks copy only tools and tests here; AM itself stays installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("am_docetl_runner")

from adapter_support import build_docetl_adapter, canned_model
from agent_memory.adapters.docetl.compiled import CompilationQuery
from agent_memory.adapters.docetl.moar import AdaptedCandidate
from agent_memory.adapters.docetl.moar_evaluation import EvaluationSample, SampleEvaluation
from agent_memory.adapters.docetl.records import FrameRecords
from agent_memory.evaluation.bundle import BenchmarkBundle, write_bundle
from agent_memory.evaluation.types import BenchmarkCase, BenchmarkEvent, BenchmarkQuestion
from agent_memory.policy.logical import QueryExpr
from agent_memory.policy.relation import Relation
from tools.evaluation.moar_dataset import (
    capture_inputs,
    load_sample,
    load_samples,
    make_evaluator,
    prepare_sample,
)
from tools.evaluation.moar_dataset.prepare import CapturedExecution


def _bundle(dataset: str = "dataset-a") -> BenchmarkBundle:
    cases = tuple(
        BenchmarkCase(
            conversation, "test-task",
            (BenchmarkEvent(conversation, f"{conversation}-event", "person", "source"),),
            (BenchmarkQuestion(
                f"{conversation}-qa", conversation, "question", "EVALUATOR_ONLY",
                (f"{conversation}-event",),
            ),),
        )
        for conversation in ("first", "second")
    )
    return BenchmarkBundle(dataset, "revision", "checksum", cases)


def _payload(name: str = "sample", count: int = 1) -> dict[str, Any]:
    return {
        "name": name,
        "inputs": {"rows": [{"id": index, "text": name} for index in range(count)]},
        "evidence": {"expected_count": count, "private_label": "EVALUATOR_ONLY"},
        "parameters": {},
    }


def _record(path: str, **overrides: Any) -> dict[str, Any]:
    return {
        "path": path, "status": "ready", "query": "map", "split": "train",
        "dataset": "dataset-a", "conversation": "first", **overrides,
    }


def _collection(
    directory: Path,
    payloads: dict[str, dict[str, Any]],
    records: list[dict[str, Any]],
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        (directory / name).write_text(json.dumps(payload), encoding="utf-8")
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({"samples": records}), encoding="utf-8")
    return manifest


def test_prepare_reuses_bundle_and_separates_inputs_from_evidence(tmp_path: Path) -> None:
    bundle = _bundle()
    write_bundle(bundle, tmp_path / "bundle")
    inputs = {"rows": [{"text": "captured", "tags": ["original"]}]}
    checks = [{"id": "fact", "criterion": "Retain fact",
               "source_event_ids": ["first-event"], "required": True}]
    sample = prepare_sample(
        tmp_path / "bundle", conversation="first", name="sample", inputs=inputs,
        checks=checks, parameters={"limit": 3},
    )
    assert isinstance(sample, EvaluationSample)
    assert sample.inputs == inputs
    assert sample.parameters == {"limit": 3}
    assert sample.evidence["source_events"] == [asdict(bundle.cases[0].events[0])]
    assert sample.evidence["qa_references"] == [asdict(bundle.cases[0].questions[0])]
    assert sample.evidence["provenance"]["dataset_revision"] == bundle.dataset_revision
    assert sample.evidence["provenance"]["dataset_sha256"] == bundle.dataset_sha256
    assert "EVALUATOR_ONLY" not in json.dumps(sample.inputs)
    inputs["rows"][0]["tags"].append("changed")
    checks[0]["criterion"] = "changed"
    assert sample.inputs["rows"][0]["tags"] == ["original"]
    assert sample.evidence["checks"][0]["criterion"] == "Retain fact"
    with pytest.raises(ValueError, match="unknown conversation"):
        prepare_sample(bundle, conversation="missing", name="x", inputs={}, checks=[])


def test_load_accepts_arbitrary_evidence_and_named_inputs(tmp_path: Path) -> None:
    payload = _payload()
    payload["inputs"]["state"] = [{"id": 7}]
    payload["inputs"]["generation"] = 3
    payload["parameters"] = {"question": "caller question"}
    manifest = _collection(tmp_path, {"ready.json": payload}, [_record("ready.json")])
    sample = load_sample(tmp_path / "ready.json")
    assert sample.evidence == payload["evidence"]
    samples, report = load_samples(manifest, query="map", dataset="dataset-a", split="train")
    assert samples[0].inputs == payload["inputs"]
    assert samples[0].parameters == payload["parameters"]
    assert samples[0].evidence["provenance"] == {
        "dataset": "dataset-a", "conversation": "first", "query": "map", "split": "train",
    }
    assert report["ready_count"] == 1


def test_selection_excludes_pending_and_other_datasets_queries_splits(tmp_path: Path) -> None:
    ready = _record("ready.json")
    pending = _record("not-created.json", status="awaiting_capture")
    excluded = [
        _record("not-created.json", dataset="dataset-b"),
        _record("not-created.json", query="other"),
        _record("not-created.json", split="held-out"),
    ]
    manifest = _collection(tmp_path, {"ready.json": _payload()}, [ready, pending, *excluded])
    samples, report = load_samples(manifest, query="map", dataset="dataset-a", split="train")
    assert [sample.name for sample in samples] == ["sample"]
    assert report["ready"] == [ready]
    assert report["awaiting_capture"] == [pending]
    assert report["awaiting_capture_count"] == 1
    assert report["not_selected"] == excluded


@pytest.mark.parametrize("field", ["dataset", "conversation", "query", "split"])
def test_conflicting_provenance_is_rejected(tmp_path: Path, field: str) -> None:
    payload = _payload()
    payload["evidence"]["provenance"] = {field: "unrelated"}
    manifest = _collection(tmp_path, {"ready.json": payload}, [_record("ready.json")])
    with pytest.raises(ValueError, match="provenance"):
        load_samples(manifest, query="map")


@pytest.mark.parametrize("field", ["source_events", "qa_references"])
def test_generic_loader_does_not_interpret_task_evidence(tmp_path: Path, field: str) -> None:
    payload = _payload()
    payload["evidence"][field] = [{"sample_id": "second"}]
    manifest = _collection(tmp_path, {"ready.json": payload}, [_record("ready.json")])
    samples, _ = load_samples(manifest, query="map")
    assert samples[0].evidence[field] == [{"sample_id": "second"}]


def test_malformed_generic_inputs_and_manifest_references(tmp_path: Path) -> None:
    payload = _payload()
    payload["inputs"] = {"rows": {"not": "row-list"}}
    manifest = _collection(tmp_path, {"ready.json": payload}, [_record("ready.json")])
    with pytest.raises(ValueError, match="record lists"):
        load_samples(manifest, query="map")
    manifest = _collection(tmp_path, {}, [_record("missing.json")])
    with pytest.raises(FileNotFoundError):
        load_samples(manifest, query="map")
    manifest = _collection(tmp_path, {}, [_record("missing.json", status="typo")])
    with pytest.raises(ValueError, match="unknown sample status"):
        load_samples(manifest, query="map")


def test_duplicate_selected_names_are_rejected(tmp_path: Path) -> None:
    manifest = _collection(tmp_path, {"ready.json": _payload()}, [_record("ready.json")] * 2)
    with pytest.raises(ValueError, match="unique"):
        load_samples(manifest, query="map")


def test_factory_selects_explicit_queries_and_isolates_scorers(tmp_path: Path) -> None:
    manifest = _collection(tmp_path, {"a.json": _payload("a"), "b.json": _payload("b", 2)}, [
        _record("a.json"),
        _record("b.json", dataset="dataset-b", query="reduce"),
    ])
    map_query = QueryExpr("map-test")
    other_query = QueryExpr("reduce-test")
    first_score = Mock(return_value={"quality": 0.25})
    second_score = Mock(return_value={"count": 2.0})
    report: list[dict[str, Any]] = []
    provider = make_evaluator({
        map_query: {"manifest": manifest, "query": "map", "dataset": "dataset-a",
                    "score": first_score, "metric": "quality"},
        ("reduce-node", "maintenance"): {
            "manifest": manifest, "query": "reduce", "dataset": "dataset-b",
            "score": second_score, "metric": "count",
        },
    }, report=report)
    first = provider(CompilationQuery(map_query, "map-node", "initial"))
    second = provider(CompilationQuery(other_query, "reduce-node", "maintenance"))
    assert isinstance(first, SampleEvaluation) and isinstance(second, SampleEvaluation)
    assert first.samples[0].name == "a" and second.samples[0].name == "b"
    assert first.score is first_score and second.score is second_score
    assert first.metric == "quality" and second.metric == "count"
    first.samples[0].inputs["rows"][0]["text"] = "mutated"
    reloaded = provider(CompilationQuery(map_query, "map-node", "initial"))
    assert reloaded is not None
    assert reloaded.samples[0].inputs["rows"][0]["text"] == "a"
    assert provider(CompilationQuery(other_query, "reduce-node", "initial")) is None
    assert [r["dataset"] for r in report] == ["dataset-a", "dataset-b", "dataset-a"]
    first_score.assert_not_called()
    second_score.assert_not_called()


def test_pending_only_and_ambiguous_bindings_fail_explicitly(tmp_path: Path) -> None:
    manifest = _collection(tmp_path, {}, [_record("future.json", status="awaiting_capture")])
    query = QueryExpr("test")
    task = CompilationQuery(query, "node", "initial")
    binding = {"manifest": manifest, "query": "map", "score": Mock(), "metric": "quality"}
    report: list[dict[str, Any]] = []
    provider = make_evaluator({query: binding}, report=report)
    with pytest.raises(ValueError, match="no ready samples.*1 awaiting_capture"):
        provider(task)
    assert report[0]["ready_count"] == 0
    assert report[0]["awaiting_capture_count"] == 1
    provider = make_evaluator({query: binding, ("node", "initial"): binding}, report=[])
    with pytest.raises(ValueError, match="both expression"):
        provider(task)


def test_capture_copies_frames_and_avoids_recursive_or_nested_capture() -> None:
    child = QueryExpr("child")
    outer = QueryExpr("outer", inputs=(child,))

    class Adapter:
        def execute(self, query: QueryExpr, inputs: dict[str, Any]) -> Any:
            if query.inputs:
                return self.execute(query.inputs[0], inputs)
            inputs["rows"].iloc[0]["tags"].append("runtime")
            return "result"

    adapter = Adapter()
    original = adapter.execute
    frame = pd.DataFrame({
        "id": pd.array([2**53 + 1], dtype="Int64"),
        "at": [pd.Timestamp("2026-11-28T10:00:00+08:00")],
        "tags": [["original"]],
    }, index=pd.Index([7], name="source"))
    with capture_inputs(adapter) as captured:
        with pytest.raises(ValueError, match="already active"):
            with capture_inputs(adapter):
                pytest.fail("nested capture must not start")
        assert adapter.execute(outer, {"rows": frame, "generation": 3}) == "result"
    assert adapter.execute == original
    assert len(captured) == 1 and captured[0].query == outer
    copied = captured[0].inputs["rows"]
    assert copied.iloc[0]["tags"] == ["original"]
    assert frame.iloc[0]["tags"] == ["original", "runtime"]
    assert copied.dtypes.equals(frame.dtypes) and copied.index.equals(frame.index)
    sample = prepare_sample(_bundle(), conversation="first", name="captured",
                            inputs=captured[0].inputs, checks=[])
    rows = sample.inputs["rows"]
    assert isinstance(rows, FrameRecords)
    assert sample.inputs["generation"] == 3
    copied.iloc[0]["tags"].append("caller")
    assert rows[0]["tags"] == ["original"]
    assert rows.frame.iloc[0]["tags"] == ["original"]
    assert rows[0]["at"] == frame.iloc[0]["at"]
    assert rows[0]["id"] == 2**53 + 1
    pd.testing.assert_index_equal(rows.frame.index, frame.index)


def test_capture_copies_record_metadata_and_restores_after_error() -> None:
    class Adapter:
        def execute(self, query: QueryExpr, inputs: dict[str, Any]) -> Any:
            inputs["rows"][0]["tags"].append("runtime")
            raise RuntimeError("execution failed")

    adapter = Adapter()
    original = adapter.execute
    records = FrameRecords(pd.DataFrame({"tags": [["original"]]}))
    captured: list[CapturedExecution] = []
    with pytest.raises(RuntimeError, match="execution failed"):
        with capture_inputs(adapter) as captured:
            adapter.execute(QueryExpr("test"), {"rows": records})
    assert adapter.execute == original
    assert captured[0].inputs["rows"][0]["tags"] == ["original"]
    assert captured[0].inputs["rows"].frame.iloc[0]["tags"] == ["original"]
    with capture_inputs(adapter) as later:
        pass
    assert not later


def test_capture_observes_normal_add_without_changing_runtime_state() -> None:
    from agent_memory import Log, Memory
    from agent_memory.adapters.docetl.adapter import DocetlAdapter

    class PlainMemory(Memory):
        log = Log({"x": "integer"})
        view = log.assign(y=5)

    adapter = DocetlAdapter()
    memory = PlainMemory(adapter=adapter)
    with capture_inputs(adapter) as calls:
        memory.add({"x": 1})
    assert [call.query.op for call in calls] == ["assign"]
    frame, = calls[0].inputs.values()
    assert frame["x"].tolist() == [1]
    memory.add({"x": 2})
    assert frame["x"].tolist() == [1]
    frame.loc[:, "x"] = 99
    assert memory._runtime._state["view"]["x"].tolist() == [1, 2]


@pytest.fixture
def offline_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "canned-endpoint")

    def priced(response: Any) -> float:
        response._completion_cost = 0.125
        return response._completion_cost

    monkeypatch.setattr("docetl.operations.utils.api.completion_cost", priced)
    with patch("docetl.operations.utils.api.cache", nullcontext(Mock(get=lambda _: None))):
        yield


def test_complete_pipeline_uses_existing_evaluation_and_mocked_model(
    tmp_path: Path, offline_model: None,
) -> None:
    relation = Relation(QueryExpr("materialized_view", params={
        "name": "rows", "columns": ("id", "text"),
    }))
    query = relation.sem_map(
        input_cols=["text"], instruction="Summarize {text}", output_cols=["summary"],
    ).expr
    manifest = _collection(tmp_path, {
        "a.json": _payload("a", 1), "b.json": _payload("b", 2),
    }, [_record("a.json"), _record("b.json", conversation="second"),
        _record("future.json", status="awaiting_capture")])
    seen: list[str] = []

    def score(sample: EvaluationSample, rows: list[dict[str, Any]]) -> dict[str, Any]:
        assert isinstance(sample, EvaluationSample)
        assert len(rows) == sample.evidence["expected_count"]
        assert all(row["summary"] == "ok" and row["text"] == sample.name for row in rows)
        seen.append(sample.name)
        return {"quality": 1.0, "eligible": True}

    report: list[dict[str, Any]] = []
    provider = make_evaluator({query: {
        "manifest": manifest, "query": "map", "score": score, "metric": "quality",
    }}, report=report)
    evaluation = provider(CompilationQuery(query, "mapped", "initial"))
    assert isinstance(evaluation, SampleEvaluation)
    before = deepcopy(evaluation.samples)
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        config = build_docetl_adapter(endpoint.base_url).export_pipeline(query)
        config["pipeline"]["output"]["path"] = str(tmp_path / "result.json")
        path = tmp_path / "query.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        node = AdaptedCandidate(str(path))
        assert evaluation.evaluate(node, 1) == (0.1875, 1.0)
        assert len(endpoint.requests) == 3
        assert "EVALUATOR_ONLY" not in json.dumps(endpoint.requests)
    assert seen == ["a", "b"]
    assert evaluation.samples == before
    assert node.sample_operation_inputs is not None
    assert node.evaluation_report is not None
    assert node.result_path is not None
    assert node.eligible and list(node.sample_operation_inputs) == ["a", "b"]
    assert [r["sample"] for r in node.evaluation_report] == ["a", "b"]
    assert report[0]["ready_count"] == 2 and report[0]["awaiting_capture_count"] == 1
    assert len(json.loads(Path(node.result_path).read_text())) == 1
