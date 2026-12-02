"""Offline data-contract tests using only temporary synthetic source fixtures."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import pickle
import socket
import sys
from typing import Any

import pytest

from agent_memory.adapters.docetl.moar_evaluation import EvaluationSample
from agent_memory.evaluation.claude_memory.bindings import event_to_claude_log_row
from agent_memory.tracing.semantic import query_digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.evaluation.moar_dataset import claude_v2
from tools.evaluation.moar_dataset.prepare import load_samples


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    def no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("data preparation must not open a network connection")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    source = [
        {
            "sample_id": name,
            "conversation": {
                "session_1_date_time": "4:04 pm on 20 January, 2023",
                "session_1": [
                    {"dia_id": "D1:1", "speaker": "Jon", "text": "I lost my banker job yesterday."},
                    {"dia_id": "D1:2", "speaker": "Gina", "text": "This is future context."},
                ],
            },
            "qa": [
                {"question": "When?", "answer": "19 January 2023", "evidence": ["D1:1"], "category": 2},
                {"question": "Future?", "answer": "future", "evidence": ["D1:2"], "category": 1},
            ],
        }
        for name in ("conv-26", "conv-30", "conv-41", "conv-42")
    ]
    path = tmp_path / "source.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    digest = sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(claude_v2, "LOCOMO_SHA256", digest)
    return {
        "source_path": str(path), "source_sha256": digest,
        "conversations": [
            {"sample_index": index, "conversation": name, "split": split}
            for index, (name, split) in enumerate([
                ("conv-26", "development"), ("conv-30", "search"),
                ("conv-41", "search"), ("conv-42", "validation"),
            ])
        ],
        "raw_samples": [{
            "name": "banker", "sample_index": 1, "rows": [1, 1],
            "qa_numbers": [1], "coverage": ["role_change", "date"],
            "checks": [{"id": "job", "criterion": "Jon lost his banker job on 19 January.",
                        "source_event_ids": ["D1:1"], "required": True}],
        }],
        "historical": [],
    }


def test_raw_inputs_use_formatter_and_compiled_query_without_future_evidence(
    config: dict[str, Any], tmp_path: Path,
) -> None:
    output = tmp_path / "artifact"
    manifest = claude_v2.prepare(config, output)
    ready = next(r for r in manifest["samples"] if r["status"] == "ready")
    samples, report = load_samples(output / "manifest.json", query=ready["query"], split="search")
    assert report["ready_count"] == 1
    sample = samples[0]
    source = claude_v2.load_locomo_sample(Path(config["source_path"]), sample_index=1)
    expected = {**event_to_claude_log_row(source.events[0]), "metadata": None}
    assert list(sample.inputs.values()) == [[expected]]
    assert [e["event_id"] for e in sample.evidence["source_events"]] == ["D1:1"]
    assert [q["question_id"] for q in sample.evidence["qa_references"]] == ["conv-30:q1"]
    task = next(t for t in claude_v2.compilation_queries(claude_v2.compile_policy(claude_v2.ClaudeMemory))
                if t.kind == "initial" and t.query.op == "sem_flat_map")
    assert ready["query"] == query_digest(task.query)
    assert set(sample.inputs) == set(manifest["queries"][ready["query"]]["input_names"])
    assert sample.evidence["instructions"] == claude_v2._instructions(task.query)
    assert "row-wise extraction" in sample.evidence["source_notes"][0]
    assert manifest["counts"] == {"ready": 1, "awaiting_capture": 12}
    archived_source = output / manifest["source"]["path"]
    assert archived_source.read_bytes() == Path(config["source_path"]).read_bytes()
    assert json.loads((output / "config.json").read_text())["source_path"] == str(archived_source.resolve())
    assert all(r["path"] is None and r["reason"] for r in manifest["samples"]
               if r["status"] == "awaiting_capture")
    assert {r["conversation"]: r["split"] for r in manifest["samples"]} == {
        "conv-26": "development", "conv-30": "search",
        "conv-41": "search", "conv-42": "validation",
    }


def test_future_qa_rejected_before_artifact_write(config: dict[str, Any], tmp_path: Path) -> None:
    config["raw_samples"][0]["qa_numbers"] = [2]
    with pytest.raises(ValueError, match="contained"):
        claude_v2.prepare(config, tmp_path / "artifact")
    assert not (tmp_path / "artifact").exists()


def test_questionless_sample_has_no_fabricated_qa(config: dict[str, Any], tmp_path: Path) -> None:
    config["raw_samples"][0]["qa_numbers"] = []
    config["conversations"] = [config["conversations"][1]]
    config["conversations"][0]["split"] = "custom-split"
    manifest = claude_v2.prepare(config, tmp_path / "artifact")
    ready = manifest["samples"][0]
    payload = json.loads((tmp_path / "artifact" / ready["path"]).read_text(encoding="utf-8"))
    assert payload["evidence"]["qa_references"] == []
    assert ready["split"] == "custom-split"
    assert manifest["counts"] == {"ready": 1, "awaiting_capture": 3}


def test_bad_pin_rejected_without_network(config: dict[str, Any], tmp_path: Path) -> None:
    config["source_sha256"] = "wrong"
    with pytest.raises(ValueError, match="pinned"):
        claude_v2.prepare(config, tmp_path / "artifact")


def test_existing_artifact_preserved(config: dict[str, Any], tmp_path: Path) -> None:
    output = tmp_path / "artifact"
    output.mkdir()
    sentinel = output / "original.txt"
    sentinel.write_text("preserve me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        claude_v2.prepare(config, output)
    assert sentinel.read_text(encoding="utf-8") == "preserve me"


def test_selected_rules_define_pending_queries_and_ports(
    config: dict[str, Any], tmp_path: Path,
) -> None:
    from agent_memory.planner.rules import DifferentialRules

    rules = DifferentialRules(sem_groupby_rule="group-composable", sem_agg_rule="agg-composable")
    tasks = claude_v2.compilation_queries(claude_v2.compile_policy(claude_v2.ClaudeMemory, rules=rules))
    manifest = claude_v2.prepare(config, tmp_path / "artifact", queries=tasks)
    assert set(manifest["queries"]) == {query_digest(task.query) for task in tasks}
    updates = [task for task in tasks if task.query.op == "semantic_composable_update"]
    assert len(updates) == 2
    for task in updates:
        digest = query_digest(task.query)
        expected_ports = set(claude_v2.DocetlAdapter().export_pipeline(task.query)["datasets"])
        assert set(manifest["queries"][digest]["input_names"]) == expected_ports
        assert all(record["status"] == "awaiting_capture" and record["path"] is None
                   for record in manifest["samples"] if record["query"] == digest)
        assert task.node is not None
        assert manifest["queries"][digest]["output_columns"] == list(task.node.output_columns)


def test_historical_inputs_verified_not_used_as_gold(config: dict[str, Any], tmp_path: Path) -> None:
    from agent_memory.planner.differential_policy import PolicyDifferentiator
    from moar_test_support import legacy_topics_spec

    tasks = claude_v2.compilation_queries(PolicyDifferentiator().differentiate(legacy_topics_spec()))
    task = next(t for t in tasks
                if t.kind == "maintenance" and t.query.op == "let")
    digest = query_digest(task.query)
    source = claude_v2.load_locomo_sample(Path(config["source_path"]), sample_index=0)
    names = claude_v2._sources(task.query)
    new_name = next(name for name in names if name.endswith("__inserted"))
    inputs = {task.node_id: [], new_name: [{
        "name": "job", "description": "Jon's former job", "type": "user",
        "body": "Jon lost his banker job yesterday.",
        **event_to_claude_log_row(source.events[0]),
    }]}
    captured = EvaluationSample("D1:1", inputs, {"source_events": [asdict(source.events[0])]})
    raw = tmp_path / "captures.pkl"
    raw.write_bytes(pickle.dumps({digest: [captured]}))
    saved = tmp_path / "selected.json"
    saved.write_text(json.dumps({
        "name": "D1:1", "inputs": inputs,
        "output": [{"body": "HISTORICAL OUTPUT MUST NOT BE GOLD"}],
    }), encoding="utf-8")
    selection = {**config["raw_samples"][0], "name": "history", "sample_index": 0,
                 "capture_index": 0, "capture_query": digest, "event_id": "D1:1",
                 "sample_path": str(saved)}
    config.update(raw_samples=[], historical=[selection], capture_path=str(raw))
    with pytest.raises(ValueError, match="capture query differs"):
        claude_v2.prepare(config, tmp_path / "wrong-query")
    manifest = claude_v2.prepare(config, tmp_path / "artifact", queries=[task])
    ready = manifest["samples"][0]
    payload = json.loads((tmp_path / "artifact" / ready["path"]).read_text(encoding="utf-8"))
    assert payload["inputs"] == inputs
    assert "topics_inputs" not in payload["evidence"]
    assert "complete query's declared task" in payload["evidence"]["source_notes"][0]
    assert payload["evidence"]["instructions"] == claude_v2._instructions(task.query)
    assert "HISTORICAL OUTPUT" not in json.dumps(payload)
    assert ready["capture_ref"]["index"] == 0
    saved.write_text(json.dumps({"name": "D1:1", "inputs": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        claude_v2.prepare(config, tmp_path / "bad-artifact", queries=[task])
