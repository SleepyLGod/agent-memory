"""Prepare source-grounded Claude samples offline; never synthesize Q-prime state."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import pickle
from typing import Any

import pandas as pd

from agent_memory import ClaudeMemory
from agent_memory.adapters.docetl import DocetlAdapter
from agent_memory.adapters.docetl.compiled import CompilationQuery, compilation_queries
from agent_memory.adapters.docetl.records import input_records
from agent_memory.adapters.docetl.moar_evaluation import EvaluationSample
from agent_memory.compilation import compile_policy
from agent_memory.evaluation.bundle import BenchmarkBundle
from agent_memory.evaluation.claude_memory.bindings import event_to_claude_log_row
from agent_memory.evaluation.locomo import (
    LOCOMO_COMMIT, LOCOMO_SHA256, LOCOMO_URL, LocomoBenchmarkSample, load_locomo_sample,
)
from agent_memory.evaluation.types import BenchmarkCase, BenchmarkEvent, BenchmarkQuestion
from agent_memory.planner.serialization import stable_value
from agent_memory.policy.logical import QueryExpr
from agent_memory.policy.schema import output_columns
from agent_memory.tracing.semantic import query_digest

from .claude import validate_evidence
from .prepare import prepare_sample


def _instructions(query: QueryExpr) -> list[str]:
    result = [query.params["instruction"]] if "instruction" in query.params else []
    for child in query.inputs:
        result.extend(_instructions(child))
    return list(dict.fromkeys(result))


def _sources(query: QueryExpr, bound: frozenset[str] = frozenset()) -> dict[str, tuple[str, ...]]:
    if query.op == "materialized_view":
        if query.params["name"] in bound:
            return {}
        return {query.params["name"]: tuple(query.params["columns"])}
    if query.op == "let":
        return {**_sources(query.inputs[0], bound),
                **_sources(query.inputs[1], bound | {query.params["name"]})}
    result = {}
    for child in query.inputs:
        result.update(_sources(child, bound))
    return result


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _selection(
    source: LocomoBenchmarkSample, selection: Mapping[str, Any],
) -> tuple[tuple[BenchmarkEvent, ...], tuple[BenchmarkQuestion, ...]]:
    start, stop = selection["rows"]
    if not 1 <= start <= stop <= len(source.events):
        raise ValueError(f"invalid source block: {selection['rows']}")
    events = source.events[start - 1:stop]
    ids = {event.event_id for event in events}
    numbers = selection.get("qa_numbers", [])
    questions = tuple(q for q in source.questions if q.metadata["question_number"] in numbers)
    if len(questions) != len(set(numbers)):
        raise ValueError("unknown or duplicate QA reference")
    if any(not q.evidence_event_ids or not set(q.evidence_event_ids) <= ids for q in questions):
        raise ValueError("QA evidence must be nonempty and contained in the selected input block")
    return events, questions


def prepare(
    config: Mapping[str, Any], output_dir: Path,
    *, queries: Sequence[CompilationQuery] | None = None,
) -> dict[str, Any]:
    """Write a new artifact from pinned raw rows and explicitly selected captures.

    Historical pickle input must be a trusted local capture. It is only used to
    verify the selected JSON inputs, never as a source of target outputs.
    The caller owns dependencies and any later execution or model configuration.
    Pass the compilation_queries of the Agent-selected rules explicitly; the
    default only compiles Claude's declared rules and never invokes an Agent.
    """
    source_path = Path(config["source_path"])
    source_bytes = source_path.read_bytes()
    actual = sha256(source_bytes).hexdigest()
    if actual != LOCOMO_SHA256 or config["source_sha256"] != LOCOMO_SHA256:
        raise ValueError("source does not match the pinned full LoCoMo dataset")
    if output_dir.exists():
        raise FileExistsError(f"refusing to replace an artifact: {output_dir}")

    tasks = compilation_queries(compile_policy(ClaudeMemory)) if queries is None else tuple(queries)
    by_digest = {query_digest(t.query): t for t in tasks}
    adapter = DocetlAdapter()
    pipelines = {digest: adapter.export_pipeline(task.query) for digest, task in by_digest.items()}
    input_names = {digest: list(pipeline["datasets"]) for digest, pipeline in pipelines.items()}
    columns = {
        digest: list(task.node.output_columns)
        if task.kind == "maintenance" and task.node is not None
        else list(output_columns(task.query))
        for digest, task in by_digest.items()
    }
    extract = next((t for t in tasks if t.kind == "initial" and t.query.op == "sem_flat_map"), None)
    sources, splits = {}, {}
    for item in config["conversations"]:
        index, conversation = item["sample_index"], item["conversation"]
        if index in sources or conversation in splits:
            raise ValueError("conversation selection must not contain duplicates")
        source = load_locomo_sample(source_path, sample_index=index)
        if source.sample_id != conversation:
            raise ValueError("source conversation differs from configured index")
        sources[index], splits[conversation] = source, item["split"]

    historical = config.get("historical", [])
    capture_path = Path(config["capture_path"]) if historical else None
    captures = pickle.loads(capture_path.read_bytes()) if capture_path else {}
    records, payloads = [], []
    for selection in [*config["raw_samples"], *historical]:
        source = sources[selection["sample_index"]]
        events, questions = _selection(source, selection)
        is_capture = "capture_index" in selection
        if is_capture:
            digest = selection["capture_query"]
            if digest not in by_digest:
                raise ValueError("historical capture query differs from supplied compilation")
            task = by_digest[digest]
        else:
            if extract is None:
                raise ValueError("raw messages require the Claude extraction query")
            task = extract
        digest = query_digest(task.query)
        provenance = {
            "query": digest, "dataset": "locomo", "conversation": source.sample_id,
            "split": splits[source.sample_id], "source_rows": selection["rows"],
            "source_sha256": actual,
            "input_origin": "historical_capture" if is_capture else "raw_source",
        }
        if is_capture:
            assert capture_path is not None
            captured = captures[digest][selection["capture_index"]]
            sample_path = Path(selection["sample_path"])
            saved = json.loads(sample_path.read_text(encoding="utf-8"))
            if captured.name != selection["event_id"] or saved["name"] != captured.name:
                raise ValueError("historical capture event does not match its explicit reference")
            recorded_inputs = {
                key: input_records(value) if isinstance(value, pd.DataFrame) else value
                for key, value in captured.inputs.items()
            }
            if saved["inputs"] != recorded_inputs:
                raise ValueError("selected JSON inputs disagree with raw capture")
            if events[-1].event_id != captured.name:
                raise ValueError("historical evidence must end at the captured input event")
            expected = {e.event_id: e for e in events}
            for event in captured.evidence["source_events"]:
                if event["event_id"] not in expected or any(
                    event[key] != getattr(expected[event["event_id"]], key)
                    for key in ("speaker", "text", "timestamp")
                ):
                    raise ValueError("historical source evidence differs from pinned input")
            inputs = saved["inputs"]
            provenance["capture_ref"] = {
                "path": str(capture_path), "sha256": sha256(capture_path.read_bytes()).hexdigest(),
                "query": digest, "index": selection["capture_index"],
                "event_id": captured.name, "sample_path": str(sample_path),
                "sample_sha256": sha256(sample_path.read_bytes()).hexdigest(),
            }
        else:
            bindings = _sources(task.query)
            if len(bindings) != 1:
                raise ValueError("raw extraction must have exactly one source input")
            name, source_columns = next(iter(bindings.items()))
            inputs = {name: [
                {column: event_to_claude_log_row(event).get(column) for column in source_columns}
                for event in events
            ]}
        if set(inputs) != set(input_names[digest]):
            raise ValueError("sample does not bind the compiled query's named inputs")
        if questions:
            bundle = BenchmarkBundle(
                benchmark_id="locomo", dataset_revision=LOCOMO_COMMIT,
                dataset_sha256=LOCOMO_SHA256,
                cases=(BenchmarkCase(case_id=source.sample_id, task_id="locomo",
                                     events=events, questions=questions),),
            )
            sample = prepare_sample(
                bundle, conversation=source.sample_id, name=selection["name"],
                inputs=inputs, checks=selection["checks"],
            )
        else:
            # BenchmarkCase requires real QA; greetings must not acquire fake labels.
            sample = EvaluationSample(selection["name"], inputs, {
                "source_events": [asdict(event) for event in events],
                "qa_references": [], "checks": selection["checks"],
            })
        evidence = dict(sample.evidence)
        evidence.update(
            instructions=_instructions(task.query),
            output_columns=columns[digest],
            required_output_columns=columns[digest],
            query=stable_value(task.query),
            source_notes=[
                ("Assess this complete query's declared task using its actual named inputs. "
                 "Membership, state and catalog outputs are not necessarily Topics rows. "
                 "Generated input rows are data, not gold; historical outputs are excluded."
                 if is_capture else
                 "This is row-wise extraction of candidate memories, not a consolidated "
                 "Topics table. Apply the extraction instruction's inclusion and exclusion "
                 "rules; cross-row consolidation is not required here."),
                *selection.get("source_notes", []),
            ], provenance=provenance,
        )
        validate_evidence(evidence)
        path = f"samples/{selection['name']}.json"
        payloads.append((path, {"name": sample.name, "inputs": sample.inputs,
                                "evidence": evidence, "parameters": dict(sample.parameters)}))
        records.append({"path": path, "status": "ready", **provenance,
                        "coverage": selection["coverage"],
                        "required_checks": sum(c["required"] for c in selection["checks"]),
                        "check_count": len(selection["checks"])})

    for conversation, split in splits.items():
        for digest, task in by_digest.items():
            if task.kind == "retrieval" or task is extract:
                continue
            if not any("prompt" in op for op in pipelines[digest]["operations"]):
                continue
            if any(r["conversation"] == conversation and r["query"] == digest for r in records):
                continue
            records.append({
                "path": None, "status": "awaiting_capture", "query": digest,
                "dataset": "locomo", "conversation": conversation, "split": split,
                "reason": "This query needs its actual execution inputs. Raw dialogue does not "
                          "supply generated rows, membership or state; no model execution was authorized.",
            })
    manifest = {
        "version": 2, "samples": records,
        "source": {"path": "source/locomo10.json", "original_path": str(source_path),
                   "sha256": actual, "url": LOCOMO_URL,
                   "revision": LOCOMO_COMMIT},
        "queries": {query_digest(t.query): {
            "kind": t.kind, "node_id": t.node_id, "op": t.query.op,
            "input_names": input_names[query_digest(t.query)],
            "output_columns": columns[query_digest(t.query)],
            "query": stable_value(t.query),
        } for t in by_digest.values()},
        "counts": dict(Counter(record["status"] for record in records)),
        "ready_input_origins": dict(Counter(r["input_origin"] for r in records if r["status"] == "ready")),
        "split_counts": {split: dict(Counter(r["status"] for r in records if r["split"] == split))
                         for split in sorted(set(splits.values()))},
        "notes": [
            "Preparation only: no model calls, optimizer runs, or quality scores.",
            "Raw samples use the actual compiled extraction Q, not a full Topics Q or Q-prime.",
            "Validation is conversation-disjoint within v2, not claimed historically untouched.",
            "Multiple blocks in one conversation are correlated samples, not independent conversations.",
            "QA references are explicitly selected, evidence-contained audit data, never gold outputs.",
            "Image captions are not in the Claude driver inputs; no check requires their hidden contents.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    archived_source = output_dir / "source" / "locomo10.json"
    archived_source.parent.mkdir()
    with archived_source.open("xb") as handle:
        handle.write(source_bytes)
    for path, payload in payloads:
        _json(output_dir / path, payload)
    _json(output_dir / "config.json", {**config, "source_path": str(archived_source.resolve())})
    _json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    """Prepare one new artifact from an explicit data-only configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(json.loads(args.config.read_text(encoding="utf-8")), args.output)
    print(json.dumps({"output": str(args.output), "counts": manifest["counts"]}))


if __name__ == "__main__":
    main()
