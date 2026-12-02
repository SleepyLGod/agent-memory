"""Prepare independent query samples without running a policy or calling a model."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd

from agent_memory.adapters.docetl.moar_evaluation import EvaluationSample
from agent_memory.adapters.docetl.records import FrameRecords
from agent_memory.evaluation.bundle import BenchmarkBundle, read_bundle
from agent_memory.policy.logical import QueryExpr


def _copy_input(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        frame = value.copy(deep=True)
        # pandas deep copies buffers, but not mutable objects inside cells.
        for position, dtype in enumerate(value.dtypes):
            if pd.api.types.is_object_dtype(dtype):
                cells = [deepcopy(cell) for cell in value.iloc[:, position]]
                frame.isetitem(position, pd.Series(cells, dtype=object).array)
        return frame
    if isinstance(value, FrameRecords):
        records = deepcopy(value)
        records.frame = _copy_input(value.frame)
        return records
    return deepcopy(value)


@dataclass(frozen=True)
class CapturedExecution:
    """An outermost adapter execution attempt and its pre-execution inputs."""

    query: QueryExpr
    inputs: Mapping[str, Any]


@contextmanager
def capture_inputs(adapter: Any) -> Iterator[list[CapturedExecution]]:
    """Observe caller-run synchronous executions; never initiate execution.

    Recursive execute calls are suppressed. Re-entering capture on the same
    adapter is rejected, and the original method is restored even on failure.
    Do not share this temporarily instrumented instance with concurrent callers.
    """
    original = adapter.execute
    if getattr(original, "_moar_dataset_capture", False):
        raise ValueError("capture_inputs is already active on this adapter")
    captures: list[CapturedExecution] = []
    active: ContextVar[bool] = ContextVar("moar_dataset_capture", default=False)

    def execute(query: QueryExpr, inputs: Mapping[str, Any]) -> Any:
        if active.get():
            return original(query, inputs)
        token = active.set(True)
        try:
            captures.append(CapturedExecution(
                query, {name: _copy_input(value) for name, value in inputs.items()}
            ))
            return original(query, inputs)
        finally:
            active.reset(token)

    setattr(execute, "_moar_dataset_capture", True)
    with patch.object(adapter, "execute", execute):
        yield captures


def _sample(payload: Mapping[str, Any]) -> EvaluationSample:
    name = payload["name"]
    inputs = payload["inputs"]
    evidence = payload["evidence"]
    parameters = payload.get("parameters", {})
    if not isinstance(name, str) or not name:
        raise ValueError("sample name must be nonempty")
    if not isinstance(inputs, Mapping) or any(
        not isinstance(key, str) or not key
        or not (rows is None or isinstance(rows, (list, pd.DataFrame, str, int, float, bool)))
        or (isinstance(rows, list) and any(not isinstance(row, Mapping) for row in rows))
        for key, rows in inputs.items()
    ):
        raise ValueError("inputs must map dataset names to frames, record lists or JSON scalars")
    if not isinstance(evidence, Mapping) or not isinstance(parameters, Mapping):
        raise ValueError("evidence and parameters must be mappings")
    return EvaluationSample(
        name, {
            key: FrameRecords(_copy_input(rows)) if isinstance(rows, pd.DataFrame)
            else _copy_input(rows)
            for key, rows in inputs.items()
        },
        deepcopy(evidence), deepcopy(parameters),
    )


def prepare_sample(
    bundle: BenchmarkBundle | str | Path,
    *,
    conversation: str,
    name: str,
    inputs: Mapping[str, Any],
    checks: Sequence[Mapping[str, Any]],
    parameters: Mapping[str, Any] | None = None,
) -> EvaluationSample:
    """Attach one bundle case's evidence to caller-supplied named query inputs.

    Inputs must already be appropriate for the selected query; this function
    neither infers maintenance state nor maps QA labels into execution inputs.
    DataFrames become FrameRecords with independent frame metadata.
    """
    if not isinstance(bundle, BenchmarkBundle):
        bundle = read_bundle(Path(bundle))
    case = next((case for case in bundle.cases if case.case_id == conversation), None)
    if case is None:
        raise ValueError(f"unknown conversation {conversation!r}")
    return _sample({
        "name": name,
        "inputs": inputs,
        "evidence": {
            "checks": list(checks),
            "source_events": [asdict(event) for event in case.events],
            "qa_references": [asdict(question) for question in case.questions],
            "provenance": {
                "dataset": bundle.benchmark_id, "conversation": conversation,
                "dataset_revision": bundle.dataset_revision,
                "dataset_sha256": bundle.dataset_sha256,
            },
        },
        "parameters": parameters if parameters is not None else {},
    })


def load_sample(path: str | Path) -> EvaluationSample:
    """Read a ready JSON sample; JSON row lists do not carry pandas metadata."""
    return _sample(json.loads(Path(path).read_text(encoding="utf-8")))


def load_samples(
    manifest: str | Path,
    *,
    query: str,
    dataset: str | None = None,
    split: str | None = None,
) -> tuple[list[EvaluationSample], dict[str, Any]]:
    """Select ready records and explicitly report pending and unselected records."""
    manifest = Path(manifest)
    records = json.loads(manifest.read_text(encoding="utf-8"))["samples"]
    samples: list[EvaluationSample] = []
    report: dict[str, Any] = {
        "manifest": str(manifest), "query": query, "dataset": dataset, "split": split,
        "ready": [], "awaiting_capture": [], "not_selected": [],
    }
    for record in records:
        if (record["query"] != query
                or (dataset is not None and record["dataset"] != dataset)
                or (split is not None and record["split"] != split)):
            report["not_selected"].append(deepcopy(record))
            continue
        status = record["status"]
        if status == "awaiting_capture":
            report["awaiting_capture"].append(deepcopy(record))
            continue
        if status != "ready":
            raise ValueError(f"unknown sample status {status!r}")
        sample = load_sample(manifest.parent / record["path"])
        provenance = {key: record[key] for key in ("dataset", "conversation", "query", "split")}
        evidence = dict(sample.evidence)
        existing = evidence.get("provenance", {})
        if any(key in existing and existing[key] != value for key, value in provenance.items()):
            raise ValueError(f"sample {sample.name!r} provenance disagrees with manifest")
        evidence["provenance"] = {**existing, **provenance}
        samples.append(EvaluationSample(sample.name, sample.inputs, evidence, sample.parameters))
        report["ready"].append(deepcopy(record))
    if len({sample.name for sample in samples}) != len(samples):
        raise ValueError("selected sample names must be unique")
    report["ready_count"] = len(samples)
    report["awaiting_capture_count"] = len(report["awaiting_capture"])
    return samples, report
