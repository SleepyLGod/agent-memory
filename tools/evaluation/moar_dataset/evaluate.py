"""Bind explicit compilation queries to samples and caller-owned scoring."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

from agent_memory.adapters.docetl.compiled import CompilationQuery
from agent_memory.adapters.docetl.moar_evaluation import EvaluationSample, SampleEvaluation
from agent_memory.policy.logical import QueryExpr

from .prepare import load_samples


def make_evaluator(
    bindings: Mapping[QueryExpr | tuple[str, str], Mapping[str, Any]],
    *,
    report: list[dict[str, Any]],
) -> Callable[[CompilationQuery], SampleEvaluation | None]:
    """Build the existing MOAR evaluation provider, without a policy registry.

    Each binding contains manifest, query (the collection's query label), score
    and metric, plus optional dataset and split filters. Keys are exact QueryExpr
    values or (CompilationQuery.node_id, CompilationQuery.kind) pairs. Ambiguous
    bindings raise rather than silently choosing a scorer. Reports are appended
    when a selected query is requested, including excluded pending records.
    """
    bindings = {key: dict(value) for key, value in bindings.items()}

    def evaluation(task: CompilationQuery) -> SampleEvaluation | None:
        keys = [key for key in (task.query, (task.node_id, task.kind)) if key in bindings]
        if len(keys) > 1:
            raise ValueError("query matches both expression and compilation-location bindings")
        if not keys:
            return None
        config = bindings[keys[0]]
        score = config["score"]
        if not callable(score):
            raise TypeError("score must be a callable accepting (sample, rows)")
        score = cast(Callable[[EvaluationSample, list[dict[str, Any]]], dict[str, Any]], score)
        samples, selection = load_samples(
            config["manifest"], query=config["query"],
            dataset=config.get("dataset"), split=config.get("split"),
        )
        report.append({**selection, "node_id": task.node_id, "kind": task.kind})
        if not samples:
            raise ValueError(
                f"no ready samples for query {config['query']!r}; "
                f"{selection['awaiting_capture_count']} awaiting_capture"
            )
        return SampleEvaluation(samples, score, config["metric"])

    return evaluation
