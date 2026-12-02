"""Evaluate a candidate on independent named-input samples."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import copy, deepcopy
from contextlib import nullcontext
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .moar import AdaptedCandidate, _run_candidate
from .records import PipelineInput

if TYPE_CHECKING:
    from .moar_budget import RequestBudget


@dataclass(frozen=True)
class EvaluationSample:
    """Query inputs and evaluator-only evidence for one independent execution."""

    name: str
    inputs: Mapping[str, PipelineInput]
    evidence: Mapping[str, Any]
    parameters: Mapping[str, Any] = field(default_factory=dict)


def select_candidate(search: Any) -> Any:
    """Use the experiment's quality-preserving cost selection, without rescoring."""
    baseline_score = next(score for node, score in search.completed_candidates if node is search.root)
    eligible = [(node, score) for node, score in search.completed_candidates
                if node.eligible and score >= baseline_score]
    return min(eligible, key=lambda pair: (pair[0].cost, -pair[1]))[0] if eligible else search.root


class SampleEvaluation:
    """Run and score complete outputs without joining different samples' rows."""

    def __init__(
        self,
        samples: Sequence[EvaluationSample],
        score: Callable[[EvaluationSample, list[dict[str, Any]]], dict[str, Any]],
        metric: str,
    ) -> None:
        if not samples or len({s.name for s in samples}) != len(samples):
            raise ValueError("expected nonempty samples with unique names")
        if not metric:
            raise ValueError("expected a score metric")
        self.samples = deepcopy(tuple(samples))
        self.score = score
        self.metric = metric

    def evaluate(
        self,
        node: AdaptedCandidate,
        max_threads: int | None = None,
        *,
        budget: RequestBudget | None = None,
    ) -> tuple[float, float]:
        """Publish aggregate scores only after every sample executes and scores."""
        node.cost = -1.0
        node.execution_spend = 0.0
        node.execution_cost_complete = True
        node.operation_inputs = {}
        node.sample_operation_inputs = {}
        node.sample_result = []
        node.evaluation_report = []
        node.eligible = False
        if not node.result_path:
            raise ValueError("candidate needs a result path")
        root = Path(node.result_path).with_suffix(".samples")
        root.mkdir(parents=True, exist_ok=True)
        scores: list[float] = []
        costs: list[float] = []
        captures: dict[str, dict] = {}
        error: Exception | None = None
        try:
            for index, sample in enumerate(self.samples):
                from .graph_export import bind_pipeline_parameters

                config = bind_pipeline_parameters(node.parsed_yaml, sample.parameters)
                if set(config["datasets"]) != set(sample.inputs):
                    raise ValueError(
                        f"sample {sample.name!r} does not bind all named inputs"
                    )
                for name in sample.inputs:
                    config["datasets"][name]["path"] = []
                path = root / f"{index:03d}.json"
                config["pipeline"]["output"]["path"] = str(path)
                run = copy(node)
                run.result_path = str(path)
                run.capture_inputs = True
                report: dict[str, Any] = {"sample": sample.name, "output": str(path)}
                node.evaluation_report.append(report)
                try:
                    with budget.stage("execution") if budget else nullcontext():
                        cost = _run_candidate(run, max_threads, config, inputs=sample.inputs)
                    rows = json.loads(path.read_text())
                    with budget.stage("judge") if budget else nullcontext():
                        assessment = self.score(sample, rows)
                    report.update(assessment=assessment, execution_cost=cost)
                    score = assessment[self.metric]
                    if type(score) not in (int, float) or not math.isfinite(score):
                        raise ValueError("evaluator must return a finite numeric score")
                    if type(assessment.get("eligible", True)) is not bool:
                        raise ValueError("evaluator eligibility must be boolean")
                    scores.append(score)
                    costs.append(cost)
                    captures[sample.name] = run.operation_inputs
                    if index == 0:
                        node.sample_result = deepcopy(rows[:1])
                except Exception as exc:
                    report["error"] = type(exc).__name__
                    raise
                finally:
                    node.execution_spend += run.execution_spend
                    node.execution_cost_complete &= run.execution_cost_complete
            # Native initialization reads the declared output path. Publish one
            # complete sample, not a concatenation of independent updates.
            Path(node.result_path).write_text(
                (root / "000.json").read_text(encoding="utf-8"), encoding="utf-8"
            )
            node.sample_operation_inputs = captures
            node.eligible = all(
                r["assessment"].get("eligible", True) for r in node.evaluation_report
            )
            node.cost = sum(costs) / len(costs)
            return node.cost, sum(scores) / len(scores)
        except Exception as exc:
            error = exc
            node.cost = -1.0
            node.sample_result = []
            node.sample_operation_inputs = {}
            raise
        finally:
            try:
                Path(node.result_path).with_suffix(".evaluation.json").write_text(
                    json.dumps(node.evaluation_report, ensure_ascii=False),
                    encoding="utf-8",
                )
            except OSError as audit_error:
                if error is None:
                    raise
                error.add_note(
                    f"Could not save evaluation audit: {type(audit_error).__name__}"
                )
