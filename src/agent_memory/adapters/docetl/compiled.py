"""Prepare DocETL plans once and execute them through the existing AM boundary."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import pandas as pd
import yaml

from agent_memory.planner.differential_policy import DifferentialNode, DifferentiatedPolicy
from agent_memory.planner.retrieval import RetrievalPlan
from agent_memory.planner.serialization import stable_value
from agent_memory.policy.logical import QueryExpr, UserQuery
from agent_memory.policy.schema import output_columns
from agent_memory.runtime.queries import bind_materialized_columns, over_update_query

from .adapter import DocetlAdapter
from .frame_result import bind_frame_result, restore_frame_result, with_frame_result
from .graph_export import bind_pipeline_parameters
from .moar_budget import RequestBudget
from .moar_evaluation import SampleEvaluation, select_candidate
from .moar_graph import CandidateGraph
from .moar_search import AdaptedSearch
from .records import FrameRecords, input_records


@dataclass(frozen=True)
class CompilationQuery:
    """A real executor query and its location, passed to the evaluator provider."""

    query: QueryExpr
    node_id: str
    kind: str
    node: DifferentialNode | None = None


class MOAR:
    """Explicit offline search settings; extra options go to AdaptedSearch unchanged."""

    def __init__(
        self, *, planning_model: str, models: Sequence[str],
        evaluation: Callable[[CompilationQuery], SampleEvaluation | None],
        budget: RequestBudget | None = None, output_dir: str | Path | None = None,
        select: Callable[[AdaptedSearch], Any] = select_candidate,
        **search_options: Any,
    ) -> None:
        self.planning_model = planning_model
        self.models = tuple(models)
        self.evaluation = evaluation
        self.budget = budget
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.select = select
        self.search_options = deepcopy(search_options)


def compilation_queries(policy: DifferentiatedPolicy) -> list[CompilationQuery]:
    """Enumerate actual executor calls, including window bodies and retrieval."""
    result: list[CompilationQuery] = []
    seen: set[QueryExpr] = set()

    def add(q: QueryExpr, node_id: str, kind: str, node: DifferentialNode | None = None) -> None:
        q = bind_materialized_columns(q, policy)
        if q not in seen:
            seen.add(q)
            result.append(CompilationQuery(q, node_id, kind, node))

    for node_id in policy.execution_order:
        node = policy.nodes[node_id]
        if node.execution_kind == "source":
            continue
        if node.execution_kind in {
            "deterministic", "semantic_row", "semantic_state", "relational_state",
            "semantic_fallback",
        }:
            add(node.query, node_id, "initial", node)
        if node.maintenance_query is not None:
            add(node.maintenance_query, node_id, "maintenance", node)
        if node.execution_kind == "process_window":
            add(node.query.inputs[1], node_id, "window_body", node)
        if node.execution_kind in {"over_window", "semantic_over_window"}:
            parent = node.input_node_ids[0]
            add(over_update_query(node, parent, policy.nodes[parent].output_columns), node_id, "window_update", node)
    for name, retrieval in policy.retrieval_queries.items():
        if isinstance(retrieval, RetrievalPlan):
            for node_id in retrieval.execution_order:
                node = retrieval.nodes[node_id]
                if node.execution_kind == "relational":
                    add(node.query, node_id, "retrieval")
        else:
            add(retrieval, name, "retrieval")
    return result


def _match(template: Any, actual: Any, parameters: dict[str, Any]) -> bool:
    if isinstance(template, UserQuery):
        if template.name in parameters:
            return parameters[template.name] == actual
        parameters[template.name] = actual
        return True
    if isinstance(template, QueryExpr):
        return (isinstance(actual, QueryExpr) and template.op == actual.op
                and template.assignment_order == actual.assignment_order
                and _match(template.inputs, actual.inputs, parameters)
                and _match(template.params, actual.params, parameters))
    if isinstance(template, Mapping):
        return (isinstance(actual, Mapping) and template.keys() == actual.keys()
                and all(_match(value, actual[key], parameters) for key, value in template.items()))
    if isinstance(template, tuple):
        return (isinstance(actual, tuple) and len(template) == len(actual)
                and all(_match(a, b, parameters) for a, b in zip(template, actual, strict=True)))
    return template == actual


class CompiledDocetlAdapter:
    """Keep selected plans in memory; execution never invokes the optimizer."""

    def __init__(
        self, policy: DifferentiatedPolicy, adapter: DocetlAdapter,
        plans: Mapping[QueryExpr, dict], report: list[dict],
    ) -> None:
        self._policy = policy
        self._adapter = adapter
        self._plans = {query: with_frame_result(config, query) for query, config in plans.items()}
        self.compilation_report = deepcopy(report)
        self._plan_cost = 0.0

    @property
    def total_cost(self) -> float:
        """Report execution cost across prepared and explicitly unoptimized queries."""
        handle = self._adapter._context._handle
        return self._plan_cost + (handle.total_cost if handle is not None else 0.0)

    def validate_policy(self, policy: DifferentiatedPolicy) -> None:
        """Prevent using plans compiled with different policy/storage declarations."""
        if policy.fingerprint != self._policy.fingerprint:
            raise ValueError("compiled adapter does not match this policy/storage configuration")

    @property
    def maintenance_execution_fingerprint(self) -> str:
        """Extend the existing restore identity without changing the snapshot format."""
        if not self._plans:
            return self._adapter.maintenance_execution_fingerprint
        plans = [(stable_value(q), cfg) for q, cfg in self._plans.items()]
        payload = json.dumps([self._adapter.maintenance_execution_fingerprint, plans], sort_keys=True)
        return sha256(payload.encode()).hexdigest()

    def supported_ops(self) -> frozenset[str]:
        """Preserve the direct adapter's capabilities."""
        return self._adapter.supported_ops()

    def execute(self, query: QueryExpr, inputs: Mapping[str, Any]) -> Any:
        """Bind current data and execute the selected plan, or an unoptimized query."""
        normalized = bind_materialized_columns(query, self._policy)
        for template, plan in self._plans.items():
            parameters: dict[str, Any] = {}
            if not _match(template, normalized, parameters):
                continue
            from am_docetl_runner import AdaptedDSLRunner

            config = bind_pipeline_parameters(plan, parameters)
            for name in config["datasets"]:
                config["datasets"][name] = {"type": "memory", "path": []}
            runner = AdaptedDSLRunner(CandidateGraph(config).executable())
            source = bind_frame_result(runner, {name: inputs[name] for name in config["datasets"]})
            try:
                records, _ = runner.run()
            finally:
                self._plan_cost += runner.total_cost
            if source is not None:
                return restore_frame_result(records, source, config["am_frame_result"])
            if isinstance(records, FrameRecords):
                return records.frame.copy()
            columns = output_columns(normalized)
            return pd.DataFrame([[row[c] for c in columns] for row in records],
                                columns=pd.Index(columns), dtype=object)
        return self._adapter.execute(query, inputs)


def prepare(policy: DifferentiatedPolicy, adapter: DocetlAdapter, options: MOAR) -> CompiledDocetlAdapter:
    """Search explicitly selected queries, sharing one caller-owned budget."""
    isolated = DocetlAdapter(model=adapter.model, config=deepcopy(adapter.config))
    plans: dict[QueryExpr, dict] = {}
    report: list[dict] = []
    directory = options.output_dir
    budget = options.budget
    with budget.install() if budget is not None else nullcontext():
        for task in compilation_queries(policy):
            evaluation = options.evaluation(task)
            entry: dict[str, Any] = {"node_id": task.node_id, "kind": task.kind}
            if evaluation is None:
                report.append({**entry, "status": "not_selected"})
                continue
            config = with_frame_result(isolated.export_pipeline(task.query), task.query)
            for sample in evaluation.samples:
                bind_pipeline_parameters(config, sample.parameters)
            if directory is None:
                directory = Path(mkdtemp(prefix="am-compile-"))
            work = directory / str(len(report))
            work.mkdir(parents=True, exist_ok=False)
            config["pipeline"]["output"]["path"] = str(work / "result.json")
            path = work / "pipeline.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            search = AdaptedSearch(
                str(path), models=options.models, planning_model=options.planning_model,
                sample={name: input_records(value) for name, value in evaluation.samples[0].inputs.items()},
                evaluation=evaluation,
                metric=evaluation.metric, output_dir=str(work / "search"), budget=budget,
                **options.search_options,
            )
            search.search()
            selected = options.select(search)
            if not any(selected is node for node, _ in search.completed_candidates):
                raise ValueError("selected plan has not completed evaluation")
            chosen = CandidateGraph(selected.parsed_yaml).executable()
            for dataset in chosen["datasets"].values():
                dataset["path"] = []
            chosen["pipeline"]["output"].pop("path", None)
            plans[task.query] = chosen
            report.append({**entry, "status": "prepared", "selected": selected.id,
                           "mean_execution_cost": selected.cost, "work_dir": str(work)})
    return CompiledDocetlAdapter(policy, isolated, plans, report)
