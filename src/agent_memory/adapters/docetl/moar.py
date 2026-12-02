"""Evaluate exported AM pipelines as DocETL MOAR candidates."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from am_docetl_runner import AdaptedDSLRunner
from am_docetl_runner.embeddings import rebind_embedding_api
from docetl.moar.Node import Node

from .frame_result import bind_frame_result, restore_frame_result
from .records import FrameRecords, PipelineInput
from .relational import _json_default
from .moar_graph import CandidateGraph
from .pricing import CostAudit, VERIFIED_ON, register_prices


def _run_candidate(
    node: Node, max_threads: int | None, config: dict | None = None,
    *, inputs: Mapping[str, PipelineInput] | None = None,
) -> float:
    # MOAR treats -1 as an unscorable run, including a failed retry.
    node.cost = -1.0
    node.sample_result = []
    if isinstance(node, AdaptedCandidate):
        node.operation_inputs = {}
        node.execution_spend = 0.0
        node.execution_cost_complete = True
    if not node.result_path:
        raise ValueError("MOAR evaluation requires a pipeline output path")
    # DocETL normalizes configs in place (e.g. Reduce.reduce_key). The plan
    # MOAR later rewrites must still be the exact plan that was exported.
    path = Path(node.result_path)
    runner = None
    audit = None
    error: Exception | None = None
    execution_succeeded = False
    try:
        register_prices()
        audit = CostAudit()
        def attach(api: Any) -> None:
            audit.attach(api)
            if isinstance(node, AdaptedCandidate) and node.embedding_models is not None:
                rebind_embedding_api(api, models=node.embedding_models)

        executable = CandidateGraph(node.parsed_yaml if config is None else config).executable()
        runner = AdaptedDSLRunner(
            executable,
            max_threads=max_threads,
            capture_inputs=isinstance(node, AdaptedCandidate) and node.capture_inputs,
            on_api=attach,
        )
        source = (bind_frame_result(runner, inputs)
                  if inputs is not None or "am_frame_result" in executable else None)
        rows, _ = runner.run()
        if source is not None:
            rows = FrameRecords(restore_frame_result(rows, source, executable["am_frame_result"]))
        audit.verify(runner.total_cost)
        execution_succeeded = True
    except Exception as exc:
        error = exc
        raise
    finally:
        known = audit.known_cost if audit is not None else 0.0
        complete = audit.complete if audit is not None else True
        if isinstance(node, AdaptedCandidate):
            node.execution_spend = known
            node.execution_cost_complete = complete
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".cost.json").write_text(
                json.dumps(
                    {
                        "prices_verified_on": VERIFIED_ON,
                        "reported_total_usd": runner.total_cost
                        if runner is not None
                        else 0.0,
                        "known_cost_usd": known,
                        "cost_complete": complete,
                        "execution_succeeded": execution_succeeded,
                        "calls": audit.records if audit is not None else [],
                        "error": type(error).__name__ if error is not None else None,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except OSError as audit_error:
            if error is None:
                raise
            error.add_note(f"Could not save cost audit: {type(audit_error).__name__}")
    assert runner is not None
    serialized = json.dumps(rows, ensure_ascii=False, default=_json_default)
    path.write_text(serialized, encoding="utf-8")
    node.sample_result = json.loads(serialized)[:1]
    node.cost = runner.total_cost
    if isinstance(node, AdaptedCandidate):
        node.operation_inputs = runner.operation_inputs
    return node.cost


class AdaptedCandidate(Node):
    """Use the adapted runner when MOAR evaluates this candidate."""

    capture_inputs: bool = False
    operation_inputs: dict
    execution_spend: float = 0.0
    execution_cost_complete: bool = True
    sample_operation_inputs: dict | None = None
    evaluation_report: list | None = None
    eligible: bool = True
    embedding_models: tuple[str, ...] | None = None

    def set_id_to_counter(self) -> int:
        """Change the search-tree ID without renaming candidate-owned artifacts."""
        self.id = self.increment_id_counter()
        return self.id

    def delete(self, selected_node_final_id: int | None = None) -> None:
        """Discard from search, retaining the plan, result and audit for inspection."""
        if self.parent and self in self.parent.children:
            self.parent.children.remove(self)
        self.parent = None
        self.children = []
        self.operation_inputs = {}

    def execute_plan(self, max_threads: int | None = None) -> float:
        """Publish the complete result for scoring and return its execution cost."""
        return _run_candidate(self, max_threads)
