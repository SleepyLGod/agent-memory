"""DocETL execution adapter: the runtime's logical query expressions, run on DocETL."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import json
from typing import Any

from agent_memory.adapters.algebraic_aggregates import (
    execute_aggregate_finalize,
    execute_aggregate_state,
    execute_aggregate_state_update,
)
from agent_memory.adapters.docetl import relational
from agent_memory.adapters.docetl.context import (
    DocetlExecutionConfig,
    DocetlExecutionContext,
    default_docetl_model,
)
from agent_memory.adapters.docetl.sem_flat_map import execute_sem_flat_map
from agent_memory.adapters.docetl.grouping import execute_groupby, execute_reduce
from agent_memory.adapters.docetl.maintenance import execute_composable, execute_stateful
from agent_memory.adapters.stateful import finalize_stateful
from agent_memory.adapters.docetl.sem_filter import execute_sem_filter
from agent_memory.adapters.docetl.sem_join import execute_sem_join
from agent_memory.adapters.docetl.sem_map import execute_sem_map
from agent_memory.adapters.docetl.sem_topk import execute_sem_topk
from agent_memory.adapters.docetl.sources import execute_log, execute_materialized_view
from agent_memory.adapters.docetl.window import (
    execute_count_window,
    execute_process_window,
    execute_window_source,
)
from agent_memory.policy.logical import QueryExpr
from agent_memory.tracing.semantic import (
    query_digest,
    semantic_trace_scope,
    write_compact_operator_trace,
)

Handler = Callable[[QueryExpr, Mapping[str, Any]], Any]


@dataclass
class DocetlAdapter:
    """Execution adapter that lowers each operator onto a DocETL operation class."""

    model: str = field(default_factory=default_docetl_model)
    config: DocetlExecutionConfig = field(default_factory=DocetlExecutionConfig)
    _context: DocetlExecutionContext = field(init=False, repr=False)
    _handlers: dict[str, Handler] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize the (lazy) engine context and the operator registry."""

        self._context = DocetlExecutionContext(model=self.model, config=self.config)
        self._handlers = self._build_handlers()

    @property
    def maintenance_execution_fingerprint(self) -> str:
        """Identify the configuration a checkpoint was built under.

        Stored with the state and compared on restore: when a setting that can change a decision has
        moved, the checkpoint is refused instead of resumed. That covers the engine, model, endpoint,
        sampling knobs and the join resolver; concurrency and tracing only change how a decision is
        reached and therefore not included. `backend=docetl` makes a LOTUS checkpoint never match.
        """

        settings = {
            "backend": "docetl",
            "model": self.model,
            "lm_api_base": self.config.lm_api_base or "",
            "skip_on_error": self.config.skip_on_error,
            "enable_cache": self.config.enable_cache,
            "sem_join_topk_method": self.config.sem_join_topk_method,
            "litellm_completion_kwargs": dict(self.config.litellm_completion_kwargs),
        }
        if self.config.output_mode is not None:
            settings["output_mode"] = self.config.output_mode
        if self.config.model_deployments:
            settings["model_deployments"] = list(self.config.model_deployments)
        if self.config.embedding_model_list:
            settings["embedding_model_list"] = list(self.config.embedding_model_list)
        payload = json.dumps(
            settings, sort_keys=True, separators=(",", ":"), default=str
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    def execute(self, query: QueryExpr, inputs: Mapping[str, Any]) -> Any:
        """Dispatch to the registered lowering. Frame in, frame out, as `ExecutionAdapter.execute` defines it."""

        handler = self._handlers.get(query.op)
        if handler is None:
            raise NotImplementedError(
                f"DocETL adapter does not implement QueryExpr op {query.op!r} yet "
                f"(supported: {sorted(self._handlers)})."
            )
        return self._execute_traced(query, inputs, handler)

    def export_pipeline(self, query: QueryExpr) -> dict[str, Any]:
        """Export a query for the experimental named-input DocETL graph."""
        from .graph_export import export_pipeline

        return export_pipeline(query, self._context)

    def supported_ops(self) -> frozenset[str]:
        """Return the operators this adapter can currently execute."""


        return frozenset(self._handlers)

    def _build_handlers(self) -> dict[str, Handler]:
        """Return the operator registry."""

        return {
            "log": lambda query, inputs: execute_log(inputs),
            "materialized_view": execute_materialized_view,
            "window_source": lambda query, inputs: execute_window_source(inputs),
            "count_window": lambda query, inputs: execute_count_window(
                query, inputs, self.execute
            ),
            "process_window": lambda query, inputs: execute_process_window(
                query, inputs, self.execute
            ),
            "sem_filter": lambda query, inputs: execute_sem_filter(
                query, inputs, self.execute, self._context
            ),
            "sem_map": lambda query, inputs: execute_sem_map(
                query, inputs, self.execute, self._context
            ),
            "sem_flat_map": lambda query, inputs: execute_sem_flat_map(
                query, inputs, self.execute, self._context
            ),
            "sem_join": lambda query, inputs: execute_sem_join(
                query, inputs, self.execute, self._context
            ),
            "sem_topk": lambda query, inputs: execute_sem_topk(
                query, inputs, self.execute, self._context
            ),
            "select": self._relational(relational.execute_select),
            "limit": self._relational(relational.execute_limit),
            "alias": self._relational(relational.execute_alias),
            "assign": self._relational(relational.execute_assign),
            "filter": self._relational(relational.execute_filter),
            "group_by": self._relational(relational.execute_group_by),
            "let": self._relational(relational.execute_let),
            "concat": self._relational(relational.execute_concat),
            "union": self._relational(relational.execute_union),
            "union_by_name": self._relational(relational.execute_union_by_name),
            "subtract": self._relational(relational.execute_subtract),
            "join": self._relational(relational.execute_join),
            "drop_duplicates": self._relational(relational.execute_drop_duplicates),
            "array_agg": self._relational(relational.execute_array_agg),
            "min": self._relational(relational.execute_min),
            "flatten": self._relational(relational.execute_flatten),
            "explode": self._relational(relational.execute_explode),
            "unnest": self._relational(relational.execute_unnest),
            "array_cat": self._relational(relational.execute_array_cat),
            "sem_groupby": lambda q, i: execute_groupby(q, i, self.execute, self._context),
            "sem_agg": lambda q, i: execute_reduce(q, i, self.execute, self._context),
            "agg": lambda q, i: relational.execute_agg(q, i, self.execute, self._context),
            "aggregate_state": self._relational(execute_aggregate_state),
            "aggregate_state_update": self._relational(execute_aggregate_state_update),
            "aggregate_finalize": self._relational(execute_aggregate_finalize),
            "semantic_composable_update": lambda q, i: execute_composable(q, i, self.execute, self._context),
            "semantic_stateful_update": lambda q, i: execute_stateful(q, i, self.execute, self._context),
            "semantic_stateful_finalize": self._relational(finalize_stateful),
        }

    def _relational(self, run: Callable[..., Any]) -> Handler:
        """Bind a deterministic lowering that recurses through this adapter's dispatch."""

        return lambda query, inputs: run(query, inputs, self.execute)

    def _execute_traced(
        self,
        query: QueryExpr,
        inputs: Mapping[str, Any],
        handler: Handler,
    ) -> Any:
        """Execute one operator and emit its trace event."""

        with semantic_trace_scope(
            semantic_trace_snapshot_mode=self.config.semantic_trace_snapshot_mode,
        ):
            result = handler(query, inputs)
            write_compact_operator_trace(
                self.config.trace_dir(),
                operator=query.op,
                event_type="operator_result",
                output_frame=result,
                payload={
                    "query_digest": query_digest(query),
                    "params": dict(query.params),
                    "input_count": len(query.inputs),
                },
            )
        return result
