"""Bind native Resolve and free-form proposals to explicit AM graph boundaries."""

from copy import deepcopy
import json
from typing import Annotated, Any

from pydantic import Field, Json, WithJsonSchema, model_validator
from am_docetl_runner.outputs import inherit_mode
from docetl.reasoning_optimizer.directives.arbitrary_rewrite import (
    ArbitraryRewriteDirective,
)
from docetl.reasoning_optimizer.directives.agent_utils import AgenticDirectiveRunner
from docetl.reasoning_optimizer.directives.map_to_map_resolve_reduce import (
    MapToMapResolveReduceDirective,
)
from docetl.reasoning_optimizer.directives.map_resolve_to_map_with_categories import (
    MapResolveToMapWithCategoriesDirective,
)
from docetl.reasoning_optimizer.instantiate_schemas import (
    ArbitraryRewriteInstantiateSchema,
)

from .moar_graph import CandidateGraph
from .moar_directives import ACTIVE_EXPANSION
from .relational import _json_default


def resolve_fields(config: dict, map_name: str, reduce_name: str) -> dict:
    """Resolve semantic Map fields, never the adapter's group/row identities."""
    graph = CandidateGraph(config)
    ops = {op["name"]: op for op in graph.optimizer_config["operations"]}
    protected = graph.input_identities()[map_name]
    fields = {
        k: v for k, v in ops[map_name]["output"]["schema"].items() if k not in protected
    }
    keys = ops[reduce_name].get("reduce_key", [])
    keys = [keys] if isinstance(keys, str) else keys
    grouping = {k: fields[k] for k in keys if k in fields}
    return grouping or fields


class MapResolveReduce(MapToMapResolveReduceDirective):
    """Reuse native generation/apply with semantic fields instead of internal IDs."""

    def llm_instantiate(
        self, map_op: dict, reduce_op: dict, *args: Any, **kwargs: Any
    ) -> tuple:
        context = ACTIVE_EXPANSION.get()
        if context is None:
            raise RuntimeError("Resolve proposal requires a current candidate")
        virtual = deepcopy(reduce_op)
        virtual["reduce_key"] = list(
            resolve_fields(context.node.parsed_yaml, map_op["name"], reduce_op["name"])
        )
        return super().llm_instantiate(map_op, virtual, *args, **kwargs)

    def to_string_for_instantiate(self, map_op: dict, reduce_op: dict) -> str:
        return super().to_string_for_instantiate(map_op, reduce_op) + (
            "\nThe keys shown here are semantic fields to normalize, not permission to "
            "change an existing partition or adapter group identity. The actual downstream "
            "Reduce and its dependencies are retained."
        )

    def apply(
        self,
        global_default_model: str,
        ops_list: list[dict],
        map_op_name: str,
        reduce_op_name: str,
        rewrite: Any,
    ) -> list[dict]:
        context = ACTIVE_EXPANSION.get()
        if context is None:
            raise RuntimeError("Resolve proposal requires a current candidate")
        fields = resolve_fields(context.node.parsed_yaml, map_op_name, reduce_op_name)
        if not fields:
            raise ValueError("Map has no semantic fields to resolve")
        native_ops = deepcopy(ops_list)
        original_reduce = next(op for op in ops_list if op["name"] == reduce_op_name)
        next(op for op in native_ops if op["name"] == reduce_op_name)["reduce_key"] = (
            list(fields)
        )
        result = super().apply(
            global_default_model, native_ops, map_op_name, reduce_op_name, rewrite
        )
        result = [
            deepcopy(original_reduce) if op["name"] == reduce_op_name else op
            for op in result
        ]
        resolve = next(op for op in result if op["name"] == rewrite.resolve_name)
        resolve["output"]["schema"] = fields
        protected = CandidateGraph(context.node.parsed_yaml).input_identities()[
            map_op_name
        ]
        keys = original_reduce.get("reduce_key", [])
        keys = [keys] if isinstance(keys, str) else keys
        resolve["am_resolve_partitions"] = sorted(protected.intersection(keys))
        mode = original_reduce.get("output", {}).get("mode")
        if mode is not None:
            inherit_mode(resolve, mode)
        # Insert only on the Reduce branch; other consumers keep the original Map.
        steps = deepcopy(context.node.parsed_yaml["pipeline"]["steps"])
        for step in steps:
            if reduce_op_name in step["operations"]:
                index = step["operations"].index(reduce_op_name)
                step["operations"].insert(index, rewrite.resolve_name)
        return GraphProposal(result, steps, {steps[-1]["name"]: steps[-1]["name"]})


class CategorizedMap(MapResolveToMapWithCategoriesDirective):
    """Keep native category generation and validation, bound to resolved fields."""

    def apply(
        self,
        global_default_model: str,
        ops_list: list[dict],
        map_op_name: str,
        resolve_op_name: str,
        rewrite: Any,
    ) -> list[dict]:
        resolve = next(op for op in ops_list if op["name"] == resolve_op_name)
        if rewrite.category_key not in resolve["output"]["schema"]:
            raise ValueError("category_key must name a resolved output field")
        return super().apply(
            global_default_model, ops_list, map_op_name, resolve_op_name, rewrite
        )


class GraphRewriteSchema(ArbitraryRewriteInstantiateSchema):
    """JSON-text wiring on the wire, parsed native structures for graph replacement."""

    # Strict provider schemas cannot expose open dictionaries. Pydantic still
    # parses and validates their JSON contents before candidate construction.
    steps: Annotated[
        Json[list[dict[str, Any]]], WithJsonSchema({"type": "string"})
    ] | None = Field(
        default=None,
        description="JSON string encoding the complete replacement steps array, using the existing input/inputs and operations format. Use null when all operation names and wiring are unchanged.",
    )
    outputs: Annotated[
        Json[dict[str, str]], WithJsonSchema({"type": "string"})
    ] | None = Field(
        default=None,
        description="JSON string encoding the object mapping old externally visible step results to replacement results. Include the final output and required shared results. Use null together with steps for unchanged wiring.",
    )

    @model_validator(mode="after")
    def paired_wiring(self) -> "GraphRewriteSchema":
        if (self.steps is None) != (self.outputs is None):
            raise ValueError("steps and outputs must be supplied together")
        return self


class GraphProposal(list[dict]):
    """Pass native operations and their declared wiring through MOAR's candidate hook."""

    def __init__(
        self, operations: list[dict], steps: list[dict], outputs: dict[str, str]
    ) -> None:
        super().__init__(operations)
        self.steps = deepcopy(steps)
        self.outputs = dict(outputs)

    def apply_to(self, graph: CandidateGraph) -> dict:
        old = graph.optimizer_config["pipeline"]["steps"]
        return graph.replace_subgraph(
            [s["name"] for s in old], list(self), self.steps, self.outputs
        )


def graph_samples(node: Any) -> list[dict]:
    """Keep each successful evaluation's named operator inputs in its own sample."""
    samples = getattr(node, "sample_operation_inputs", {})
    if samples:
        result = [
            {"sample": name, "operator_inputs": records}
            for name, records in samples.items()
            if records
        ]
    else:
        records = getattr(node, "operation_inputs", {})
        if not records:
            raise ValueError(
                "arbitrary_rewrite needs this candidate's successful input records"
            )
        result = [{"operator_inputs": records}]
    return json.loads(json.dumps(result, default=_json_default))


class ArbitraryGraphRewrite(ArbitraryRewriteDirective):
    """Reuse the native agent and JSON edits, adding the missing graph description."""

    def instantiate(self, *args: Any, **kwargs: Any) -> tuple:
        context = ACTIVE_EXPANSION.get()
        if context is None:
            raise RuntimeError("arbitrary_rewrite requires a current candidate")
        context.check_targets(context.node, self.name, kwargs["target_ops"])
        config = context.node.parsed_yaml
        operations = self._order_ops_by_pipeline_steps(kwargs["operators"], config)
        agent = AgenticDirectiveRunner(
            input_data=graph_samples(context.node),
            agent_llm=kwargs["agent_llm"],
            enable_operator_docs=True,
        )
        prompt = self.to_string_for_instantiate(operations, config) + (
            "\nThe actual graph is given below. Operation-array order is not dataflow. "
            "For structural changes, encode complete steps and outputs as JSON strings "
            "whose contents use this same format. For configuration-only edits, use null "
            "for both. Named external inputs are immutable. "
            "Keep required deterministic assembly and shared results; never add hidden reads. "
            "am_rows performs AM result assembly, not LLM Map. Model choices: "
            + json.dumps(kwargs.get("allowed_model_list", []))
            + "\nEquijoin comparisons use comparison_model, not model. "
            "ParallelMap uses each prompts[].model, otherwise the pipeline default. "
            "Resolve uses comparison_model and resolution_model for its two roles."
            + "\nFor Resolve embedding or automatic blocking, embedding_model must use a configured resource. "
            "Available embedding models: " + json.dumps(context.trace.get("embedding_models", []))
            + "\n"
            + json.dumps(
                {
                    "inputs": list(config["datasets"]),
                    "steps": config["pipeline"]["steps"],
                    "output": config["pipeline"]["steps"][-1]["name"],
                }
            )
        )
        rewrite, history, cost = agent.run_agentic_loop(
            system_prompt="Optimize the complete query using native DocETL operators and explicit dependencies. Read operator documentation when needed.",
            initial_user_message=prompt,
            # Upstream annotates an instance but calls this as a schema class.
            response_schema=GraphRewriteSchema,  # pyright: ignore[reportArgumentType]
        )
        rewritten = self.apply(operations, rewrite)
        if rewrite.steps is None:
            if {op["name"] for op in rewritten} != {op["name"] for op in operations}:
                raise ValueError(
                    "structural rewrite must declare steps and output mappings"
                )
            steps = config["pipeline"]["steps"]
            outputs = {steps[-1]["name"]: steps[-1]["name"]}
        else:
            steps, outputs = rewrite.steps, rewrite.outputs
        messages = [*kwargs.get("message_history", []), *history]
        return GraphProposal(rewritten, steps, outputs), messages, cost
