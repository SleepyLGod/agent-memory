"""Lower a supported AM expression to an explicit, data-independent DocETL graph."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from copy import deepcopy
import json
from typing import Any

from agent_memory.adapters import algebraic_aggregates
from agent_memory.adapters.stateful import finalize_stateful
from agent_memory.policy.aggregates import (
    ArrayAggregateSpec,
    AvgAggregateSpec,
    CollectListAggregateSpec,
    CountAggregateSpec,
    MinAggregateSpec,
    SemanticAggregateSpec,
    SumAggregateSpec,
)
from agent_memory.policy.logical import ColumnSpec, QueryExpr, UserQuery
from agent_memory.policy.schema import output_columns, relation_alias
from agent_memory.runtime.window import WINDOW_SOURCE_INPUT

from . import relational
from .columns import declared_outputs, selected_inputs
from .context import DocetlExecutionContext
from .grouping import GROUP_ID_COLUMN, build_group_filter, build_reduce_config
from .moar_calls import validate_parameters
from .prompt import compared_columns
from .sem_filter import build_filter_config
from .sem_flat_map import build_flat_map_config
from .sem_join import _join_params, build_topk_config, build_verdict_config
from .sem_map import build_map_config
from .sem_topk import rank_config, rank_instruction
from .prompt import _verbatim


RELATIONAL_STEPS = {
    name: getattr(relational, f"execute_{name}")
    for name in (
        "select", "limit", "filter", "assign", "flatten", "explode", "unnest",
        "drop_duplicates", "concat", "union", "union_by_name", "subtract",
        "array_cat", "join", "min", "array_agg", "agg",
    )
}
RELATIONAL_STEPS.update(
    aggregate_state=algebraic_aggregates.execute_aggregate_state,
    aggregate_state_update=algebraic_aggregates.execute_aggregate_state_update,
    aggregate_finalize=algebraic_aggregates.execute_aggregate_finalize,
    semantic_stateful_finalize=finalize_stateful,
)

LOCAL_AGGREGATES = {
    cls.__name__: cls
    for cls in (
        ArrayAggregateSpec,
        CollectListAggregateSpec,
        MinAggregateSpec,
    )
}

AGGREGATE_SPECS = LOCAL_AGGREGATES | {
    cls.__name__: cls for cls in (CountAggregateSpec, SumAggregateSpec, AvgAggregateSpec)
}


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def bind_pipeline_parameters(config: dict, parameters: Mapping[str, Any]) -> dict:
    """Bind declared query placeholders, never sample evidence or dataset contents."""
    result = deepcopy(config)
    symbols = result.get("am_parameters", {})
    missing = {spec["name"] for spec in symbols.values()} - parameters.keys()
    if missing:
        raise ValueError(f"missing query parameters: {sorted(missing)}")
    resolved = {
        name: rank_instruction(parameters[spec["name"]], spec["columns"])
        for name, spec in symbols.items()
    }

    def bind(value: Any, *, prompt: bool = False) -> Any:
        if isinstance(value, str):
            for name, spec in symbols.items():
                criteria, _ = resolved[name]
                replacement = _verbatim(criteria, before_a_brace=False) if prompt else criteria
                value = value.replace(spec["token"], replacement)
            return value
        if isinstance(value, list):
            return [bind(item) for item in value]
        if isinstance(value, dict):
            return {key: bind(item, prompt=key.endswith("prompt")) for key, item in value.items()}
        return value

    result["operations"] = bind(result["operations"])
    for op in result["operations"]:
        parameter = op.get("am_query_parameter")
        if parameter is None:
            continue
        _, selected = resolved[parameter]
        if op.get("action") == "rank_inputs":
            op["selected"] = list(selected)
        else:
            op["keys"] = [f"fields[{json.dumps(c)}]" for c in selected]
    return result


def _export_op_defaults(context: DocetlExecutionContext) -> dict:
    defaults = context.with_op_defaults({})
    validate_parameters(context.model, defaults.get("litellm_completion_kwargs", {}),
                        model_deployments=context.config.model_deployments)
    return defaults


def export_pipeline(
    query: QueryExpr, context: DocetlExecutionContext
) -> dict[str, Any]:
    """Emit a bindable config. The input table names are the keys of datasets."""
    defaults = _export_op_defaults(context)
    max_threads = context.config.max_threads
    if type(max_threads) is not int or max_threads < 1:
        raise ValueError("max_threads must be a positive integer")
    ops, steps = [], []
    datasets: dict[str, dict] = {}
    parameters: dict[str, dict] = {}
    reserved = set()

    def reserve(q: QueryExpr) -> None:
        if q.op in {"log", "let", "materialized_view"}:
            reserved.add(q.params.get("name", "log"))
        if q.op == "over" and isinstance(
            history := q.params.get("frame_source"), QueryExpr
        ):
            reserve(history)
        for child in q.inputs:
            reserve(child)

    reserve(query)

    def step(spec: dict, ports: dict[str, str]) -> str:
        name = f"n{len(steps)}_{spec.get('action', spec['type'])}"
        while name in reserved:
            name += "_"
        ops.append({**defaults, **spec, "name": name})
        s: dict[str, Any] = {"name": name, "operations": [name]}
        if spec["type"] in {"am_rows", "am_equijoin"}:
            s["inputs"] = ports
        else:
            (s["input"],) = ports.values()
        steps.append(s)
        return name

    def rows(action: str, ports: dict, **cfg: Any) -> str:
        return step({"type": "am_rows", "action": action, **cfg}, ports)

    def reduce_step(
        groups: str, instruction: str, cols: Sequence[str], declared: Sequence[ColumnSpec]
    ) -> tuple[str, dict]:
        if not cols or not declared:
            raise ValueError("sem_agg requires input and output columns")
        spec, key = build_reduce_config(instruction, cols, declared)
        payload = rows("reduce_inputs", {"groups": groups}, selected=cols, key=key)
        return step(spec, {"source": payload}), {"key": key, "outputs": [c.name for c in declared]}

    def emit(q: QueryExpr, env: dict[str, str]) -> str:
        if q.op in {"semantic_composable_update", "semantic_stateful_update"}:
            from agent_memory.adapters.composable import aggregate_tasks
            from agent_memory.adapters.stateful import state_contract
            from agent_memory.maintenance import maintenance_target
            from agent_memory.planner.serialization import stable_value
            from .maintenance import previous_reduce_config, schema_map_config
            from .maintenance_graph import plan_config

            target = q.inputs[0]
            parent, previous = q.params["parent"], q.params["previous"]
            source_columns = list(output_columns(target.inputs[0]))
            stateful = q.op == "semantic_stateful_update"
            schemas_by_input = {
                parent: source_columns, parent + "__inserted": source_columns,
                parent + "__retracted": source_columns,
                previous: list(q.params["columns"] if stateful else output_columns(target)),
            }
            ports = {name: env.get(name, name) for name in schemas_by_input}
            if target.op == "sem_groupby":
                ports["__group_generation"] = "__group_generation"
            reserved.update(ports)
            for name, ref in ports.items():
                if name not in env:
                    datasets.setdefault(ref, {"type": "memory", "path": []})
            common = {"plan": plan_config(q)}
            if stateful:
                prepared = rows("prepare_state", ports, schemas=schemas_by_input, **common)
                answers = {"prepared": prepared}
                for slot, config in enumerate(q.params["plans"]):
                    task = maintenance_target(target, slot)
                    schema, requirements = state_contract(task, stable_value(config["state_schema"]))
                    payload = rows("state_inputs", {"prepared": prepared}, slot=slot, **common)
                    spec = schema_map_config(str(task.params["instruction"]), requirements, schema)
                    answers[f"answers_{slot}"] = step({**spec, "type": "am_map"}, {"source": payload})
                return rows("publish_state", answers, **common)
            if target.op == "sem_groupby":
                from agent_memory.adapters.composable import matching_columns
                from .maintenance import membership_schema

                prepared = rows("prepare_groups", ports, schemas=schemas_by_input, **common)
                payload = rows("group_membership_inputs", {"prepared": prepared}, **common)
                spec = schema_map_config(
                    "Group the input records according to this criterion:\n" + str(target.params["instruction"]),
                    "", membership_schema(),
                )
                spec["prompt"] += "\n{{ input.constraints }}"
                memberships = step({**spec, "type": "am_map"}, {"source": payload})
                selected = list(target.params["input_cols"])
                scope_key = "__am_partition"
                while scope_key in selected:
                    scope_key += "_"
                tables = {
                    side: rows("group_join_inputs", {"prepared": prepared}, side=side, scope_key=scope_key, **common)
                    for side in ("left", "right")
                }
                ids = matching_columns([*selected, scope_key])
                join = QueryExpr("sem_join", tuple(
                    QueryExpr("materialized_view", params={"name": side, "columns": (*selected, scope_key)})
                    for side in ("left", "right")
                ), {
                    "instruction": target.params["join_instruction"], "on": (scope_key,),
                    "how": "left", "k": 1 if target.params["membership"] == "single" else None,
                    "id_columns": ids,
                })
                matches = emit(join, tables)
                return rows("publish_groups", {
                    "prepared": prepared, "answers": memberships, "matches": matches, **tables,
                }, id_columns=ids, join_columns=list(output_columns(join)), **common)
            prepared = rows("prepare_aggregate", ports, schemas=schemas_by_input, **common)
            answers = {"prepared": prepared}
            reductions = []
            for slot, task in enumerate(aggregate_tasks(target)):
                spec, key = previous_reduce_config(task)
                payload = rows("previous_reduce_inputs", {"prepared": prepared}, slot=slot, key=key, **common)
                port = f"answers_{slot}"
                answers[port] = step(spec, {"source": payload})
                reductions.append({"port": port, "key": key, "outputs": [col.name for col in task.params["output_cols"]]})
            return rows("publish_aggregate", answers, reductions=reductions, **common)
        if q.op == "window_source":
            datasets.setdefault(WINDOW_SOURCE_INPUT, {"type": "memory", "path": []})
            return WINDOW_SOURCE_INPUT
        if q.op == "process_window":
            window, callback = q.inputs
            if window.op != "count_window" or len(window.inputs) != 1:
                raise ValueError("process_window requires a count_window input")
            body = export_pipeline(callback, context)
            if set(body["datasets"]) != {WINDOW_SOURCE_INPUT}:
                raise ValueError("process_window callback must read only its window source")
            source = window.inputs[0]
            return rows(
                "process_window", {"source": emit(source, env)}, columns=list(output_columns(source)),
                window=window.params, body=body, published=list(output_columns(q)),
            )
        if q.op in {"materialized_view", "log"}:
            ref = str(q.params["name"]) if q.op != "log" else "log"
            if ref in env:
                return env[ref]
            datasets.setdefault(ref, {"type": "memory", "path": []})
            return ref
        if q.op == "alias":
            # Join consumes the qualifier; the underlying records are unchanged.
            return emit(q.inputs[0], env)
        if q.op == "let":
            name = q.params["name"]
            bound = emit(q.inputs[0], env)
            if name in env or name in datasets:
                raise ValueError(f"shadowed relation: {name}")
            return emit(q.inputs[1], {**env, name: bound})
        if q.op in {"array_agg", "sem_agg"} and q.inputs[0].op == "over":
            over = q.inputs[0]
            sources = {"emit": over.inputs[0]}
            window = dict(over.params)
            if (history := window.pop("frame_source", None)) is not None:
                if not isinstance(history, QueryExpr):
                    raise TypeError("over frame_source must be a query")
                sources["history"] = history
            ports = {port: emit(source, env) for port, source in sources.items()}
            schemas_by_port = {port: list(output_columns(source)) for port, source in sources.items()}
            if q.op == "array_agg":
                return rows("over_array_agg", ports, schemas=schemas_by_port, window=window, params=q.params)
            selected = q.params.get("input_cols")
            if selected is None:
                selected = [c for c in schemas_by_port.get("history", schemas_by_port["emit"])
                            if c != GROUP_ID_COLUMN]
            groups = rows("window_groups", ports, schemas=schemas_by_port, window=window, selected=selected)
            answers, fields = reduce_step(groups, q.params["instruction"], selected, q.params["output_cols"])
            return rows(
                "restore_windows", {"emit": ports["emit"], "groups": groups, "answers": answers},
                columns=schemas_by_port["emit"], **fields,
            )
        parents = [emit(child, env) for child in q.inputs]
        schemas = [list(output_columns(child)) for child in q.inputs]
        if q.op == "sem_topk":
            (source,), (columns,) = parents, schemas
            parameter = q.params["instruction"]
            binding = {}
            if isinstance(parameter, UserQuery):
                slot = f"query_{len(steps)}"
                token = f"__am_parameter_{slot}__"
                parameters[slot] = {"name": parameter.name, "token": token, "columns": columns}
                binding = {"am_query_parameter": slot}
                q = QueryExpr(q.op, q.inputs, {**q.params, "instruction": token})
            spec, selected = rank_config(q, columns, context.model)
            records = rows("rank_inputs", {"source": source}, selected=selected, **binding)
            ranked = step({**spec, "type": "am_topk", **binding}, {"source": records})
            return rows("restore_rank", {"source": source, "ranked": ranked},
                        columns=columns, k=spec["k"])
        if q.op == "sem_filter":
            (source,) = parents
            (columns,) = schemas
            records = rows("filter_inputs", {"source": source}, columns=columns)
            spec = build_filter_config(q, columns=columns)
            kept = step({**spec, "type": "am_filter"}, {"source": records})
            return rows("restore_filter", {"source": source, "kept": kept}, columns=columns)
        if q.op in {"sem_map", "sem_flat_map"}:
            (source,) = parents
            (columns,) = schemas
            selected = selected_inputs(q, columns)
            projected = rows("map_inputs", {"source": source}, columns=columns, selected=selected)
            flat = q.op == "sem_flat_map"
            build = build_flat_map_config if flat else build_map_config
            mapped = step(build(q, columns=selected), {"source": projected})
            return rows(
                "restore_flat_map" if flat else "restore_map", {"source": source, "answers": mapped},
                columns=columns, outputs=[col.name for col in declared_outputs(q)],
                **({"ordinal_col": q.params.get("ordinal_col")} if flat else {}),
            )
        if q.op == "sem_groupby":
            if q.params.get("independent"):
                from agent_memory.adapters.membership import membership_constraints
                from .maintenance import membership_schema, schema_map_config

                prepared = rows(
                    "membership_inputs", {"source": parents[0]},
                    params=q.params, columns=schemas[0],
                )
                spec = schema_map_config(
                    "Group the input records according to this criterion:\n" + str(q.params["instruction"]),
                    membership_constraints(q), membership_schema(),
                )
                answers = step({**spec, "type": "am_map"}, {"source": prepared})
                return rows(
                    "publish_memberships", {"source": parents[0], "answers": answers},
                    params=q.params, columns=schemas[0],
                )
            if q.params.get("membership") not in (None, "exclusive"):
                raise NotImplementedError("export supports only exclusive grouping")
            if GROUP_ID_COLUMN in schemas[0]:
                raise ValueError("reserved group column in input")
            members = rows(
                "representatives",
                {"source": parents[0]},
                columns=schemas[0],
                selected=q.params["input_cols"],
                partitions=q.params.get("partition_by", ()),
            )
            pairs = rows("pairs", {"members": members})
            edges = step({**build_group_filter(q), "type": "am_filter"}, {"source": pairs})
            return rows("membership", {"members": members, "edges": edges, "source": parents[0]})
        if q.op == "group_by":
            return parents[0]  # Key metadata is consumed by its aggregate.
        local_specs = (
            q.op == "agg" and q.inputs[0].op == "group_by"
            and all(type(a).__name__ in LOCAL_AGGREGATES for a in q.params["aggregates"])
        ) or algebraic_aggregates.is_algebraic_aggregate_query(q)
        if q.op in {"sem_agg", "agg"} and not local_specs:
            child = q.inputs[0]
            keys = list(child.params["keys"]) if child.op == "group_by" else []
            semantic = child.op == "sem_groupby" and not child.params.get("independent")
            extra = {"published": list(output_columns(q))}
            if q.op == "agg":
                aggs = q.params["aggregates"]
                generated = [a for a in aggs if isinstance(a, SemanticAggregateSpec)]
                if not generated or any(
                    not isinstance(a, SemanticAggregateSpec)
                    and type(a).__name__ not in LOCAL_AGGREGATES
                    for a in aggs
                ):
                    raise NotImplementedError(
                        "mixed export requires semantic and supported local aggregates"
                    )
                tasks = [(a.instruction, a.input_cols, a.output_cols) for a in generated]
                extra = dict(
                    aggregates=[
                        None if isinstance(a, SemanticAggregateSpec) else [type(a).__name__, asdict(a)]
                        for a in aggs
                    ],
                    columns=schemas[0],
                    published=list(output_columns(q)),
                )
            else:
                tasks = [(q.params["instruction"], q.params.get("input_cols"), q.params.get("output_cols"))]
            packed = rows(
                "reduce_groups",
                {"source": parents[0]},
                columns=schemas[0],
                keys=keys,
                semantic=semantic,
                partitions=child.params.get("partition_by", ()) if semantic else (),
            )
            ports = {"groups": packed}
            reductions = []
            for i, (instruction, selected, declared) in enumerate(tasks):
                cols = list(schemas[0] if selected is None else selected)
                if declared is None:
                    declared = tuple(ColumnSpec(name=c) for c in cols)
                port = f"answers_{i}"
                ports[port], fields = reduce_step(packed, instruction, cols, declared)
                reductions.append({"port": port, **fields})
            return rows("restore_reduce", ports, reductions=reductions, **extra)
        if q.op == "sem_join":
            p = _join_params(q)
            scope = compared_columns(p.instruction, p.scope(*schemas))
            slots = {}
            for side, src, schema in zip(
                ("left", "right"), parents, schemas, strict=True
            ):
                if side == "left" and p.on:
                    keyed = isinstance(p.on[0], str)
                    slots[side] = rows(
                        "keyed_left_slots" if keyed else "predicate_left_slots",
                        dict(zip(("left", "right"), parents, strict=True)),
                        schemas=schemas,
                        selected=scope.left,
                        **({"keys": p.on} if keyed else {
                            "predicates": p.on, "aliases": [p.left_alias, p.right_alias],
                        }),
                    )
                else:
                    slots[side] = rows(
                        "join_slots",
                        {"source": src},
                        side=side,
                        selected=list(getattr(scope, side)),
                        columns=schema,
                    )
            spec = build_verdict_config(p.instruction, scope=scope)
            if not p.on:
                spec["blocking_conditions"] = ["True"]
            matches = step({**spec, "type": "am_equijoin"}, slots)
            if p.k is not None:
                ranking_inputs = rows(
                    "join_rank_inputs",
                    {"left": parents[0], "right": parents[1], "matches": matches},
                    schemas=schemas,
                    k=p.k,
                    left_cols=scope.left,
                    right_cols=scope.right,
                )
                ranked = step(
                    {**build_topk_config(p.instruction, k=p.k, scope=scope),
                     "type": "am_join_rank", "am_join_k": p.k},
                    {"source": ranking_inputs},
                )
                matches = rows(
                    "restore_join_ranking", {"matches": matches, "answers": ranked}, k=p.k,
                )
            return rows(
                "assemble_join",
                {"left": parents[0], "right": parents[1], "matches": matches},
                schemas=schemas,
                how=p.how,
                id_columns=p.id_columns,
            )
        if q.op in RELATIONAL_STEPS:
            params = dict(q.params)
            extra = {}
            if q.op in {"min", "array_agg", "agg"}:
                child = q.inputs[0]
                if child.op == "sem_groupby":
                    raise NotImplementedError(f"sem_groupby(...).{q.op}(...) is not supported")
                if child.op == "group_by":
                    extra["group_keys"] = child.params["keys"]
            if "aggregates" in params:
                params["aggregates"] = [
                    [type(a).__name__, asdict(a)] for a in params["aggregates"]
                ]
            if q.op == "join":
                relational.validated_join_how(q)
                extra["aliases"] = [relation_alias(child) for child in q.inputs]
            if q.op == "assign":
                # A later assignment can read a column written by an earlier one.
                params["assignments"] = list(params["assignments"].items())
            return rows(
                q.op,
                {f"p{i}": v for i, v in enumerate(parents)},
                schemas=schemas,
                params=params,
                **extra,
            )
        raise NotImplementedError(f"no named graph lowering for {q.op}")

    result = emit(query, {})
    if not steps or result != steps[-1]["name"]:
        rows("identity", {"source": result})
    cfg = context.config.runner_config(context.model)
    result_config = _plain(
        {
            **cfg,
            "named_graph": True,
            "max_threads": max_threads,
            "datasets": datasets,
            "operations": ops,
            **({"am_parameters": parameters} if parameters else {}),
            "pipeline": {**cfg["pipeline"], "steps": steps},
        }
    )
    if context.config.output_mode is not None:
        from am_docetl_runner.outputs import with_output_mode

        result_config = with_output_mode(result_config, context.config.output_mode)
    return result_config
