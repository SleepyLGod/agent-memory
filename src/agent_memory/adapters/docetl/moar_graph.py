"""Adapt native MOAR rewrites to explicit AM execution dependencies.

The optimizer sees native semantic kinds. Executable plans retain checked
operations and deterministic assembly nodes; no business data is read here.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy

from am_docetl_runner.graph import ordered_steps
from am_docetl_runner.outputs import inherit_mode

from .reserved import INDEX_KEY
from .sem_join import CANDIDATE_IDS_COLUMN, GROUP_POSITION_COLUMN, LEFT_ID_COLUMN


_NATIVE = {
    "am_code_map": "code_map",
    "am_code_reduce": "code_reduce",
    "am_code_filter": "code_filter",
    "am_split": "split",
    "am_chunk_sample": "sample",
    "am_chunk_topk": "topk",
    "am_join_rank": "map",
    "am_map": "map",
    "am_resolve": "resolve",
    "am_parallel_map": "parallel_map",
    "am_extract": "extract",
    "am_filter": "filter",
    "am_equijoin": "equijoin",
    "am_topk": "topk",
}
_CHECKED = {value: key for key, value in _NATIVE.items() if value != "sample"}


def _schema(op: dict) -> dict:
    if op["type"] == "am_rows" and op.get("action") == "restore_chunks":
        return op["outputs"]
    return op.get("output", {}).get("schema", {})


def _keys(op: dict) -> set[str]:
    key = op.get("reduce_key", [])
    return {key} if isinstance(key, str) else set(key)


def _contract(op: dict) -> str:
    original: str = op["type"]
    kind = _NATIVE.get(original, original)
    if kind in {"parallel_map", "extract", "code_map"}:
        return "map"
    if kind == "code_filter":
        return "filter"
    if kind == "am_rows" and op.get("action") == "restore_chunks":
        return "map"
    if kind == "am_transform" and op.get("action") == "boolean_filter":
        return "filter"
    return kind


def _produced(operations: list[dict], incoming: dict | None = None) -> dict:
    """Known output declarations, not a proof of query equivalence."""
    fields = dict(incoming or {})
    for op in operations:
        if op["type"] in {"reduce", "code_reduce"}:
            fields = dict(_schema(op))
        elif op["type"] == "am_rows" and op.get("action") != "identity":
            # Assembly owns its output interface. Fields from independent input
            # branches are not a sequential chain of model outputs.
            fields = dict(_schema(op))
        elif _contract(op) != "filter":
            # A strict Filter returns input rows, not its decision schema.
            fields.update(_schema(op))
        for key in op.get("drop_keys", []):
            fields.pop(key, None)
        if op["type"] == "am_transform" and op.get("action") == "boolean_filter":
            fields.pop(op["field"], None)
    return fields


def _check_boundary(required: dict, produced: dict) -> None:
    if any(produced.get(key) != value for key, value in required.items()):
        raise ValueError("replacement lacks required output fields or types")


def _identities(op: dict, inputs: dict[str, set[str]]) -> set[str]:
    """Track adapter-owned identity keys, not similarly named business fields."""
    source = inputs.get("source", set())
    kind = _NATIVE.get(op["type"], op["type"])
    if kind in {"map", "code_map", "code_filter", "parallel_map", "extract", "resolve", "am_transform"}:
        return source - set(op.get("drop_keys", []))
    if kind == "filter":
        return source - _schema(op).keys()
    if kind == "topk":
        return source
    if kind in {"split", "gather", "sample"}:
        return source | (
            {f"{op['name']}_id", f"{op['name']}_chunk_num"}
            if kind == "split"
            else set()
        )
    if kind == "equijoin":
        return {"left_id", "right_id"}
    if kind in {"reduce", "code_reduce"}:
        return source & _keys(op)
    if kind == "am_rows":
        action = op["action"]
        if action == "chunk_inputs":
            return source | {op["key"]}
        if action == "restore_chunks":
            return source - {op["key"]}
        if action in {"map_inputs", "filter_inputs"}:
            return {INDEX_KEY} | ({op["am_frame_key"], op["am_frame_index"]} if op.get("am_frame_key") else set())
        if action == "pairs":
            return {INDEX_KEY}
        if action == "rank_inputs":
            return {INDEX_KEY} | ({op["am_frame_key"], op["am_frame_index"]} if op.get("am_frame_key") else set())
        if action == "join_rank_inputs":
            return {GROUP_POSITION_COLUMN, LEFT_ID_COLUMN, CANDIDATE_IDS_COLUMN}
        if action == "restore_join_ranking":
            return {"left_id", "right_id"}
        if action in {"membership_inputs", "group_membership_inputs"}:
            return {"partition"}
        if action == "state_inputs":
            return {"task_id"}
        if action in {"reduce_inputs", "previous_reduce_inputs"}:
            return {op["key"]}
        if action in {"join_slots", "keyed_left_slots", "predicate_left_slots"}:
            return {"left_id" if op.get("side", "left") == "left" else "right_id"}
        if action == "identity":
            return source
        if op.get("am_frame_key"):
            return {op["am_frame_key"], op["am_frame_index"]}
    return set()


def _normalize_empty_steps(config: dict) -> None:
    """Remove only unambiguous single-input aliases, preserving the output step."""
    steps = config["pipeline"]["steps"]
    names = [step["name"] for step in steps]
    if len(set(names)) != len(names) or set(names) & config["datasets"].keys():
        raise ValueError("duplicate result name")
    aliases = {}
    for step in steps:
        if step["operations"]:
            continue
        if "inputs" in step or not isinstance(step.get("input"), str):
            raise ValueError(f"empty step has no single-input identity: {step['name']}")
        aliases[step["name"]] = step["input"]

    def resolve(ref: str) -> str:
        seen = set()
        while ref in aliases:
            if ref in seen:
                raise ValueError("cycle in empty-step aliases")
            seen.add(ref)
            ref = aliases[ref]
        return ref

    for step in steps:
        if "inputs" in step:
            step["inputs"] = {
                port: resolve(ref) for port, ref in step["inputs"].items()
            }
        else:
            step["input"] = resolve(step["input"])
    if steps and steps[-1]["name"] in aliases:
        # A final alias still names the requested output; it cannot be dropped
        # in favor of whichever unrelated branch happens to precede it.
        name = steps[-1]["name"]
        op_name = f"{name}_identity"
        used = {op["name"] for op in config["operations"]}
        while op_name in used:
            op_name += "_"
        config["operations"].append(
            {"name": op_name, "type": "am_rows", "action": "identity"}
        )
        steps[-1] = {
            "name": name,
            "inputs": {"source": resolve(name)},
            "operations": [op_name],
        }
        del aliases[name]
    config["pipeline"]["steps"] = [s for s in steps if s["name"] not in aliases]


class CandidateGraph:
    """Expose native kinds and compile checked, boundary-preserving candidates."""

    def __init__(self, config: dict) -> None:
        self._config = deepcopy(config)
        _normalize_empty_steps(self._config)
        ordered_steps(self._config)

    @property
    def optimizer_config(self) -> dict:
        """Return a detached optimizer view; execution wrappers are not removed globally."""
        config = deepcopy(self._config)
        contract = config.get("am_frame_result")
        for op in config["operations"]:
            op["type"] = _NATIVE.get(op["type"], op["type"])
            if contract is not None and op["type"] == "am_rows":
                op["am_frame_key"] = contract["key"]
                op["am_frame_index"] = contract["index_key"]
        return config

    def linear_pairs(self, *, include_shared: bool = False) -> list[tuple[str, str]]:
        """Adjacent operations; destructive rewrites require private intermediates."""
        steps = self._config["pipeline"]["steps"]
        consumers: dict[str, list[dict]] = {}
        for step in steps:
            for ref in set(step.get("inputs", {"source": step.get("input")}).values()):
                consumers.setdefault(ref, []).append(step)
        pairs = []
        for step in steps:
            pairs.extend(zip(step["operations"], step["operations"][1:]))
            users = consumers.get(step["name"], [])
            if include_shared or len(users) == 1:
                pairs.extend((step["operations"][-1], user["operations"][0])
                             for user in users if user.get("input") == step["name"])
        return pairs

    def input_identities(self) -> dict[str, set[str]]:
        """Expose declared identity flow to directive adapters, without reading data."""
        config = self.optimizer_config
        ops = {op["name"]: op for op in config["operations"]}
        fields = self._input_fields(config)
        result = {}
        for step in ordered_steps(config):
            inputs = {port: fields[ref] for port, ref in
                      step.get("inputs", {"source": step.get("input")}).items()}
            for name in step["operations"]:
                result[name] = set().union(*inputs.values())
                inputs = {"source": _identities(ops[name], inputs)}
            fields[step["name"]] = inputs["source"]
        return result

    @staticmethod
    def _input_fields(config: dict) -> dict[str, set[str]]:
        fields: dict[str, set[str]] = {name: set() for name in config["datasets"]}
        if contract := config.get("am_frame_result"):
            fields[contract["source"]].update((contract["key"], contract["index_key"]))
        return fields

    def executable(self) -> dict:
        """Validate identities and lower native kinds to checked graph operations."""
        config = self.optimizer_config
        ops = {op["name"]: op for op in config["operations"]}
        fields = self._input_fields(config)
        for step in ordered_steps(config):
            inputs = (
                {p: fields[ref] for p, ref in step["inputs"].items()}
                if "inputs" in step
                else {"source": fields[step["input"]]}
            )
            for name in step["operations"]:
                op = ops[name]
                kind: str = op["type"]
                source = inputs.get("source", set())
                protected = set().union(*inputs.values())
                if protected & (_schema(op).keys() | set(op.get("drop_keys", []))):
                    raise ValueError(
                        f"{name} overwrites or drops input identity fields"
                    )
                chunk_selection = kind in {"topk", "sample"} and "am_chunk_order" in op
                if (
                    kind == "filter" or kind == "topk" and not chunk_selection
                ) and INDEX_KEY not in source:
                    raise ValueError(f"{name} lacks a declared input row identity")
                if kind == "filter" and (
                    op.get("cascade") or op.get("limit") is not None
                ):
                    raise ValueError(
                        f"{name}: strict filter cascade/limit is not supported"
                    )
                if kind == "am_transform":
                    if (
                        op.get("field") in protected
                        or op.get("output_field") in protected
                    ):
                        raise ValueError(
                            "candidate transform touches an identity field"
                        )
                    if op.get("action") not in {"boolean_filter", "head_tail"}:
                        raise ValueError("unknown candidate transform")
                if chunk_selection:
                    if (
                        not set(op["am_chunk_order"]) <= source
                        or not set(op.get("stratify_key", [])) & source
                    ):
                        raise ValueError(
                            f"{name} lacks chunk identity or stratification"
                        )
                elif kind == "topk" and op.get("method") != "llm_compare":
                    raise ValueError(f"{name}: checked TopK requires llm_compare")
                if kind == "split" and op.get("am_chunk_key") not in source:
                    raise ValueError(f"{name} lacks chunk source identity")
                if kind == "equijoin":
                    if any(
                        f"{side}_id" not in inputs.get(side, set())
                        for side in ("left", "right")
                    ):
                        raise ValueError(f"{name} lacks declared left/right identities")
                    if op.get("cascade"):
                        raise ValueError(
                            f"{name}: strict equijoin cascade is not supported"
                        )
                out = _identities(op, inputs)
                if kind.startswith("code_"):
                    op["am_identity_fields"] = sorted(out)
                op["type"] = _CHECKED.get(kind, op["type"])
                if chunk_selection:
                    op["type"] = (
                        "am_chunk_topk" if kind == "topk" else "am_chunk_sample"
                    )
                if "am_join_k" in op:
                    if (
                        kind != "map"
                        or not {
                            GROUP_POSITION_COLUMN,
                            LEFT_ID_COLUMN,
                            CANDIDATE_IDS_COLUMN,
                        }
                        <= source
                    ):
                        raise ValueError(
                            f"{name} lacks the join ranking input contract"
                        )
                    op["type"] = "am_join_rank"
                inputs = {"source": out}
            fields[step["name"]] = inputs["source"]
        ordered_steps(config)
        return config

    def replace_subgraph(
        self,
        targets: Sequence[str],
        operations: list[dict],
        steps: list[dict],
        outputs: Mapping[str, str],
    ) -> dict:
        """Replace named steps with explicit dependencies and public result mappings.

        Only results consumed outside the replacement (including the query output)
        must be mapped. Private intermediate results need not survive.
        """
        config = self.optimizer_config
        old_steps = {s["name"]: s for s in config["pipeline"]["steps"]}
        target_set = set(targets)
        if (
            not targets
            or len(target_set) != len(targets)
            or not target_set <= old_steps.keys()
        ):
            raise ValueError("expected distinct existing target steps")
        final_name = config["pipeline"]["steps"][-1]["name"]

        def references(step: dict) -> set[str]:
            return set(step.get("inputs", {"source": step.get("input")}).values())

        outside = [s for name, s in old_steps.items() if name not in target_set]
        required = set().union(*(references(s) for s in outside)) & target_set
        if final_name in target_set:
            required.add(final_name)
        missing = required - outputs.keys()
        if missing:
            raise ValueError(
                f"replacement lacks shared/public outputs: {sorted(missing)}"
            )
        if not set(outputs) <= target_set:
            raise ValueError("output mapping names a non-target result")
        incoming = (
            set().union(*(references(old_steps[n]) for n in targets)) - target_set
        )
        replacement_steps = deepcopy(steps)
        names = [s["name"] for s in replacement_steps]
        if len(set(names)) != len(names) or set(names) & (
            old_steps.keys() - target_set
        ):
            raise ValueError("duplicate replacement result name")
        if not set(outputs.values()) <= set(names) | incoming:
            raise ValueError("output mapping references an unavailable result")
        if (
            set().union(*(references(s) for s in replacement_steps))
            - set(names)
            - incoming
        ):
            raise ValueError("replacement reads an undeclared external input")

        old_ops = {op["name"]: op for op in config["operations"]}
        outside_ops = {n for step in outside for n in step["operations"]}
        replacement_ops = deepcopy(operations)
        op_names = [op["name"] for op in replacement_ops]
        if len(set(op_names)) != len(op_names):
            raise ValueError("duplicate replacement operation name")
        for op in replacement_ops:
            op["type"] = _NATIVE.get(op["type"], op["type"])
            if op["name"] in outside_ops and op != old_ops[op["name"]]:
                raise ValueError(
                    "candidate modified an operation used outside the target"
                )
        # Preserve order for unchanged plans, inserting new definitions at the
        # first replaced operation rather than moving all targets to the end.
        merged_ops = []
        inserted = False
        for op in config["operations"]:
            if op["name"] not in outside_ops or op["name"] in op_names:
                if not inserted:
                    merged_ops.extend(replacement_ops)
                    inserted = True
            else:
                merged_ops.append(op)
        if not inserted:
            merged_ops.extend(replacement_ops)
        config["operations"] = merged_ops
        for step in outside:
            if "inputs" in step:
                step["inputs"] = {
                    port: outputs.get(ref, ref) for port, ref in step["inputs"].items()
                }
            else:
                step["input"] = outputs.get(step["input"], step["input"])
        combined = [*outside, *replacement_steps]
        chosen = outputs.get(final_name, final_name)
        if final_name in target_set and chosen in incoming:
            # Keep a dataset/step pass-through as the declared final result.
            combined.append({"name": final_name, "input": chosen, "operations": []})
            chosen = final_name
        else:
            selected = next(s for s in combined if s["name"] == chosen)
            combined = [s for s in combined if s is not selected] + [selected]
        config["pipeline"]["steps"] = combined
        # Check output mappings before alias elimination: they may legitimately
        # name an empty, single-input step that will disappear below.
        ops = {op["name"]: op for op in config["operations"]}

        replacement_table = deepcopy({s["name"]: s for s in combined})
        _normalize_empty_steps(config)
        order = ordered_steps(config)

        def declared_outputs(name: str, table: dict, definitions: dict) -> dict:
            if name not in table:
                return {}
            step = table[name]
            # Only a single-input sequence carries fields through unchanged.
            # Multi-input operators own their output schema; never flatten their
            # branches into an order determined by result names.
            source = step.get("input")
            if source is None and set(step.get("inputs", {})) == {"source"}:
                source = step["inputs"]["source"]
            incoming = declared_outputs(source, table, definitions) if source else {}
            return _produced([definitions[n] for n in step["operations"]], incoming)

        for old, new in outputs.items():
            _check_boundary(
                declared_outputs(old, old_steps, old_ops),
                declared_outputs(new, replacement_table, ops),
            )
        # Keep the requested output last even if a private branch sorts later.
        config["pipeline"]["steps"] = [s for s in order if s["name"] != chosen] + [
            s for s in order if s["name"] == chosen
        ]
        return CandidateGraph(config).executable()

    def replace(self, targets: Sequence[str], operations: list[dict]) -> dict:
        """Apply a native directive's full operation list to a linear target subgraph.

        Non-target operations must be unchanged. The last target's step remains
        the public result boundary; intermediate boundaries must be private.
        """
        config = self.optimizer_config
        operations = deepcopy(operations)
        for op in operations:
            op["type"] = _NATIVE.get(op["type"], op["type"])
        old = {op["name"]: op for op in config["operations"]}
        target_set = set(targets)
        if (
            not targets
            or len(target_set) != len(targets)
            or not target_set <= old.keys()
        ):
            raise ValueError("expected distinct existing target operations")
        if any(old[name]["type"] == "am_rows" for name in targets):
            raise ValueError("deterministic assembly is not a semantic rewrite target")
        names = [op["name"] for op in operations]
        if len(set(names)) != len(names):
            raise ValueError("duplicate operation names in candidate")
        new = {op["name"]: op for op in operations}
        if any(
            new.get(name) != op for name, op in old.items() if name not in target_set
        ):
            raise ValueError("candidate modified a non-target operation")
        replacement = [
            op for op in operations if op["name"] not in old or op["name"] in target_set
        ]
        if not replacement:
            raise ValueError("candidate removed all target outputs")
        if (
            len(targets) == 1
            and replacement[0].get("am_chunk_boundary")
            and old[targets[0]]["type"] in {"map", "filter"}
        ):
            from .moar_chunking import chunk_replacement

            return self.replace_subgraph(
                *chunk_replacement(config, targets[0], replacement, operations)
            )
        steps = config["pipeline"]["steps"]
        occurrences = Counter(op for step in steps for op in step["operations"])
        if any(occurrences[name] != 1 for name in targets):
            raise ValueError("target operation has zero or multiple graph occurrences")
        locations = {
            op: (i, j)
            for i, step in enumerate(steps)
            for j, op in enumerate(step["operations"])
        }
        consumers = {step["name"]: [] for step in steps}
        for step in steps:
            refs = step.get("inputs", {"source": step.get("input")}).values()
            for ref in set(refs):
                if ref in consumers:
                    consumers[ref].append(step["name"])
        removed_steps = set()
        for before, after in zip(targets, targets[1:]):
            i, j = locations[before]
            ni, nj = locations[after]
            if i == ni:
                if nj != j + 1:
                    raise ValueError("targets are not adjacent in the execution graph")
            else:
                if (
                    j != len(steps[i]["operations"]) - 1
                    or nj != 0
                    or steps[ni].get("input") != steps[i]["name"]
                ):
                    raise ValueError("targets are not a linear execution chain")
                if (
                    consumers[steps[i]["name"]] != [steps[ni]["name"]]
                    or i == len(steps) - 1
                ):
                    raise ValueError(
                        f"fusion would remove shared output {steps[i]['name']}"
                    )
                removed_steps.add(i)
        last = old[targets[-1]]
        mode = last.get("output", {}).get("mode")
        if mode is not None:
            for op in replacement:
                inherit_mode(op, mode)
        final = replacement[-1]
        if "am_join_k" in last:
            # The selection check belongs to the final answer, not an intermediate
            # Map introduced by chaining. Keep its original per-left cap.
            for op in replacement:
                op.pop("am_join_k", None)
            final["am_join_k"] = last["am_join_k"]
        i, j = locations[targets[0]]
        ni, nj = locations[targets[-1]]
        first, tail = steps[i], steps[ni]
        tail["operations"] = (
            first["operations"][:j]
            + [op["name"] for op in replacement]
            + tail["operations"][nj + 1 :]
        )
        if i != ni:
            tail.pop("input", None)
            tail.pop("inputs", None)
            tail.update(
                {
                    key: deepcopy(first[key])
                    for key in ("input", "inputs")
                    if key in first
                }
            )
        affected = removed_steps | {ni}
        changed_steps = [tail]
        changed_ops = {name for step in changed_steps for name in step["operations"]}
        return self.replace_subgraph(
            [self._config["pipeline"]["steps"][k]["name"] for k in sorted(affected)],
            [op for op in operations if op["name"] in changed_ops],
            changed_steps,
            {tail["name"]: tail["name"]},
        )
