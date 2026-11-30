"""Adapt native chunk replacements at their original row-local boundary."""

from copy import deepcopy

from am_docetl_runner.outputs import inherit_mode


def prepare_chunking(operations: list[dict], original: dict, rows: list[dict]) -> None:
    """Annotate native generated operations; do not implement their computation."""
    split = operations[0]
    if split["type"] != "split" or original["type"] not in {"map", "filter"}:
        raise ValueError(
            "chunk replacement requires a row-local target and native Split"
        )
    field = split["split_key"]
    if any(field not in row or not isinstance(row[field], str) for row in rows):
        raise ValueError("chunking requires a present string field in every input")
    used = {k for row in rows for k in row} | set(original["output"]["schema"])
    key = "__am_chunk_row"
    while key in used:
        key += "_"
    document = f"{split['name']}_id"
    order = f"{split['name']}_chunk_num"
    reserved = {key, document, order, f"{field}_chunk", f"{field}_chunk_rendered"}
    if (reserved - {key}) & used:
        raise ValueError("generated chunk fields collide with existing columns")
    split["am_chunk_key"] = key
    split["am_chunk_call"] = {
        "model": original.get("model"),
        "output_mode": original.get("output", {}).get("mode"),
        "kwargs": deepcopy(original.get("litellm_completion_kwargs", {})),
    }
    reduced = [op for op in operations if op["type"] == "reduce"]
    if len(reduced) != 1 or reduced[0]["reduce_key"] != document:
        raise ValueError("chunk replacement must reduce independently by document")
    reduced[0]["reduce_key"] = [document, key]
    for op in operations:
        if op["type"] in {"sample", "topk"}:
            if document not in op.get("stratify_key", []):
                raise ValueError("chunk selection must be stratified by document")
            op["am_chunk_order"] = [key, order]
        if op["type"] in {"map", "reduce"}:
            mode = original.get("output", {}).get("mode")
            if mode is not None:
                inherit_mode(op, mode)
    if original["type"] == "filter":
        final = operations[-1]
        (decision,) = original["output"]["schema"]
        if final["type"] != "code_filter" or final.get("code") != (
            f"def transform(input_doc):\n    return input_doc.get('{decision}', False)"
        ):
            raise ValueError("unexpected generated filter code")
        final.clear()
        final.update(
            name=f"filter_{split['name']}",
            type="am_transform",
            action="boolean_filter",
            field=decision,
        )
    split["am_chunk_boundary"] = {
        "key": key,
        "field": field,
        "reserved": sorted(reserved),
        "outputs": deepcopy(original["output"]["schema"]),
        "kind": original["type"],
    }
    if "am_join_k" in original:
        split["am_chunk_boundary"]["ranking_k"] = original["am_join_k"]


def prepare_headers(
    operations: list[dict], targets: list[str], rows: list[dict]
) -> None:
    """Connect native header and summary fields to Gather's context inputs."""
    split = next(
        op for op in operations if op["name"] in targets and op["type"] == "split"
    )
    gather = next(
        op for op in operations if op["name"] in targets and op["type"] == "gather"
    )
    parallel = operations[operations.index(gather) - 1]
    if parallel["type"] != "parallel_map":
        raise ValueError("header strategy must insert ParallelMap before Gather")
    if not gather.get("peripheral_chunks"):
        raise ValueError(
            "Gather has no peripheral context to consume headers and summaries"
        )
    used = {k for row in rows for k in row}
    schema = parallel["output"]["schema"]
    rename = {}
    for field in schema:
        fresh = field
        while fresh in used:
            fresh += "_"
        used.add(fresh)
        rename[field] = fresh
    parallel["output"]["schema"] = {rename[k]: v for k, v in schema.items()}
    parallel["am_fresh_outputs"] = True
    call = split["am_chunk_call"]
    parallel["model"] = call["model"] or parallel["model"]
    if call["output_mode"] is not None:
        inherit_mode(parallel, call["output_mode"])
    for prompt in parallel["prompts"]:
        prompt["output_keys"] = [rename[k] for k in prompt["output_keys"]]
    gather["doc_header_key"] = rename["headers"]
    summary = rename[f"{split['split_key']}_summary"]
    for direction in gather["peripheral_chunks"].values():
        for section in direction.values():
            section["content_key"] = summary


def chunk_replacement(
    config: dict, target: str, replacement: list[dict], operations: list[dict]
) -> tuple[list[str], list[dict], list[dict], dict[str, str]]:
    """Build the explicit source/answer fragment for the shared graph replacer."""
    split = replacement[0]
    boundary = split["am_chunk_boundary"]
    original = next(op for op in config["operations"] if op["name"] == target)
    if (
        original["type"] != boundary["kind"]
        or original["output"]["schema"] != boundary["outputs"]
    ):
        raise ValueError("chunk boundary does not match original output contract")
    reduce = replacement[-2] if boundary["kind"] == "filter" else replacement[-1]
    if reduce["type"] != "reduce" or reduce["output"]["schema"] != boundary["outputs"]:
        raise ValueError("chunk reduction lacks the declared final answer")
    steps = config["pipeline"]["steps"]
    occurrences = [
        (i, s["operations"].index(target))
        for i, s in enumerate(steps)
        if target in s["operations"]
    ]
    if len(occurrences) != 1:
        raise ValueError("chunk target must occur exactly once")
    i, j = occurrences[0]
    step = steps[i]
    if not j and "input" not in step:
        raise ValueError("chunk target requires single-input rows")
    used = (
        set(config["datasets"])
        | {s["name"] for s in steps}
        | {o["name"] for o in operations}
    )

    def fresh(stem: str) -> str:
        while stem in used:
            stem += "_"
        used.add(stem)
        return stem

    before = []
    ref = step.get("input")
    if j:
        ref = fresh(target + "_source")
        before.append(
            {
                "name": ref,
                **{
                    key: deepcopy(step[key])
                    for key in ("input", "inputs")
                    if key in step
                },
                "operations": step["operations"][:j],
            }
        )
    packed, chunks, restore = [
        fresh(target + suffix)
        for suffix in ("_chunk_inputs", "_chunks", "_restore_chunks")
    ]
    pack = {"name": packed, "type": "am_rows", "action": "chunk_inputs", **boundary}
    recover = {
        "name": restore,
        "type": "am_rows",
        "action": "restore_chunks",
        **boundary,
    }
    body = replacement[:-1] if boundary["kind"] == "filter" else replacement
    tail = [replacement[-1]["name"]] if boundary["kind"] == "filter" else []
    before.extend(
        [
            {"name": packed, "inputs": {"source": ref}, "operations": [packed]},
            {
                "name": chunks,
                "input": packed,
                "operations": [op["name"] for op in body],
            },
            {
                "name": step["name"],
                "inputs": {"source": packed, "answers": chunks},
                "operations": [restore, *tail, *step["operations"][j + 1 :]],
            },
        ]
    )
    used_ops = {name for item in before for name in item["operations"]}
    return (
        [step["name"]],
        [op for op in [*operations, pack, recover] if op["name"] in used_ops],
        before,
        {step["name"]: step["name"]},
    )
