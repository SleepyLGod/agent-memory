"""The row correspondence required when a prepared plan returns to AM."""

from copy import deepcopy
from collections.abc import Mapping
from typing import Any

import pandas as pd

from agent_memory.adapters.frame_values import exact_series
from agent_memory.policy.expressions import ColumnExpr, expr_from_param, is_scalar
from agent_memory.policy.logical import QueryExpr
from agent_memory.policy.schema import output_columns
from agent_memory.runtime.window import WINDOW_SOURCE_INPUT

from .records import FrameRecords, PipelineInput, bind_frames, input_records, publish_rows, require_one_record_per_row, source_positions


def with_frame_result(config: dict, query: QueryExpr) -> dict:
    """Declare source correspondence for queries that preserve input occurrences."""
    config = deepcopy(config)
    node = query
    written: set[str] = set()
    objects: set[str] = set()
    repeated = False
    one_to_one = True
    chain = []
    while node.op in {"select", "alias", "limit", "filter", "assign", "sem_map",
                      "sem_filter", "sem_flat_map", "sem_topk"}:
        chain.append(node)
        if node.op in {"sem_map", "sem_flat_map"}:
            names = {col.name for col in node.params["output_cols"]}
            if node.op == "sem_flat_map":
                repeated = True
                objects.update(names - written)
                if ordinal := node.params.get("ordinal_col"):
                    written.add(ordinal)
            written.update(names)
        if node.op == "assign":
            written.update(node.params["assignments"])
        if node.op in {"limit", "filter", "sem_filter", "sem_flat_map", "sem_topk"}:
            one_to_one = False
        node = node.inputs[0]
    if node.op not in {"log", "materialized_view", "window_source"}:
        return config
    columns = list(output_columns(query))
    key = "__am_source_position__"
    used = set(output_columns(node)) | set(columns)
    while key in used:
        key += "_"
    index_key = key + "index"
    while index_key in used:
        index_key += "_"
    copies = {col: col for col in output_columns(node)}
    for step in reversed(chain):
        if step.op in {"sem_map", "sem_flat_map"}:
            for col in step.params["output_cols"]:
                copies.pop(col.name, None)
        if step.op == "assign":
            for col, value in step.params["assignments"].items():
                expr = None if is_scalar(value) else expr_from_param(value)
                origin = copies.get(expr.name) if isinstance(expr, ColumnExpr) else None
                copies.pop(col, None)
                if origin is not None:
                    copies[col] = origin
    config["am_frame_result"] = {
        "source": (WINDOW_SOURCE_INPUT if node.op == "window_source"
                   else "log" if node.op == "log" else node.params["name"]),
        "source_columns": list(output_columns(node)),
        "key": key, "columns": columns, "written": sorted(written),
        "objects": sorted(objects), "repeated": repeated, "one_to_one": one_to_one,
        "index_key": index_key, "reset_index": any(step.op == "filter" for step in chain),
        "copies": {col: origin for col, origin in copies.items() if col in written},
    }
    return config


def bind_frame_result(runner: Any, frames: Mapping[str, PipelineInput] | None = None) -> pd.DataFrame | None:
    """Bind a detached source with positional identity; keep the user's frame intact."""
    contract = runner.config.get("am_frame_result")
    if frames is None:
        if contract is None:
            return None
        runner._native.load()
        records = runner.datasets[contract["source"]].load()
        frames = {contract["source"]: records.frame.copy() if isinstance(records, FrameRecords)
                  else pd.DataFrame(records, columns=contract["source_columns"], dtype=object)}
    bound = dict(frames)
    source = None
    if contract is not None:
        name, key = contract["source"], contract["key"]
        value = frames[name]
        source = (value if isinstance(value, pd.DataFrame) else value.frame
                  if isinstance(value, FrameRecords) else
                  pd.DataFrame(value, columns=contract["source_columns"], dtype=object))
        for field in (key, contract["index_key"]):
            if field in source.columns:
                raise ValueError(f"input contains the prepared plan's row identity field {field!r}")
        detached = source.copy()
        detached[key] = range(len(source))
        runner._native.pipeline.datasets[name].path = input_records(FrameRecords(
            detached, index_key=contract["index_key"]))
        bound.pop(name)
    bind_frames(runner, bound)
    return source


def restore_frame_result(records: list[dict], source: pd.DataFrame, contract: dict) -> pd.DataFrame:
    """Restore occurrences and carried columns, without guessing from row order."""
    if contract["one_to_one"]:
        require_one_record_per_row(source, records, op="prepared query", index_key=contract["key"])
    positions = source_positions(source, records, index_key=contract["key"],
                                 allow_repeated=contract["repeated"])
    written = {col: [record[col] for record in records]
               for col in contract["columns"] if col in contract["written"]}
    result = publish_rows(source, positions, written={},
                          index_dtype="object" if contract["repeated"] else None)
    if contract["reset_index"]:
        result.index = (records.frame.index.copy() if isinstance(records, FrameRecords)
                        else pd.Index([row[contract["index_key"]] for row in records]))
    for col, values in written.items():
        origin = contract["copies"].get(col)
        if origin is not None:
            result[col] = pd.array(values, dtype=source[origin].dtype)
        elif isinstance(records, FrameRecords):
            result[col] = records.frame[col].array
        elif col in contract["objects"]:
            result[col] = pd.Series(values, index=result.index, dtype=object)
        else:
            result[col] = exact_series(values, index=result.index) if values else pd.Series(dtype=object)
    return result.loc[:, contract["columns"]]
