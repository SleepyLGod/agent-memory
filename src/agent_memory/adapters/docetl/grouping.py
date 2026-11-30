"""Semantic grouping and keyed reduction over DocETL Map, Filter and Reduce."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import combinations
from typing import Any

import pandas as pd

from agent_memory.adapters.frame_values import exact_series
from agent_memory.adapters.group_keys import (
    UnionFind,
    labeled_groupby_instruction,
    lower_pairwise_grouping_instruction,
)
from agent_memory.policy.logical import ColumnSpec, QueryExpr
from agent_memory.policy.placeholders import Text, resolve_single, split
from agent_memory.policy.schema import output_columns
from agent_memory.runtime.window import over_frames

from .columns import describe_outputs, scalar_schema
from .context import DocetlExecutionContext
from .prompt import _string_literal, _verbatim, render_prompt
from .reserved import INDEX_KEY, KEEP_KEY, reject_reserved
from .sem_map import map_frame
from .specs import op_config
from .strict import strict_filter

Execute = Callable[[QueryExpr, Mapping[str, Any]], Any]
Groups = Sequence[tuple[dict[str, Any], pd.DataFrame]]
GROUP_ID_COLUMN = "_agent_memory_group_id"


def _groups_for_aggregate(
    source: pd.DataFrame,
) -> list[tuple[dict[str, Any], pd.DataFrame]]:
    """Return grouped frames plus the key values an aggregate output row must preserve.

    Keys are public for relational groups; only partition keys are public for semantic groups.
    """

    keys = tuple(str(key) for key in source.attrs.get("agent_memory_groupby_keys", ()))
    if keys:
        return _groups_by_keys(source, keys)
    if GROUP_ID_COLUMN in source.columns:
        partitions = tuple(
            source.attrs.get("agent_memory_sem_groupby_partition_by", ())
        )
        return [
            ({k: values[k] for k in partitions}, group.drop(columns=[GROUP_ID_COLUMN]))
            for values, group in _groups_by_keys(source, (*partitions, GROUP_ID_COLUMN))
        ]
    return [({}, source.reset_index(drop=True).copy())]


def _groups_by_keys(
    source: pd.DataFrame,
    keys: Sequence[str],
) -> list[tuple[dict[str, Any], pd.DataFrame]]:
    """Group frames and carry the key values into aggregate output rows."""

    missing = [column for column in keys if column not in source.columns]
    if missing:
        raise ValueError(
            f"aggregate group key columns not found in DataFrame: {missing}"
        )
    if source.empty:
        return []
    groups: list[tuple[dict[str, Any], pd.DataFrame]] = []
    for _, group in source.groupby(list(keys), sort=True, dropna=False, observed=True):
        groups.append(
            (
                {name: group[name].iat[0] for name in keys},
                group.reset_index(drop=True),
            )
        )
    return groups


def execute_groupby(
    q: QueryExpr,
    inputs: Mapping[str, Any],
    execute: Execute,
    context: DocetlExecutionContext,
) -> pd.DataFrame:
    """Assign exclusive groups to every occurrence, independently per partition."""
    if q.params.get("membership") not in (None, "exclusive"):
        raise NotImplementedError("DocETL supports only non-overlapping sem_groupby")
    frame = execute(q.inputs[0], inputs).copy()
    cols = list(q.params["input_cols"])
    partitions = tuple(q.params.get("partition_by", ()))
    frame.loc[:, [*cols, *partitions]]  # Validate even for empty inputs.
    if GROUP_ID_COLUMN in frame:
        raise ValueError(f"reserved grouping column: {GROUP_ID_COLUMN}")
    if q.params.get("labels"):
        return _group_by_label(q, frame, cols, partitions, context)
    spec = build_group_filter(q)
    ids = [0] * len(frame)
    next_group = 0
    for bucket in partition_positions(frame, partitions):
        representatives, members = group_representatives(frame.iloc[list(bucket)], cols)
        uf = UnionFind(len(representatives))
        pairs = list(combinations(range(len(representatives)), 2))
        if pairs:
            records = [
                {INDEX_KEY: i, "left": representatives[a], "right": representatives[b]}
                for i, (a, b) in enumerate(pairs)
            ]
            for row in context.run_operation(
                "filter",
                spec,
                records,
                operation_cls=strict_filter(index_key=INDEX_KEY),
            ):
                uf.union(*pairs[row[INDEX_KEY]])
        roots: dict[int, int] = {}
        for pos, member in zip(bucket, members, strict=True):
            ids[pos] = roots.setdefault(uf.find(member), next_group + len(roots))
        next_group += len(roots)
    frame[GROUP_ID_COLUMN] = pd.array(ids, dtype="int64")
    frame.attrs["agent_memory_groupby_input_cols"] = tuple(cols)
    frame.attrs["agent_memory_sem_groupby_partition_by"] = partitions
    return frame


def partition_positions(
    frame: pd.DataFrame, partitions: Sequence[str]
) -> Iterable[Iterable[int]]:
    """Return source positions per partition, in the grouping operator's order."""
    if partitions:
        return frame.groupby(
            list(partitions), sort=False, dropna=False, observed=True
        ).indices.values()
    return (range(len(frame)),)


def build_group_filter(q: QueryExpr) -> dict[str, Any]:
    condition = lower_pairwise_grouping_instruction(q.params["instruction"], input_cols=q.params["input_cols"])
    prompt = render_prompt(
        "{left} and {right} satisfy this semantic grouping condition: " + condition,
        columns=("left", "right"),
    )
    return op_config("sem_groupby", "filter", prompt, {KEEP_KEY: "bool"})


def group_representatives(frame: pd.DataFrame, cols: Sequence[str]) -> tuple[list[str], list[int]]:
    missing = object()
    unique: dict[tuple[Any, ...], int] = {}
    representatives, members = [], []
    for values in frame.loc[:, list(cols)].itertuples(index=False, name=None):
        key = tuple(missing if pd.api.types.is_scalar(v) and pd.isna(v) else v for v in values)
        if key not in unique:
            unique[key] = len(unique)
            representatives.append("\n".join(f"{k}: {v}" for k,v in zip(cols, values, strict=True)))
        members.append(unique[key])
    return representatives, members


def label_map_query(q: QueryExpr, source_columns: Iterable[str]) -> QueryExpr:
    """Build the ordinary Map query for one declared label per occurrence."""
    labels = tuple(q.params["labels"])
    names = tuple(label.name for label in labels)
    label_col = str(q.params.get("label_col", "_label"))
    if not label_col or label_col in source_columns or label_col == GROUP_ID_COLUMN:
        raise ValueError(f"sem_groupby cannot write label column {label_col!r}")
    reject_reserved([label_col])
    if len(names) != len(set(names)):
        raise ValueError("sem_groupby labels must be unique")
    return QueryExpr(
        "sem_map", q.inputs, {
            "input_cols": q.params["input_cols"],
            "output_cols": (ColumnSpec(label_col),),
            "instruction": labeled_groupby_instruction(q.params["instruction"], labels, label_col),
        },
    )


def _group_by_label(
    q: QueryExpr, frame: pd.DataFrame, cols: Sequence[str],
    partitions: tuple[str, ...], context: DocetlExecutionContext,
) -> pd.DataFrame:
    mapping = label_map_query(q, frame.columns)
    label_col = mapping.params["output_cols"][0].name
    evidence = frame.loc[:, list(cols)].reset_index(drop=True)
    answers = (pd.Series(dtype=object) if frame.empty
               else map_frame(mapping, evidence, context)[label_col])
    return assign_label_groups(frame, answers, label_col,
                               tuple(label.name for label in q.params["labels"]), cols, partitions)


def assign_label_groups(
    frame: pd.DataFrame, answers: pd.Series, label_col: str, names: Sequence[str],
    cols: Sequence[str], partitions: Sequence[str],
) -> pd.DataFrame:
    """Attach checked Map answers by source position and number groups within partitions."""
    frame[label_col] = (answers.reindex(range(len(frame))).tolist() if len(frame)
                        else pd.Series(index=frame.index, dtype=object))
    codes = frame[label_col].map({name: i for i, name in enumerate(names)})
    if codes.isna().any():
        invalid = frame.loc[codes.isna(), label_col].iloc[0]
        raise ValueError(f"sem_groupby returned an undeclared label: {invalid!r}")
    ids = codes.to_numpy(dtype="int64", copy=True)
    if partitions:
        offset = 0
        buckets = frame.groupby(list(partitions), sort=False, dropna=False, observed=True).indices
        # LOTUS offsets by the largest observed code in first-seen partition order.
        for positions in sorted(buckets.values(), key=lambda positions: positions[0]):
            ids[positions] += offset
            offset = int(ids[positions].max()) + 1
    frame[GROUP_ID_COLUMN] = ids
    frame.attrs.update(
        agent_memory_groupby_input_cols=tuple(cols),
        agent_memory_sem_groupby_partition_by=tuple(partitions),
        agent_memory_groupby_labels=tuple(names),
        agent_memory_groupby_label_col=label_col,
    )
    return frame


def reduce_groups(
    instruction: str,
    selected: Sequence[str] | None,
    declared: Sequence[ColumnSpec] | None,
    groups: Groups,
    context: DocetlExecutionContext,
) -> dict[int, dict[str, Any]]:
    """Return generated fields indexed by the group's position, never completion order."""
    if not groups:
        return {}
    cols = tuple(groups[0][1].columns if selected is None else selected)
    if not cols:
        raise ValueError("sem_agg requires input columns")
    outputs = (
        tuple(ColumnSpec(name=c) for c in cols) if declared is None else tuple(declared)
    )
    names = tuple(c.name for c in outputs)
    if not outputs or len(names) != len(set(names)):
        raise ValueError("sem_agg requires distinct output columns")
    spec, key = build_reduce_config(instruction, cols, outputs)
    records = [
        {**row, key: i}
        for i, (_, group) in enumerate(groups)
        for row in group.loc[:, list(cols)].to_dict("records")
    ]
    return index_reduce_answers(
        context.run_operation("reduce", spec, records), key, names, len(groups)
    )


def index_reduce_answers(
    rows: Iterable[Mapping[str, Any]], key: str, names: Sequence[str], group_count: int
) -> dict[int, dict[str, Any]]:
    """Validate and align one Reduce's fields by group identity, not completion order."""
    results: dict[int, dict[str, Any]] = {}
    for row in rows:
        i = row.get(key)
        if type(i) is not int or not 0 <= i < group_count or i in results:
            raise ValueError(f"unknown or repeated reduce group {i!r}")
        results[i] = {name: row[name] for name in names}
        if not all(isinstance(v, str) for v in results[i].values()):
            raise ValueError(f"DocETL reduce returned a non-text field for group {i}")
    if len(results) != group_count:
        raise ValueError("DocETL reduce omitted a group")
    return results


def build_reduce_config(
    instruction: str, cols: Sequence[str], outputs: Sequence[ColumnSpec]
) -> tuple[dict[str, Any], str]:
    """Lower an AM group task to a serializable DocETL operation and its transport key."""
    names = tuple(c.name for c in outputs)
    tokens = resolve_single(split(instruction), inputs=cols, outputs=names)
    task = "".join(
        _verbatim(t.text if isinstance(t, Text) else t.name, before_a_brace=True)
        for t in tokens
    )
    fields = "\n".join(
        _verbatim(c, before_a_brace=False) + ": {{ row[" + _string_literal(c) + "] }}"
        for c in cols
    )
    prompt = (
        task
        + "\n"
        + _verbatim(describe_outputs(outputs), before_a_brace=False)
        + "\n{% for row in inputs %}\n"
        + fields
        + "\n{% endfor %}"
    )
    key = "__am_reduce_group"
    while key in (*cols, *names):
        key += "_"
    op_name = "sem_agg"
    while f"_counts_prereduce_{op_name}" in names:
        op_name += "_"
    spec = op_config(op_name, "reduce", prompt, scalar_schema(outputs))
    spec["reduce_key"] = key
    return spec, key


def _reduce_windows(
    q: QueryExpr, inputs: Mapping[str, Any], execute: Execute, context: DocetlExecutionContext
) -> pd.DataFrame:
    over = q.inputs[0]
    declared = q.params.get("output_cols")
    if declared is None:
        raise ValueError("over sem_agg requires explicit output_cols")
    emit = execute(over.inputs[0], inputs)
    frame_source = over.params.get("frame_source")
    history = execute(frame_source, inputs) if isinstance(frame_source, QueryExpr) else emit
    emit_columns = output_columns(over.inputs[0]) or tuple(emit.columns)
    selected = q.params.get("input_cols")
    if selected is None:
        selected = tuple(c for c in history.columns if c != GROUP_ID_COLUMN)

    # Reduce only nonempty windows; scatter their answers back to the emitted rows,
    # not to positions in the full history or in the runner's completion order.
    active = active_windows(emit, history, over.params)
    summaries = reduce_groups(
        q.params["instruction"], selected, declared, [({}, frame) for _, frame in active], context
    )
    return restore_windows(
        emit.loc[:, list(emit_columns)], [i for i, _ in active], summaries,
        [c.name for c in declared],
    )


def active_windows(
    emit: pd.DataFrame, history: pd.DataFrame, params: Mapping[str, Any]
) -> list[tuple[int, pd.DataFrame]]:
    """Pair nonempty windows with positions in the output batch, not in its history."""
    return [(i, w.frame) for i, w in enumerate(over_frames(emit, history, params))
            if not w.frame.empty]


def restore_windows(
    emit: pd.DataFrame, positions: Sequence[int], summaries: Mapping[int, dict[str, Any]],
    columns: Sequence[str],
) -> pd.DataFrame:
    """Attach validated summaries to emitted rows; an empty window keeps its row."""
    result = emit.reset_index(drop=True).copy()
    for column in columns:
        values: list[str | None] = [None] * len(result)
        for group_id, position in enumerate(positions):
            values[position] = summaries[group_id][column]
        result[column] = exact_series(values)
    return result


def group_record(keys: Mapping[str, Any], fields: Mapping[str, Any]) -> dict[str, Any]:
    """Publish original group keys first; generated fields cannot replace them."""
    return {**keys, **{name: value for name, value in fields.items() if name not in keys}}


def execute_reduce(
    q: QueryExpr,
    inputs: Mapping[str, Any],
    execute: Execute,
    context: DocetlExecutionContext,
) -> pd.DataFrame:
    """Aggregate global, keyed, or semantic groups and restore public columns."""
    if q.inputs[0].op == "over":
        return _reduce_windows(q, inputs, execute, context)
    frame = execute(q.inputs[0], inputs)
    groups = [] if frame.empty else _groups_for_aggregate(frame)
    generated = reduce_groups(
        q.params["instruction"],
        q.params.get("input_cols"),
        q.params.get("output_cols"),
        groups,
        context,
    )
    result = pd.DataFrame(
        [group_record(keys, generated[i]) for i, (keys, _) in enumerate(groups)],
        columns=pd.Index(output_columns(q)),
    )
    restore_group_keys(result, frame, groups)
    return result


def restore_group_keys(
    result: pd.DataFrame, source: pd.DataFrame, groups: Groups
) -> None:
    """Publish exact keys from source columns rather than pandas' inferred row dtype."""
    if groups:
        for name in groups[0][0]:
            result[name] = pd.Series(
                [keys[name] for keys, _ in groups], dtype=source[name].dtype
            )
