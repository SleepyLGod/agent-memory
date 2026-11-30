"""The `sem_join` lowering: candidate pairs, one verdict each, then assembly."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import pandas as pd
from docetl.operations.map import MapOperation

from agent_memory.adapters.docetl.dtypes import take_join_rows
from agent_memory.adapters.docetl.prompt import (
    build_join_prompt,
    build_topk_prompt,
    compared_columns,
    join_slot,
)
from agent_memory.adapters.docetl.specs import op_config
from agent_memory.adapters.docetl.strict import strict_equijoin
from agent_memory.policy.logical import QueryExpr
from agent_memory.policy.placeholders import JoinScope
from agent_memory.policy.schema import relation_alias, require_unique_published_columns
from agent_memory.tracing.semantic import query_digest, write_pair_trace, write_trace_event

if TYPE_CHECKING:
    from agent_memory.adapters.docetl.context import DocetlExecutionContext

LEFT_ID_COLUMN = "left_id"
RIGHT_ID_COLUMN = "right_id"
# Required by: `_verify_pairs`, which decides the candidate pairs. The engine's blocking rule reads
#   this field, so a pair that is not in it is never sent to the model.
ALLOWED_RIGHT_IDS = "allowed_right_ids"
GROUP_POSITION_COLUMN = "group_position"
SELECTED_COLUMN = "selected_right_ids"
CANDIDATE_IDS_COLUMN = "candidate_right_ids"
# Required by: `_cap_matches`, which shows the ranking call the row its candidates were matched to.
ANCHOR_COLUMN = "left_row"

_HOWS = frozenset({"inner", "left", "right", "outer"})

# Based on: the default `structured_parse_retries` of 3
#   (`src/agent_memory/adapters/lotus/context.py::LotusExecutionConfig`).
_TOPK_RETRIES = 3

# A candidate pair, identified by row position in the left and right frames.
Pair = tuple[int, int]


class Match(NamedTuple):
    """A pair the verdict kept."""

    left_id: int
    right_id: int


@dataclass(frozen=True, slots=True)
class JoinParams:
    """Every `sem_join` parameter, read and validated once."""

    instruction: str
    how: str
    on: tuple[Any, ...]
    k: int | None
    id_columns: tuple[str, str] | None
    # This join's own inputs, as named by `alias(...)`; an earlier join's alias is not inherited.
    left_alias: str | None
    right_alias: str | None

    def scope(self, left: Iterable[str], right: Iterable[str]) -> JoinScope:
        """Return this join's scope over the two frames it compares."""

        return JoinScope.of(
            left, right, left_alias=self.left_alias, right_alias=self.right_alias
        )


def execute_sem_join(
    query: QueryExpr,
    inputs: Mapping[str, Any],
    execute: Callable[[QueryExpr, Mapping[str, Any]], Any],
    context: DocetlExecutionContext,
) -> Any:
    """Join two relations semantically, publishing the planner's declared column list."""

    params = _join_params(query)

    left = execute(query.inputs[0], inputs).reset_index(drop=True)
    right = execute(query.inputs[1], inputs).reset_index(drop=True)

    if left.empty or right.empty:
        skipped = _assemble(
            left, right, (), how=params.how, id_columns=params.id_columns
        )
        _write_skipped_pairs(left, right, skipped, params, query, context)
        return skipped

    pairs = _candidate_pairs(params, query, left, right)
    matches = _verify_pairs(pairs, left, right, params, context) if pairs else []
    _write_pair_decisions(pairs, matches, left, right, params, context)
    if params.k is not None:
        scope = compared_columns(params.instruction, params.scope(left.columns, right.columns))
        config = build_topk_config(params.instruction, k=params.k, scope=scope)
        matches = _cap_matches(matches, left, right, params.k, scope.left, scope.right,
                               lambda records: context.run_operation("map", config, records))
    return _assemble(
        left,
        right,
        matches,
        how=params.how,
        id_columns=params.id_columns,
    )


def _normalize_on(value: object) -> tuple[Any, ...]:
    """Return `on` as one tuple; a bare string or predicate must not be iterated."""

    if value is None:
        return ()
    if isinstance(value, (str, Mapping)):
        return (value,)
    if isinstance(value, Sequence):
        return tuple(value)
    raise TypeError(
        "sem_join on must be a key, a predicate, or a sequence of them; "
        f"got {type(value).__name__}"
    )


def _normalize_id_columns(value: object) -> tuple[str, str] | None:
    """Validate the optional planner-internal left/right id columns."""

    if value is None:
        return None
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
        or any(not isinstance(column, str) or not column for column in value)
    ):
        raise ValueError("sem_join id_columns must contain two non-empty column names")
    left_id_column, right_id_column = (str(column) for column in value)
    if left_id_column == right_id_column:
        raise ValueError("sem_join id_columns must be distinct")
    return left_id_column, right_id_column


def _join_params(query: QueryExpr) -> JoinParams:
    """Return the validated parameters; the only place this module reads `query.params`."""

    how = str(query.params.get("how", "inner")).lower()
    if how not in _HOWS:
        # Reason: the DSL stores `how` unvalidated
        #   (`src/agent_memory/policy/relation.py::RelationHandle.sem_join`), so this is its first check.
        raise ValueError(f"Unsupported sem_join how={how!r}")

    k = query.params.get("k")
    if k is not None and (not isinstance(k, int) or isinstance(k, bool) or k < 1):
        raise ValueError("sem_join k must be a positive integer")

    on = _normalize_on(query.params.get("on"))
    keys = tuple(item for item in on if isinstance(item, str))
    predicates = tuple(item for item in on if isinstance(item, Mapping))
    if len(keys) + len(predicates) != len(on) or (keys and predicates):
        raise ValueError("sem_join on must contain exact keys or predicate expressions")

    return JoinParams(
        instruction=str(query.params["instruction"]),
        how=how,
        on=on,
        k=k,
        id_columns=_normalize_id_columns(query.params.get("id_columns")),
        left_alias=relation_alias(query.inputs[0]),
        right_alias=relation_alias(query.inputs[1]),
    )


def _candidate_pairs(
    params: JoinParams,
    query: QueryExpr,
    left: pd.DataFrame,
    right: pd.DataFrame,
) -> list[Pair]:
    """Return the pairs a model is asked about, after any deterministic restriction."""

    # `on`'s shape is validated in `_join_params`; only its effect on these two frames is decided here.
    exact_keys = tuple(str(item) for item in params.on if isinstance(item, str))
    predicates = tuple(item for item in params.on if isinstance(item, Mapping))

    if predicates:
        from agent_memory.adapters.docetl.relational import predicate_join_row_ids

        return [
            (int(left_id), int(right_id))
            for left_id, right_id in predicate_join_row_ids(
                query, left, right, on=predicates
            )
        ]

    if exact_keys:
        return exact_join_pairs(left, right, exact_keys)

    # Reason: without `on` every pair is a candidate. One call each, which is why `on` exists.
    return [
        (left_id, right_id) for left_id in left.index for right_id in right.index
    ]


def exact_join_pairs(
    left: pd.DataFrame, right: pd.DataFrame, keys: Sequence[str]
) -> list[Pair]:
    """Enumerate candidate positions whose complete key matches, in source order."""
    missing = sorted(
        set(keys).difference(left.columns).union(set(keys).difference(right.columns))
    )
    if missing:
        raise ValueError(f"sem_join on columns not found on both sides: {missing}")
    right_by_key: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for j in right.index:
        right_by_key[_key(right, j, keys)].append(j)
    return [
        (i, j) for i in left.index for j in right_by_key.get(_key(left, i, keys), ())
    ]


def _key(frame: pd.DataFrame, row_id: int, columns: Sequence[str]) -> tuple[Any, ...]:
    """Return one row's exact-key tuple, refusing values a dict cannot key on."""

    key = tuple(frame.at[row_id, column] for column in columns)
    try:
        hash(key)
    except TypeError as error:
        raise TypeError(
            "sem_join exact-key columns must contain hashable scalar values"
        ) from error
    return key


def _pair_text(
    frame: pd.DataFrame,
    row_id: int,
    columns: Sequence[str],
) -> str:
    """Render one side: the raw cell for one column, `column: value` lines for several."""

    if len(columns) == 1:
        return str(frame.at[row_id, columns[0]])
    return "\n".join(f"{column}: {frame.at[row_id, column]}" for column in columns)


def left_verdict_records(
    left: pd.DataFrame, columns: Sequence[str], pairs: Sequence[Pair]
) -> list[dict]:
    """Pack left slots with exactly the eligible right positions for native blocking."""
    allowed: dict[int, list[int]] = defaultdict(list)
    for i, j in pairs:
        allowed[i].append(j)
    return [
        {
            LEFT_ID_COLUMN: i,
            ALLOWED_RIGHT_IDS: "".join(f"|{j}|" for j in js),
            **_slots(left, i, "left", columns),
        }
        for i, js in allowed.items()
    ]


def _verify_pairs(
    pairs: Sequence[Pair],
    left: pd.DataFrame,
    right: pd.DataFrame,
    params: JoinParams,
    context: DocetlExecutionContext,
) -> list[Match]:
    """Ask the engine's `equijoin` about each candidate pair; the verdict carries no score, so
    ranking is a later step.

    The engine compares two relations rather than a list of pairs (`equijoin.py:232-234`), so each
    row is sent once and the pairs come back as the ids the joined record carries: the candidate
    set travels as a blocking rule, which is the only channel that decides what is asked.
    """

    scope = compared_columns(
        params.instruction, params.scope(left.columns, right.columns)
    )
    left_records = left_verdict_records(left, scope.left, pairs)
    right_records = [
        {RIGHT_ID_COLUMN: right_id, **_slots(right, right_id, "right", scope.right)}
        for right_id in dict.fromkeys(right_id for _, right_id in pairs)
    ]
    config = build_verdict_config(params.instruction, scope=scope)
    joined = context.run_pair_operation(
        "equijoin",
        config,
        left_records,
        right_records,
        operation_cls=strict_equijoin(
            left_id_key=LEFT_ID_COLUMN, right_id_key=RIGHT_ID_COLUMN
        ),
    )

    asked = set(pairs)
    kept: set[Pair] = set()
    for record in joined:
        left_id = record.get(LEFT_ID_COLUMN)
        right_id = record.get(RIGHT_ID_COLUMN)
        if left_id is None or right_id is None:
            raise RuntimeError(
                "sem_join lost a pair's identity; the join returned a row without "
                f"{LEFT_ID_COLUMN}/{RIGHT_ID_COLUMN}"
            )
        kept.add((int(left_id), int(right_id)))
    unexpected = kept.difference(asked)
    if unexpected:
        raise RuntimeError(
            f"sem_join matched a pair it never asked about: {sorted(unexpected)}"
        )
    # Reason: the engine returns its own blocked-pair order, while `k` and `how` read this list as
    #   the candidate order, so the kept pairs are put back in the order they were asked in.
    return [
        Match(left_id, right_id)
        for left_id, right_id in pairs
        if (left_id, right_id) in kept
    ]


def _slots(
    frame: pd.DataFrame, row_id: int, side: str, columns: Sequence[str]
) -> dict[str, str]:
    """Return one row's positional slot values, which is what the prompt reads."""

    return {
        join_slot(side, index): str(frame.at[row_id, column])
        for index, column in enumerate(columns)
    }


def _cap_matches(
    matches: Sequence[Match],
    left: pd.DataFrame,
    right: pd.DataFrame,
    k: int,
    left_cols: Sequence[str],
    right_cols: Sequence[str],
    rank: Callable[[list[dict]], list[dict]],
) -> list[Match]:
    """Keep at most `k` matches per left row, ranking with a listwise call when it overflows.

    `k` caps before `how` is assembled, so a capped-out right row is later emitted as a right-only
    row, which is what `planner/rules.py::rule-join-map` depends on.
    """

    records = join_rank_inputs(matches, left, right, k, left_cols, right_cols)
    return restore_join_ranking(matches, _rank_join_records(records, k, rank), k)


def _matches_by_left(matches: Sequence[Match]) -> dict[int, list[Match]]:
    by_left: dict[int, list[Match]] = {}
    for match in matches:
        by_left.setdefault(match.left_id, []).append(match)
    return by_left


def join_rank_inputs(
    matches: Sequence[Match], left: pd.DataFrame, right: pd.DataFrame,
    k: int, left_cols: Sequence[str], right_cols: Sequence[str],
) -> list[dict]:
    """Pack only overflowing anchors; original tables and matches remain separate."""
    overflowing = [(i, pairs) for i, pairs in _matches_by_left(matches).items() if len(pairs) > k]
    return [
        {
            GROUP_POSITION_COLUMN: position,
            LEFT_ID_COLUMN: left_id,
            CANDIDATE_IDS_COLUMN: [pair.right_id for pair in pairs],
            ANCHOR_COLUMN: _pair_text(left, left_id, left_cols),
            "candidates": "\n".join(
                f"{pair.right_id}: {_pair_text(right, pair.right_id, right_cols)}" for pair in pairs
            ),
        }
        for position, (left_id, pairs) in enumerate(overflowing)
    ]


def _rank_join_records(
    records: list[dict], k: int, rank: Callable[[list[dict]], list[dict]],
) -> list[dict]:
    """Use the native Map, retrying only anchors without a usable selection."""

    completed: dict[int, dict] = {}
    last_error: Exception | None = None
    # Reason: a malformed ranking answer is retried; only unanswered anchors are re-asked, so a retry
    #   cannot re-rank or contradict an answer already given.
    for _attempt in range(_TOPK_RETRIES + 1):
        pending = [i for i in range(len(records)) if i not in completed]
        if not pending:
            break
        mapped = rank([
            {**records[i], GROUP_POSITION_COLUMN: position}
            for position, i in enumerate(pending)
        ])
        answers = {int(record[GROUP_POSITION_COLUMN]): record for record in mapped}
        if len(answers) != len(mapped) or not answers.keys() <= set(range(len(pending))):
            raise ValueError("sem_join k returned duplicate or unknown ranking identities")
        for position, i in enumerate(pending):
            try:
                chosen = _selection(
                    answers.get(position),
                    records[i][CANDIDATE_IDS_COLUMN],
                    left_id=records[i][LEFT_ID_COLUMN],
                    k=k,
                )
                completed[i] = {
                    **records[i], **answers[position],
                    GROUP_POSITION_COLUMN: records[i][GROUP_POSITION_COLUMN],
                    SELECTED_COLUMN: [str(j) for j in chosen],
                }
            except (ValueError, RuntimeError) as error:
                last_error = error

    missing = [i for i in range(len(records)) if i not in completed]
    if missing:
        if last_error is not None:
            # Reason: surface the defect that recurred, not a count of unanswered anchors.
            raise last_error
        raise RuntimeError(
            "sem_join k selection lost a left row's ranking: "
            f"missing {len(missing)} of {len(records)} (first: {missing[0]})"
        )
    return [completed[i] for i in range(len(records))]


def restore_join_ranking(matches: Sequence[Match], answers: list[dict], k: int) -> list[Match]:
    """Validate selections against original pairs, then restore bypassed anchors."""
    by_left = _matches_by_left(matches)
    overflowing = [i for i, pairs in by_left.items() if len(pairs) > k]
    indexed = {answer[GROUP_POSITION_COLUMN]: answer for answer in answers}
    if len(indexed) != len(answers) or set(indexed) != set(range(len(overflowing))):
        raise ValueError("sem_join k returned missing, duplicate or unknown ranking identities")
    selected = {
        left_id: _selection(indexed[position], [p.right_id for p in by_left[left_id]], left_id=left_id, k=k)
        for position, left_id in enumerate(overflowing)
    }
    if not overflowing:
        return list(matches)

    capped: list[Match] = []
    for left_id in by_left:
        kept_ids = selected.get(left_id)
        if kept_ids is None:
            capped.extend(by_left[left_id])
            continue
        by_right = {match.right_id: match for match in by_left[left_id]}
        capped.extend(by_right[right_id] for right_id in kept_ids)
    return capped


class JoinRankingMap(MapOperation):
    """Expose ranking as a Map while retaining the existing selection retry contract."""

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        cost = 0.0

        def rank(records: list[dict]) -> list[dict]:
            nonlocal cost
            rows, spent = super(JoinRankingMap, self).execute(records)
            cost += spent
            return rows

        return _rank_join_records(input_data, self.config["am_join_k"], rank), cost


def _selection(
    record: Mapping[str, Any] | None,
    candidates: Sequence[int],
    *,
    left_id: int,
    k: int,
) -> list[int]:
    """Return one anchor's chosen candidates, refusing only an answer a ranking cannot use.

    An empty list is a decision, not a defect: the prompt allows it, and the candidates already passed
    the verdict, so "none of these is strong enough" leaves the left row without a match.
    """

    if record is None:
        raise RuntimeError(
            "sem_join k selection lost a left row's ranking: "
            f"no answer for left row {left_id}"
        )
    values = record.get(SELECTED_COLUMN)
    if not isinstance(values, list):
        raise ValueError(f"sem_join k expected a list in {SELECTED_COLUMN} for left row {left_id}")
    chosen: list[int] = []
    for value in values:
        try:
            right_id = int(str(value))
        except (TypeError, ValueError) as error:
            raise ValueError(
                "sem_join k selection returned an id that is not a candidate: "
                f"{value!r}"
            ) from error
        if right_id not in candidates:
            raise ValueError(
                "sem_join k selection returned an id that is not a candidate: "
                f"{right_id}"
            )
        if right_id not in chosen:
            chosen.append(right_id)
    return chosen[:k]


def _assemble(
    left: pd.DataFrame,
    right: pd.DataFrame,
    matches: Sequence[Pair],
    *,
    how: str,
    id_columns: tuple[str, str] | None,
) -> pd.DataFrame:
    """Build the published frame, including the null rows `how` requires."""

    left_names, right_names = _published_names(left, right, id_columns)
    pairs = _rows_for(how, matches, left.index, right.index)
    positions = [
        pd.Index([p[side] if p[side] is not None else -1 for p in pairs], dtype="int64")
        for side in (0, 1)
    ]
    result = pd.concat([
        take_join_rows(left, positions[0]).rename(columns=left_names),
        take_join_rows(right, positions[1]).rename(columns=right_names),
    ], axis=1)
    if id_columns:
        for name, ids in zip(id_columns, positions, strict=True):
            values = pd.Series(ids)
            result[name] = values.astype("Int64").mask(values == -1) if -1 in ids else values
    return result


def _published_names(
    left: pd.DataFrame,
    right: pd.DataFrame,
    id_columns: tuple[str, str] | None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return each side's published names after checking for collisions."""

    # Required by: the node's declared schema, which suffixes only overlapping names
    #   (`src/agent_memory/policy/schema.py::semantic_join_columns`).
    overlaps = set(left.columns).intersection(right.columns)
    left_names = {
        column: f"{column}:left" if column in overlaps else str(column)
        for column in left.columns
    }
    right_names = {
        column: f"{column}:right" if column in overlaps else str(column)
        for column in right.columns
    }
    published = [*left_names.values(), *right_names.values()]
    require_unique_published_columns(published, op="sem_join")
    if id_columns is not None:
        conflicts = sorted(set(id_columns).intersection(published))
        if conflicts:
            raise ValueError(
                f"sem_join id columns conflict with output columns: {conflicts}"
            )
    return left_names, right_names


def _rows_for(
    how: str,
    matches: Sequence[Pair],
    left_index: Iterable[int],
    right_index: Iterable[int],
) -> list[tuple[int | None, int | None]]:
    """Return the row pairs `how` publishes: the matches, then the rows it keeps unmatched."""

    pairs: list[tuple[int | None, int | None]] = list(matches)
    matched_left = {left_id for left_id, _ in matches}
    matched_right = {right_id for _, right_id in matches}
    if how in {"left", "outer"}:
        pairs += [(left_id, None) for left_id in left_index if left_id not in matched_left]
    if how in {"right", "outer"}:
        pairs += [
            (None, right_id) for right_id in right_index if right_id not in matched_right
        ]
    return pairs


def build_verdict_config(instruction: str, *, scope: JoinScope) -> dict[str, Any]:
    """Return the DocETL `equijoin` config that answers one pair at a time.

    Not `specs.op_config`: an equijoin is configured by a comparison prompt and a blocking rule,
    not by a record prompt and an output schema (`equijoin.py:63-81`). The rule is the candidate
    set, so nothing may widen it: a non-null threshold would union the pairs it embeds above that
    value with the condition's (`equijoin.py:418-520`), which is exactly how `on` would be
    bypassed — 0.3.0 unions those two sources rather than intersecting them.
    """

    return {
        "name": "sem_join",
        "type": "equijoin",
        "comparison_prompt": build_join_prompt(instruction, scope=scope),
        # Reason: the condition carries the candidate set; a null threshold and no
        #   `limit_comparisons` keep `equijoin` from adding or sampling a pair (`:324`, `:418`).
        "blocking_conditions": [_allowed_pairs_condition()],
        # Pass None: an absent threshold reads as "learn one" (`:324`).
        "blocking_threshold": None,
    }


def _allowed_pairs_condition() -> str:
    """Return the blocking rule that admits exactly the pairs `_verify_pairs` recorded.

    `equijoin` evaluates each condition against the two records (`equijoin.py:41-45`), so a string
    is the only channel a set of pairs can travel through.
    """

    return (
        f"('|' + str(right[{RIGHT_ID_COLUMN!r}]) + '|') "
        f"in left[{ALLOWED_RIGHT_IDS!r}]"
    )


def build_topk_config(instruction: str, *, k: int, scope: JoinScope) -> dict[str, Any]:
    """Return the DocETL `map` config that ranks one left row's verified matches."""

    return op_config(
        "sem_join",
        "map",
        build_topk_prompt(
            instruction,
            k=k,
            ids_column=SELECTED_COLUMN,
            anchor_column=ANCHOR_COLUMN,
            scope=scope,
        ),
        {SELECTED_COLUMN: "list[string]"},
    )


def _write_skipped_pairs(
    left: pd.DataFrame,
    right: pd.DataFrame,
    result: pd.DataFrame,
    params: JoinParams,
    query: QueryExpr,
    context: DocetlExecutionContext,
) -> None:
    """Record that no pair was compared because one side was empty."""

    write_trace_event(
        context.config.trace_dir(),
        operator="sem_join",
        event_type="sem_join_result",
        payload={
            "query_digest": query_digest(query),
            "how": params.how,
            "skipped_pairwise": True,
            "left_rows": len(left),
            "right_rows": len(right),
            "output_rows": len(result),
        },
    )


def _write_pair_decisions(
    pairs: Sequence[Pair],
    matches: Sequence[Match],
    left: pd.DataFrame,
    right: pd.DataFrame,
    params: JoinParams,
    context: DocetlExecutionContext,
) -> None:
    """Record one trace row per asked pair: what was compared, and whether it was kept."""

    if not pairs:
        return
    scope = compared_columns(
        params.instruction, params.scope(left.columns, right.columns)
    )
    kept = {(match.left_id, match.right_id) for match in matches}
    write_pair_trace(
        context.config.trace_dir(),
        operator="sem_join",
        rows=[
            {
                "operator": "sem_join",
                "left_id": left_id,
                "right_id": right_id,
                "left": _pair_text(left, left_id, scope.left),
                "right": _pair_text(right, right_id, scope.right),
                "parsed_output": (left_id, right_id) in kept,
            }
            for left_id, right_id in pairs
        ],
    )
