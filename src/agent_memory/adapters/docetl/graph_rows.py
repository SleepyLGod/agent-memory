"""Deterministic record transforms with explicit input ports for named DocETL steps."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations, groupby
from operator import itemgetter

from docetl.operations import get_operation
from docetl.operations.base import BaseOperation
import pandas as pd

from agent_memory.adapters.group_keys import UnionFind
from agent_memory.policy.logical import ColumnSpec, QueryExpr
from agent_memory.runtime.window import WINDOW_SOURCE_INPUT, completed_count_windows

from . import relational
from .chunks import chunk_inputs, restore_chunks
from .graph_export import AGGREGATE_SPECS, LOCAL_AGGREGATES, RELATIONAL_STEPS
from .grouping import (
    GROUP_ID_COLUMN,
    _groups_by_keys,
    _groups_for_aggregate,
    active_windows,
    group_record,
    group_representatives,
    index_reduce_answers,
    partition_positions,
    restore_windows,
)
from .records import FrameRecords, bind_frames, from_records, to_records
from .reserved import INDEX_KEY
from .sem_flat_map import restore_flat_map
from .sem_join import (
    Match,
    _assemble,
    _cap_matches,
    _slots,
    exact_join_pairs,
    join_rank_inputs,
    left_verdict_records,
    restore_join_ranking,
)
from .sem_map import restore_map
from .sem_topk import rank_inputs, restore_rank


def _frame(records: list[dict], columns: list[str]) -> pd.DataFrame:
    if isinstance(records, FrameRecords):
        return records.frame.loc[:, columns].copy()
    return pd.DataFrame(
        [[r[c] for c in columns] for r in records],
        columns=pd.Index(columns),
        dtype=object,
    )


def _records(frame: pd.DataFrame) -> list[dict]:
    return FrameRecords(frame)


def _port_relation(port: str, columns: list[str], alias: str | None) -> QueryExpr:
    ref = QueryExpr("materialized_view", params={"name": port, "columns": tuple(columns)})
    return QueryExpr("alias", (ref,), {"name": alias}) if alias is not None else ref


def _join_inputs(data: dict, schemas: list) -> tuple:
    left, right = (
        _frame(data[s], cols).reset_index(drop=True)
        for s, cols in zip(("left", "right"), schemas, strict=True)
    )
    pairs = [Match(r["left_id"], r["right_id"]) for r in data["matches"]]
    if len(set(pairs)) != len(pairs) or any(
        type(i) is not int
        or not 0 <= i < len(left)
        or type(j) is not int
        or not 0 <= j < len(right)
        for i, j in pairs
    ):
        raise ValueError("invalid semantic join pair")
    return left, right, pairs


class GraphRows(BaseOperation):
    """Apply one adapter step; the runner supplies all input relations."""

    def syntax_check(self) -> None:
        if not isinstance(self.config.get("action"), str):
            raise ValueError("am_rows requires an action")

    def _row_frame(self, records: list[dict], columns: list[str]) -> pd.DataFrame:
        key = self.config.get("am_frame_key")
        frame = _frame(records, [*columns, key] if key and key not in columns else columns)
        if key and not isinstance(records, FrameRecords):
            frame.index = pd.Index([row[self.config["am_frame_index"]] for row in records])
        return frame

    def _row_records(self, frame: pd.DataFrame) -> list[dict]:
        return FrameRecords(frame, index_key=self.config.get("am_frame_index"))

    def _row_inputs(self, frame: pd.DataFrame, records: list[dict]) -> list[dict]:
        if key := self.config.get("am_frame_key"):
            for record, position, label in zip(records, frame[key], frame.index.tolist(), strict=True):
                record[key] = position
                record[self.config["am_frame_index"]] = label
        return records

    def execute(self, data: dict[str, list[dict]]) -> tuple[list[dict], float]:
        if not isinstance(data, dict):
            raise ValueError(
                "am_rows requires a runner with explicit named input ports"
            )
        if self.config["action"] == "chunk_inputs":
            return chunk_inputs(data["source"], self.config), 0.0
        if self.config["action"] == "restore_chunks":
            return restore_chunks(data["source"], data["answers"], self.config), 0.0
        if self.config["action"] == "process_window":
            from am_docetl_runner import AdaptedDSLRunner

            cfg = self.config
            windows, _ = completed_count_windows(_frame(data["source"], cfg["columns"]), cfg["window"])
            body = cfg["body"]
            result, cost = [], 0.0
            for ordinal, window in enumerate(windows):
                inputs = {WINDOW_SOURCE_INPUT: {"type": "memory", "path": _records(window.frame)}}
                config = {**body, "datasets": inputs}
                child = getattr(self.runner, "am_child_runner", None)
                runner = (child(config, f"{cfg['name']}/windows/{ordinal}") if child is not None
                          else AdaptedDSLRunner(config, max_threads=self.max_threads))
                bind_frames(runner, {WINDOW_SOURCE_INPUT: window.frame})
                records, _ = runner.run()
                result.append(_frame(records, cfg.get("published", list(records[0] if records else {}))))
                cost += runner.total_cost
            frame = (pd.concat(result, ignore_index=True) if result
                     else pd.DataFrame(columns=cfg.get("published", [])))
            return _records(frame), cost
        if self.config["action"] == "cap_matches":
            cfg = self.config
            left, right, pairs = _join_inputs(data, cfg["schemas"])
            cost = 0.0

            def rank(records: list[dict]) -> list[dict]:
                nonlocal cost
                op = get_operation("map")(
                    self.runner, cfg["ranking"], self.default_model, self.max_threads
                )
                answer, spent = op.execute(records)
                cost += spent
                return answer

            kept = _cap_matches(
                pairs, left, right, cfg["k"], cfg["left_cols"], cfg["right_cols"], rank
            )
            return [p._asdict() for p in kept], cost
        return self._transform(data), 0.0

    def _transform(self, data: dict[str, list[dict]]) -> list[dict]:
        cfg, action = self.config, self.config["action"]
        if action in {
            "prepare_state", "state_inputs", "publish_state",
            "prepare_aggregate", "previous_reduce_inputs", "publish_aggregate",
            "prepare_groups", "group_membership_inputs", "group_join_inputs", "publish_groups",
        }:
            from .maintenance_graph import transform

            return transform(action, data, cfg)
        if action in {"membership_inputs", "publish_memberships"}:
            from .maintenance import model_payload
            from agent_memory.adapters.membership import (
                membership_partitions, membership_records, publish_memberships,
            )

            query = QueryExpr("sem_groupby", params=cfg["params"])
            parts = membership_partitions(query, _frame(data["source"], cfg["columns"]))
            if action == "membership_inputs":
                return [
                    {"partition": i, "payload": model_payload({"records": membership_records(query, part)})}
                    for i, part in enumerate(parts)
                ]
            answers = data["answers"]
            ids = [row["partition"] for row in answers]
            if len(ids) != len(parts) or set(ids) != set(range(len(parts))):
                raise ValueError("grouping omitted or duplicated a partition")
            by_id = {row["partition"]: row["rows"] for row in answers}
            frames = [publish_memberships(query, part, by_id[i], i) for i, part in enumerate(parts)]
            return _records(
                pd.concat(frames, ignore_index=True).loc[:, cfg["params"]["columns"]]
                if frames else pd.DataFrame(columns=cfg["params"]["columns"])
            )
        if action == "join_rank_inputs":
            left, right, pairs = _join_inputs(data, cfg["schemas"])
            return join_rank_inputs(pairs, left, right, cfg["k"], cfg["left_cols"], cfg["right_cols"])
        if action == "restore_join_ranking":
            pairs = [Match(r["left_id"], r["right_id"]) for r in data["matches"]]
            return [p._asdict() for p in restore_join_ranking(pairs, data["answers"], cfg["k"])]
        if action == "identity":
            return data["source"]
        if action == "rank_inputs":
            source = self._row_frame(data["source"], cfg["selected"])
            return self._row_inputs(source, rank_inputs(source, cfg["selected"]))
        if action == "restore_rank":
            return self._row_records(restore_rank(self._row_frame(data["source"], cfg["columns"]), data["ranked"], cfg["k"]))
        if action in {"map_inputs", "filter_inputs"}:
            source = self._row_frame(data["source"], cfg["columns"])
            selected = cfg["selected"] if action == "map_inputs" else None
            return self._row_inputs(source, to_records(source, index_key=INDEX_KEY, selected=selected))
        if action in {"restore_map", "restore_flat_map", "restore_filter"}:
            source = self._row_frame(data["source"], cfg["columns"])
            if action == "restore_filter":
                return self._row_records(from_records(data["kept"], index_key=INDEX_KEY, source=source, written=()))
            if action == "restore_flat_map":
                declared = [ColumnSpec(name) for name in cfg["outputs"]]
                return self._row_records(restore_flat_map(source, data["answers"], declared, cfg["ordinal_col"]))
            return self._row_records(restore_map(source, data["answers"], cfg["outputs"]))
        if action in {"over_array_agg", "window_groups"}:
            frames = {
                port: _frame(data[port], cols) for port, cols in cfg["schemas"].items()
            }
            if action == "window_groups":
                active = active_windows(
                    frames["emit"], frames.get("history", frames["emit"]),
                    {"rows": tuple(cfg["window"]["rows"])},
                )
                return [{"position": pos, "rows": _records(frame.loc[:, cfg["selected"]])}
                        for pos, frame in active]
            refs = {
                port: QueryExpr(
                    "materialized_view", params={"name": port, "columns": tuple(cols)}
                )
                for port, cols in cfg["schemas"].items()
            }
            window = dict(cfg["window"])
            if "history" in refs:
                window["frame_source"] = refs["history"]
            over = QueryExpr("over", (refs["emit"],), window)
            q = QueryExpr("array_agg", (over,), cfg["params"])
            return _records(
                relational.execute_over_array_agg(
                    q, frames, lambda ref, inputs: inputs[ref.params["name"]]
                )
            )
        if action in RELATIONAL_STEPS:
            frames, children = {}, []
            for i, schema in enumerate(cfg["schemas"]):
                port = f"p{i}"
                frames[port] = self._row_frame(data[port], schema)
                child = _port_relation(port, schema, cfg["aliases"][i] if action == "join" else None)
                if "group_keys" in cfg:
                    child = QueryExpr("group_by", (child,), {"keys": cfg["group_keys"]})
                children.append(child)
            params = cfg["params"]
            if action == "select" and (key := cfg.get("am_frame_key")):
                params = {**params, "columns": [*params["columns"], key]}
            if action == "assign":
                params = {**params, "assignments": dict(params["assignments"])}
            if "aggregates" in params:
                params = {**params, "aggregates": [
                    AGGREGATE_SPECS[name](**fields) for name, fields in params["aggregates"]
                ]}
            q = QueryExpr(action, tuple(children), params)

            def read_port(
                child: QueryExpr, inputs: Mapping[str, pd.DataFrame]
            ) -> pd.DataFrame:
                if child.op == "group_by":
                    return relational.execute_group_by(child, inputs, read_port)
                source = child.inputs[0] if child.op == "alias" else child
                return inputs[source.params["name"]]

            return self._row_records(RELATIONAL_STEPS[action](q, frames, read_port))
        if action == "representatives":
            raw = data["source"]
            frame = _frame(raw, cfg["columns"])
            members = []
            offset = 0
            for part, bucket in enumerate(
                partition_positions(frame, cfg.get("partitions", ()))
            ):
                positions = list(bucket)
                texts, ids = group_representatives(
                    frame.iloc[positions], cfg["selected"]
                )
                members.extend(
                    {
                        "row": raw[pos],
                        "pos": int(pos),
                        "part": part,
                        "rep": offset + i,
                        "text": texts[i],
                    }
                    for pos, i in zip(positions, ids, strict=True)
                )
                offset += len(texts)
            return members
        if action == "pairs":
            pairs = []
            for _, members in groupby(data["members"], itemgetter("part")):
                reps = {r["rep"]: r["text"] for r in members}
                for a, b in combinations(reps, 2):
                    pairs.append(
                        {
                            INDEX_KEY: len(pairs),
                            "a": a,
                            "b": b,
                            "left": reps[a],
                            "right": reps[b],
                        }
                    )
            return pairs
        if action == "membership":
            members = data["members"]
            uf = UnionFind(len({r["rep"] for r in members}))
            for r in data["edges"]:
                uf.union(r["a"], r["b"])
            ids: dict[int, int] = {}
            result = [{} for _ in members]
            for r in members:
                result[r["pos"]] = {
                    **r["row"],
                    GROUP_ID_COLUMN: ids.setdefault(uf.find(r["rep"]), len(ids)),
                }
            source = data.get("source")
            if isinstance(source, FrameRecords):
                frame = source.frame.copy()
                frame[GROUP_ID_COLUMN] = [r[GROUP_ID_COLUMN] for r in result]
                return _records(frame)
            return result
        if action == "reduce_groups":
            cols, keys = cfg["columns"], cfg["keys"]
            if cfg["semantic"]:
                frame = _frame(data["source"], [*cols, GROUP_ID_COLUMN])
                frame.attrs["agent_memory_sem_groupby_partition_by"] = cfg.get(
                    "partitions", ()
                )
                groups = _groups_for_aggregate(frame)
            else:
                frame = _frame(data["source"], cols)
                groups = (
                    _groups_by_keys(frame, keys)
                    if keys
                    else ([({}, frame)] if len(frame) else [])
                )
            return [{"keys": public, "rows": _records(part)} for public, part in groups]
        if action == "reduce_inputs":
            return [
                {**{c: r[c] for c in cfg["selected"]}, cfg["key"]: i}
                for i, g in enumerate(data["groups"])
                for r in g["rows"]
            ]
        if action == "restore_reduce":
            groups = data["groups"]
            reductions = cfg.get("reductions")
            if reductions is None:  # Previously exported graphs have a single answers port.
                reductions = [{"port": "answers", "key": cfg["key"], "outputs": cfg["outputs"]}]
            answers = [
                index_reduce_answers(data[d["port"]], d["key"], d["outputs"], len(groups))
                for d in reductions
            ]
            if "aggregates" in cfg:
                specs = [
                    None if d is None else LOCAL_AGGREGATES[d[0]](**d[1])
                    for d in cfg["aggregates"]
                ]
                positions = (i for i, spec in enumerate(specs) if spec is None)
                by_spec = dict(zip(positions, answers, strict=True))
                result = []
                for i, g in enumerate(groups):
                    row = relational.aggregate_group_row(
                        g["keys"],
                        _frame(g["rows"], cfg["columns"]),
                        specs,
                        {position: fields[i] for position, fields in by_spec.items()},
                    )
                    result.append({c: row[c] for c in cfg["published"]})
                return _reduce_records(result, groups, cfg["published"], specs)
            (single,) = answers
            result = [group_record(g["keys"], single[i]) for i, g in enumerate(groups)]
            return _reduce_records(result, groups, cfg.get("published"))
        if action == "restore_windows":
            positions = [g["position"] for g in data["groups"]]
            answers = index_reduce_answers(data["answers"], cfg["key"], cfg["outputs"], len(positions))
            return _records(restore_windows(
                _frame(data["emit"], cfg["columns"]), positions, answers, cfg["outputs"],
            ))
        if action in {"keyed_left_slots", "predicate_left_slots"}:
            left, right = (
                _frame(data[s], cols).reset_index(drop=True)
                for s, cols in zip(("left", "right"), cfg["schemas"], strict=True)
            )
            if left.empty or right.empty:
                return []
            if action == "keyed_left_slots":
                eligible = exact_join_pairs(left, right, cfg["keys"])
            else:
                children = tuple(_port_relation(side, cols, alias) for side, cols, alias in
                                 zip(("left", "right"), cfg["schemas"], cfg["aliases"], strict=True))
                eligible = relational.predicate_join_row_ids(
                    QueryExpr("sem_join", children), left, right, on=cfg["predicates"]
                )
            return left_verdict_records(left, cfg["selected"], eligible)
        if action == "join_slots":
            side = cfg["side"]
            frame = _frame(data["source"], cfg["columns"]).reset_index(drop=True)
            return [
                {f"{side}_id": i, **_slots(frame, i, side, cfg["selected"])}
                for i in range(len(frame))
            ]
        if action == "assemble_join":
            left, right, pairs = _join_inputs(data, cfg["schemas"])
            return _records(
                _assemble(
                    left, right, pairs, how=cfg["how"], id_columns=cfg["id_columns"]
                )
            )
        raise NotImplementedError(action)


def _reduce_records(
    rows: list[dict], groups: list[dict], columns: list[str] | None, aggregates: tuple | list = (),
) -> list[dict]:
    """Keep group-key dtypes when the caller supplied in-memory frames."""
    frame = relational.aggregate_result(rows, columns or list(rows[0] if rows else {}), aggregates)
    if groups and isinstance(groups[0]["rows"], FrameRecords):
        source = groups[0]["rows"].frame
        for name in groups[0]["keys"]:
            frame[name] = pd.Series([group["keys"][name] for group in groups], dtype=source[name].dtype)
    return _records(frame)
