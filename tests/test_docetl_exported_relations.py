"""Check deterministic graph steps and their use inside actual maintenance plans."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest
import yaml
from docetl.operations.utils.api import APIWrapper

from adapter_support import build_docetl_adapter, canned_model
import agent_memory as am
from agent_memory import Log, Memory, array_agg, collect_list
from agent_memory import min as min_agg
from agent_memory.adapters import DocetlAdapter
from agent_memory.policy.logical import QueryExpr
from agent_memory.policy.relation import Relation

AdaptedDSLRunner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner
BIG = 2**53 + 1


def _table(name: str, *columns: str) -> Relation:
    return Relation(
        QueryExpr("materialized_view", params={"name": name, "columns": columns})
    )


def _compare(
    adapter: DocetlAdapter,
    q: QueryExpr,
    inputs: dict[str, pd.DataFrame],
    expected: list[dict[str, Any]],
    *,
    deterministic: bool = True,
) -> None:
    cfg = yaml.safe_load(yaml.safe_dump(adapter.export_pipeline(q)))
    for name, dataset in cfg["datasets"].items():
        dataset["path"] = inputs[name].to_dict("records")
    if deterministic:
        assert {op["type"] for op in cfg["operations"]} == {"am_rows"}
    direct = adapter.execute(q, inputs).astype(object)
    reference = direct.where(direct.notna(), None).to_dict("records")
    rows, _ = AdaptedDSLRunner(cfg).run()
    # Compare column order and JSON scalar types as well as multiplicity.
    assert json.dumps(rows) == json.dumps(reference) == json.dumps(expected)


@pytest.mark.parametrize("dtype", ["Int64", "object"])
def test_nullable_filter(dtype: str) -> None:
    log = Log({"x": "value", "y": "other value"})
    frame = pd.DataFrame({"x": pd.array([1, None, BIG, BIG], dtype=dtype),
                          "y": pd.array([1, 1, None, BIG - 1], dtype=dtype)},
                         index=[7, 7, 3, 7])
    x, y = log.col("x"), log.col("y")
    last = {"x": BIG, "y": BIG - 1}
    for predicate, expected in [
        (x != 1, [{"x": BIG, "y": None}, last]),
        (x != y, [last]), (x > y, [last]), (x == y, [{"x": 1, "y": 1}]),
        (x.is_null(), [{"x": None, "y": 1}]),
    ]:
        _compare(DocetlAdapter(), log.filter(predicate).expr, {"log": frame}, expected)


def test_semantic_fields_do_not_replace_group_keys() -> None:
    class Partitioned(Memory):
        log = Log({"g": "group", "v": "text"})
        groups = log.sem_groupby(input_cols=["v"], partition_by=["g"], instruction="Group notes.", membership=None).sem_agg(
            input_cols=["v"], output_cols=["v"], instruction="Summarize."
        )

    log = Log({"g": "group", "v": "text"})
    data = pd.DataFrame([{"g": "A", "v": "note"}])
    expected = [{"g": "A", "v": "summary"}]
    plan = Partitioned.differentiate_policy()
    node = plan.nodes[plan.view_outputs["groups"]]
    assert node.maintenance_query is not None
    fields = dict(input_cols=["v"], output_cols=["v"], instruction="Summarize.")
    by_key = log.group_by("g")
    # The public API now rejects declaring a group key as a generated field.
    with pytest.raises(ValueError, match="conflict"):
        by_key.sem_agg(**{**fields, "output_cols": ["g", "v"]})
    with canned_model(map_answers={"g": "MODEL-GUESS", "v": "summary"}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        for q in (by_key.sem_agg(**fields).expr, by_key.agg(am.sem_agg(**fields)).expr,
                  Partitioned.spec().views["groups"].query):
            _compare(adapter, q, {"log": data}, expected, deterministic=False)
        _compare(adapter, node.maintenance_query, {
            node.node_id: data.iloc[:0], node.input_node_ids[0] + "__inserted": data,
        }, expected, deterministic=False)


@pytest.mark.parametrize("op", ["union", "subtract", "array_cat", "explode", "unnest"])
@pytest.mark.parametrize("empty", [False, True])
def test_table_operations(op: str, empty: bool) -> None:
    a, b = _table("a", "v"), _table("b", "v")
    if op in {"union", "subtract"}:
        q = a.union(b) if op == "union" else a.subtract(b)
        left, right = [BIG, BIG, 3], [3, 4]
        expected = [{"v": x} for x in ([BIG, 3, 4] if op == "union" else [BIG, BIG])]
    elif op == "array_cat":
        q = a.array_cat(b, column="v")
        left, right = ["[1, 1]"], ["[2]"]
        expected = [{"v": "[1, 1, 2]"}]
    elif op == "explode":
        q = a.explode(column="v", output_col="item")
        left, right = [f"[{BIG}, null]", "[]", "[0]"], []
        expected = [
            {"v": left[0], "item": BIG},
            {"v": left[0], "item": None},
            {"v": left[2], "item": 0},
        ]
    else:
        q = a.unnest(column="v", fields={"z": "n", "a": "text"})
        left, right = [json.dumps({"z": BIG, "a": "007"}), '{"z":null,"a":"null"}'], []
        expected = [{"n": BIG, "text": "007"}, {"n": None, "text": "null"}]
    frames = {
        name: pd.DataFrame({"v": [] if empty else values})
        for name, values in (("a", left), ("b", right))
    }
    with patch.object(APIWrapper, "call_llm", side_effect=AssertionError):
        _compare(DocetlAdapter(), q.expr, frames, [] if empty else expected)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("op", ["min", "array", "group_min", "group_array", "specs"])
def test_deterministic_aggregates(op: str, empty: bool) -> None:
    table = _table("source", "g", "part", "v")
    grouped = table.group_by(["g", "part"])
    data = [("b", 1, BIG), ("a", 1, None), ("b", 1, BIG), ("b", 2, 0)]
    frame = pd.DataFrame([] if empty else data, columns=["g", "part", "v"], dtype=object)

    def records(values: list[int | None]) -> str:
        return json.dumps([{"v": v} for v in values])

    groups = [("b", 1, [BIG, BIG]), ("a", 1, [None]), ("b", 2, [0])]
    if op == "min":
        query = table.min(column="v", output_col="low")
        expected = [{"low": None if empty else 0}]
    elif op == "array":
        query = table.array_agg(columns=["v"], output_col="items")
        expected = [{"items": records([] if empty else [BIG, None, BIG, 0])}]
    elif op == "group_array":
        query = grouped.array_agg(columns=["v"], output_col="items")
        expected = [{"g": g, "part": p, "items": records(v)} for g, p, v in groups]
    else:
        if op == "group_min":
            query = grouped.min(column="v", output_col="low")
        else:
            query = grouped.agg(
                min_agg(column="v", output_col="low"),
                collect_list(column="v", output_col="values"),
                array_agg(columns=["v"], output_col="items"),
            )
        expected = [
            {"g": g, "part": p, "low": v[0],
             **({"values": json.dumps(v), "items": records(v)} if op == "specs" else {})}
            for g, p, v in sorted(groups)
        ]
    if empty and op not in {"min", "array"}:
        expected = []
    with patch.object(APIWrapper, "call_llm", side_effect=AssertionError):
        _compare(DocetlAdapter(), query.expr, {"source": frame}, expected)


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "left_anti"])
def test_key_join(how: str) -> None:
    cols = ["k", "part", "id"]
    a, b = (_table(s, *cols).alias(s) for s in ("a", "b"))
    q = a.join(b, on=["k", "part"], how=how)
    left = [(1, 1, BIG), (1, 1, BIG), (1, 2, BIG + 1)]
    right = [(1, 1, BIG + 2), (1, 3, BIG + 3)]
    hits = [(1, 1, BIG, BIG + 2)] * 2
    if how in {"left", "outer"}:
        hits.append((1, 2, BIG + 1, None))
    if how in {"right", "outer"}:
        hits.append((1, 3, None, BIG + 3))
    expected = [dict(zip(cols[:2] + ["id:a", "id:b"], v, strict=True)) for v in hits]
    if how == "left_anti":
        expected = [dict(zip(cols, left[-1], strict=True))]
    frames = {
        "a": pd.DataFrame(left, columns=cols),
        "b": pd.DataFrame(right, columns=cols),
    }
    with patch.object(APIWrapper, "call_llm", side_effect=AssertionError):
        _compare(DocetlAdapter(), q.expr, frames, expected)


def test_unqualified_compound_predicate() -> None:
    a, b = _table("a", "x", "v"), _table("b", "y", "w")
    q = a.join(b, on=[a.col("x") == b.col("y"), a.col("v") > b.col("w")])
    inputs = {
        "a": pd.DataFrame({"x": [BIG, BIG], "v": [1, 3]}),
        "b": pd.DataFrame({"y": [BIG, BIG + 1], "w": [2, 0]}),
    }
    with patch.object(APIWrapper, "call_llm", side_effect=AssertionError):
        _compare(
            DocetlAdapter(),
            q.expr,
            inputs,
            [{"x:left": BIG, "v:left": 3, "y:right": BIG, "w:right": 2}],
        )


def test_predicate_outer_not_exportable() -> None:
    a, b = (_table(s, "id").alias(s) for s in ("a", "b"))
    with pytest.raises(NotImplementedError, match="only how='inner'"):
        DocetlAdapter().export_pipeline(
            a.join(b, how="outer", on=a.col("id") != b.col("id")).expr
        )


def test_compiled_inequality_join() -> None:
    class Pairs(Memory):
        log = Log({"id": "identifier"})
        _a, _b = log.alias("a"), log.alias("b")
        pairs = _a.join(_b, on=_a.col("id") != _b.col("id"))

    plan = Pairs.differentiate_policy()
    node = plan.nodes[plan.view_outputs["pairs"]]
    q = node.maintenance_query
    assert q is not None
    src = node.input_node_ids[0]
    cols = ["id:a", "id:b"]
    old = [(1, 2), (2, 1)]
    inputs = {
        src: pd.DataFrame({"id": [1, 2]}),
        src + "__inserted": pd.DataFrame({"id": [2, 3]}),
        node.node_id: pd.DataFrame(old, columns=cols),
    }
    pairs = old + [(2, 1), (3, 1), (3, 2)] + [(1, 2), (1, 3), (2, 3)] + [(2, 3), (3, 2)]
    with patch.object(APIWrapper, "call_llm", side_effect=AssertionError):
        _compare(
            DocetlAdapter(), q, inputs, [dict(zip(cols, p, strict=True)) for p in pairs]
        )


def test_compiled_summary_deduplicates_before_reduce() -> None:
    class Summary(Memory):
        log = Log({"x": "value"})
        summary = log.sem_agg(
            input_cols=["x"], output_cols=["x"], instruction="Summarize."
        )

    plan = Summary.differentiate_policy()
    node = plan.nodes[plan.view_outputs["summary"]]
    q = node.maintenance_query
    assert q is not None
    inputs = {
        node.node_id: pd.DataFrame({"x": ["OLD_ENTRY"]}),
        node.input_node_ids[0] + "__inserted": pd.DataFrame(
            {"x": ["OLD_ENTRY", "NEW_ENTRY", "NEW_ENTRY"]}
        ),
    }
    with canned_model(map_answers={"x": "combined"}) as server:
        _compare(
            build_docetl_adapter(server.base_url),
            q,
            inputs,
            [{"x": "combined"}],
            deterministic=False,
        )
        assert len(server.requests) == 2
        for request in server.requests:
            prompt = request["messages"][-1]["content"]
            assert [
                line.strip() for line in prompt.splitlines() if "ENTRY" in line
            ] == [
                "x: OLD_ENTRY",
                "x: NEW_ENTRY",
            ]


@pytest.mark.parametrize("grouped", [False, True], ids=["global", "keyed"])
def test_compiled_numeric_updates(grouped: bool) -> None:
    class Metrics(Memory):
        log = Log({"k": "key", "v": "value"})
        metrics = (log.group_by("k") if grouped else log).agg(
            am.count(output_col="n"), am.sum(column="v", output_col="s"),
            am.avg(column="v", output_col="mean"),
        )

    plan = Metrics.differentiate_policy()
    public = plan.nodes[plan.view_outputs["metrics"]]
    state = plan.nodes[public.input_node_ids[0]]
    update = state.maintenance_query
    assert update is not None and update.op == "aggregate_state_update"
    source, = state.input_node_ids
    full = Metrics.spec().views["metrics"].query
    adapter = DocetlAdapter()
    queries = (full, state.query, update, public.query)
    graphs = {q.op: yaml.safe_dump(adapter.export_pipeline(q)) for q in queries}

    def run(q: QueryExpr, inputs: dict[str, pd.DataFrame]) -> list[dict]:
        cfg = yaml.safe_load(graphs[q.op])
        assert set(cfg["datasets"]) == set(inputs)
        assert all(step["type"] == "am_rows" for step in cfg["operations"])
        for name, frame in inputs.items():
            cfg["datasets"][name]["path"] = frame.to_dict("records")
        rows, _ = AdaptedDSLRunner(cfg).run()
        direct = adapter.execute(q, inputs).astype(object)
        assert json.dumps(rows) == json.dumps(direct.where(direct.notna(), None).to_dict("records"))
        return rows

    def frame(rows: list[tuple]) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=["k", "v"], dtype=object)

    a, missing, b = ("a", 2), ("a", None), ("b", 8)
    steps = [
        ([], [], (0, None, None), []),
        ([a, missing, b], [], (3, 10, 5), [("a", 2, 2, 2), ("b", 1, 8, 8)]),
        ([a], [], (4, 12, 4), [("a", 3, 4, 2), ("b", 1, 8, 8)]),
        ([], [a, a], (2, 8, 8), [("a", 1, None, None), ("b", 1, 8, 8)]),
        ([], [missing], (1, 8, 8), [("b", 1, 8, 8)]),
        ([], [b], (0, None, None), []),
    ]
    live: list[tuple] = []
    with patch.object(APIWrapper, "call_llm", side_effect=AssertionError):
        initial = run(state.query, {source: frame(live)})
        hidden = pd.DataFrame(initial, columns=state.output_columns, dtype=object)
        for added, removed, total, by_key in steps:
            live.extend(added)
            for row in removed:
                live.remove(row)
            if added or removed:
                rows = run(update, {
                    state.node_id: hidden, source + "__inserted": frame(added),
                    source + "__retracted": frame(removed),
                })
                hidden = pd.DataFrame(rows, columns=state.output_columns, dtype=object)
            expected = [dict(zip(public.output_columns, values, strict=True))
                        for values in (by_key if grouped else [total])]
            assert run(public.query, {state.node_id: hidden}) == expected
            assert run(full, {"log": frame(live)}) == expected


@pytest.mark.parametrize("copy_first", [False, True])
def test_exported_assign_order(copy_first: bool, tmp_path: Path) -> None:
    log = Log({"z": "integer"})
    view = (
        log.assign(a=log.col("z"), z=2)
        if copy_first
        else log.assign(z=2, a=log.col("z"))
    )
    adapter = DocetlAdapter(model="openai/canned-model")
    src = pd.DataFrame({"z": [1]})
    expected = [{"z": 2, "a": 1 if copy_first else 2}]
    assert adapter.execute(view.expr, {"log": src}).to_dict("records") == expected

    cfg = adapter.export_pipeline(view.expr)
    cfg["datasets"]["log"]["path"] = src.to_dict("records")
    path = tmp_path / "assign.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=True))
    assert AdaptedDSLRunner(cfg).run()[0] == expected
    assert AdaptedDSLRunner.from_yaml(path).run()[0] == expected

@pytest.mark.parametrize("count", [0, 1, 2])
def test_empty_projection_preserves_row_count(count: int) -> None:
    query = Log().select([]).assign(flag=1).expr
    rows = [{"message": "same"} for _ in range(count)]
    source = pd.DataFrame(rows, columns=["message"])
    expected = [{"flag": 1} for _ in range(count)]

    adapter = DocetlAdapter(model="openai/canned-model")
    assert adapter.execute(query, {"log": source}).to_dict("records") == expected
    cfg = adapter.export_pipeline(query)
    cfg["datasets"]["log"]["path"] = rows
    assert AdaptedDSLRunner(cfg).run()[0] == expected


@pytest.mark.parametrize(
    ("values", "n", "expected"),
    [
        ([4, 4, 9], 2, [4, 4]),
        ([4, 4, 9], 0, []),
        ([4, 9], 3, [4, 9]),
        ([], 1, []),
    ],
)
def test_exported_limit(values: list[int], n: int, expected: list[int]) -> None:
    adapter = DocetlAdapter(model="openai/canned-model")
    q = Log({"value": "integer"}).limit(n).expr
    frame = pd.DataFrame({"value": values})
    direct = adapter.execute(q, {"log": frame})
    cfg = yaml.safe_load(yaml.safe_dump(adapter.export_pipeline(q)))
    cfg["datasets"]["log"]["path"] = frame.to_dict("records")
    runner = AdaptedDSLRunner(cfg)
    rows, _ = runner.run()
    assert rows == direct.to_dict("records") == [{"value": v} for v in expected]
    assert runner.total_cost == 0

def test_limit_between_projection_and_assign() -> None:
    adapter = DocetlAdapter(model="openai/canned-model")
    q = Log().select([]).limit(2).assign(flag=1).expr
    frame = pd.DataFrame({"message": ["a", "b", "c"]})
    direct = adapter.execute(q, {"log": frame})
    cfg = adapter.export_pipeline(q)
    cfg["datasets"]["log"]["path"] = frame.to_dict("records")
    assert AdaptedDSLRunner(cfg).run()[0] == direct.to_dict("records") == [{"flag": 1}] * 2
