"""Exported Map, Filter and FlatMap preserve their public row contracts."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
import yaml
from docetl.operations.map import MapOperation
from docetl.operations.utils.api import APIWrapper

from adapter_support import build_docetl_adapter, canned_model
from agent_memory import Log
from agent_memory.adapters.docetl.adapter import DocetlAdapter
from agent_memory.adapters.docetl.reserved import INDEX_KEY, KEEP_KEY, ROWS_KEY
from agent_memory.policy.logical import QueryExpr

AdaptedDSLRunner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner


@pytest.mark.parametrize(
    "selected", [None, ("body",), ()], ids=["all", "subset", "none"]
)
@pytest.mark.parametrize(
    "composed", [False, True], ids=["standalone", "between-selects"]
)
def test_exported_map(selected: tuple[str, ...] | None, composed: bool) -> None:
    source = pd.DataFrame(
        {
            "id": [2**53, 2**53 + 1],
            "body": ["alpha", "beta"],
            "private": ["SECRET_A", "SECRET_B"],
            "tag": ["old", "old"],
        },
        index=[7, 7],
    )
    log = Log({c: c for c in source.columns})
    parent = log.select(["private", "id", "body", "tag"]) if composed else log
    mapped = parent.sem_map(
        input_cols=selected,
        instruction="Classify this record",
        output_cols={"tag": "label", "version": "version"},
    )
    q = (mapped.select(["tag", "id", "version"]) if composed else mapped).expr
    expected = source.assign(
        tag=["A", "B"] if selected != () else ["X", "X"], version="v1"
    )
    if composed:
        expected = expected[["tag", "id", "version"]]

    def label(raw: str) -> str:
        return "A" if "alpha" in raw else "B" if "beta" in raw else "X"

    with canned_model(map_answers={"tag": label, "version": "v1"}) as server:
        adapter = build_docetl_adapter(server.base_url)
        cfg = yaml.safe_load(yaml.safe_dump(adapter.export_pipeline(q)))
        assert sum(op["type"] == "map" for op in cfg["operations"]) == 1
        cfg["datasets"]["log"]["path"] = source.to_dict("records")
        direct = adapter.execute(q, {"log": source})
        split = len(server.requests)
        actual, _ = AdaptedDSLRunner(cfg).run()

    assert actual == direct.to_dict("records") == expected.to_dict("records")
    assert list(actual[0]) == list(expected.columns)
    assert split == len(server.requests) - split == len(source)

    def prompts(requests: list[dict]) -> list[str]:
        return sorted(json.dumps(r["messages"], sort_keys=True) for r in requests)

    messages = prompts(server.requests[:split])
    assert messages == prompts(server.requests[split:])
    assert all(INDEX_KEY not in m for m in messages)
    assert all(("SECRET_" in m) == (selected is None) for m in messages)
    assert all(("alpha" in m or "beta" in m) == (selected != ()) for m in messages)

def test_exported_map_restores_positions_and_rejects_missing_answers() -> None:
    q = (
        Log({"id": "id"})
        .sem_map(input_cols=(), instruction="Label", output_cols=["tag"])
        .expr
    )
    cfg = DocetlAdapter(model="openai/canned-model").export_pipeline(q)
    cfg["datasets"]["log"]["path"] = [{"id": "A"}, {"id": "B"}]
    answers = [{INDEX_KEY: 1, "tag": "second"}, {INDEX_KEY: 0, "tag": "first"}]
    with patch.object(MapOperation, "execute", return_value=(answers, 0)):
        assert AdaptedDSLRunner(cfg).run()[0] == [
            {"id": "B", "tag": "second"},
            {"id": "A", "tag": "first"},
        ]
    with patch.object(MapOperation, "execute", return_value=(answers[:1], 0)):
        with pytest.raises(RuntimeError, match="missing .*0"):
            AdaptedDSLRunner(cfg).run()
    cfg["datasets"]["log"]["path"] = []
    with canned_model() as server:
        cfg["default_lm_api_base"] = server.base_url
        assert AdaptedDSLRunner(cfg).run()[0] == []
        assert not server.requests


def query(composed: bool) -> QueryExpr:
    log = Log({"id": "identifier", "body": "text", "extra": "context"})
    parent = log.select(["body", "id"]) if composed else log
    kept = parent.sem_filter(instruction="Should we keep {body}?")
    if composed:
        kept = kept.sem_map(
            input_cols=["body"], output_cols=["tag"], instruction="Label {body}"
        )
    return kept.expr

@pytest.mark.parametrize(
    "composed", [False, True], ids=["standalone", "select-filter-map"]
)
@pytest.mark.parametrize(
    "body",
    [["accept", "reject", "accept"], ["reject"], []],
    ids=["mixed", "all-false", "empty"],
)
def test_exported_filter_rows(composed: bool, body: list[str]) -> None:
    rows = [
        {"id": 2**53 + i + 1, "body": b, "extra": "carry"} for i, b in enumerate(body)
    ]
    source = pd.DataFrame(rows, columns=["id", "body", "extra"], index=[7] * len(rows))
    expected = [
        ({"body": r["body"], "id": r["id"], "tag": "kept"} if composed else r)
        for r in rows
        if r["body"] == "accept"
    ]
    q = query(composed)
    with canned_model("accept", map_answers={"tag": "kept"}) as server:
        adapter = build_docetl_adapter(server.base_url)
        cfg = yaml.safe_load(yaml.safe_dump(adapter.export_pipeline(q)))
        cfg["datasets"]["log"]["path"] = rows
        assert sum(op["type"] == "am_filter" for op in cfg["operations"]) == 1
        direct = adapter.execute(q, {"log": source})
        split = len(server.requests)
        actual, _ = AdaptedDSLRunner(cfg).run()

    assert actual == direct.to_dict("records") == expected
    assert all(list(row) == list(direct.columns) for row in actual)
    assert (
        len(server.requests) - split
        == split
        == len(rows) + (len(expected) if composed else 0)
    )

@pytest.mark.parametrize("composed", [False, True])
@pytest.mark.parametrize("missing", [False, True], ids=["string-false", "no-answer"])
def test_exported_filter_bad_answer_fails(composed: bool, missing: bool) -> None:
    rows = [{"id": 1, "body": "item", "extra": "carry"}]
    q = query(composed)
    with canned_model(map_answers={KEEP_KEY: "false"}) as server:
        adapter = build_docetl_adapter(server.base_url)
        cfg = adapter.export_pipeline(q)
        cfg["datasets"]["log"]["path"] = rows
        for execute in (
            lambda: adapter.execute(q, {"log": pd.DataFrame(rows)}),
            lambda: AdaptedDSLRunner(cfg).run(),
        ):
            if missing:
                with (
                    patch.object(
                        APIWrapper,
                        "call_llm",
                        return_value=SimpleNamespace(
                            validated=False, response=None, total_cost=0.0
                        ),
                    ),
                    pytest.raises(
                        RuntimeError, match="needs exactly one boolean answer"
                    ),
                ):
                    execute()
            else:
                with pytest.raises(
                    RuntimeError, match="needs exactly one boolean answer|not a boolean"
                ):
                    execute()


@pytest.mark.parametrize("composed", [False, True])
@pytest.mark.parametrize("ordinal", [None, "item_no"])
def test_flat_map_expansion(composed: bool, ordinal: str | None) -> None:
    rows = [
        {"source": 2**53 + i, "body": body}
        for i, body in enumerate(["emit-many", "emit-none", "emit-one"])
    ]
    source = pd.DataFrame(rows, index=[7, 7, 7])
    q = Log({"source": "id", "body": "text"}).sem_flat_map(
        input_cols=["body"], instruction="Expand {body}", output_cols=["value"],
        ordinal_col=ordinal,
    )
    if composed:
        q = q.select(["source", "value"] + ([ordinal] if ordinal else []))

    values = [0, None, "007", "null", 2**53 + 1]
    expected = [
        {**({"source": r["source"]} if composed else r), "value": v,
         **({ordinal: j} if ordinal else {})}
        for r, outputs in zip(rows, [values, [], ["last"]], strict=True)
        for j, v in enumerate(outputs)
    ]
    def answer(raw: str) -> list[dict]:
        if "emit-many" in raw:
            return [{"value": v} for v in values]
        return [{"value": "last"}] if "emit-one" in raw else []

    with canned_model(map_answers={ROWS_KEY: answer}) as server:
        adapter = build_docetl_adapter(server.base_url)
        cfg = yaml.safe_load(yaml.safe_dump(adapter.export_pipeline(q.expr)))
        assert sum(op["type"] == "map" for op in cfg["operations"]) == 1
        direct = adapter.execute(q.expr, {"log": source}).to_dict("records")
        split = len(server.requests)
        cfg["datasets"]["log"]["path"] = rows
        actual, _ = AdaptedDSLRunner(cfg).run()
        messages = [json.dumps(r["messages"], sort_keys=True) for r in server.requests]
        assert sorted(messages[:split]) == sorted(messages[split:])
        assert split == len(rows)
        assert all(INDEX_KEY not in m and str(2**53) not in m for m in messages)
    # JSON also distinguishes numbers from numerically equal floats or booleans.
    assert json.dumps(expected) == json.dumps(actual) == json.dumps(direct)

@pytest.mark.parametrize(
    ("answers", "error", "reason"),
    [
        ([], RuntimeError, "missing"),
        ([{INDEX_KEY: 0, ROWS_KEY: "not json"}], ValueError, "JSON"),
        ([{INDEX_KEY: 0, ROWS_KEY: '{"rows":[{}]}'}], ValueError, "missing required keys"),
    ],
)
def test_failed_flat_map_is_not_zero_outputs(answers: list[dict], error: type[Exception], reason: str) -> None:
    q = Log().sem_flat_map(input_cols=(), instruction="Extract", output_cols=["value"]).expr
    rows = [{"message": "one"}]
    with canned_model() as server, patch.object(MapOperation, "execute", return_value=(answers, 0)):
        adapter = build_docetl_adapter(server.base_url)
        cfg = adapter.export_pipeline(q)
        cfg["datasets"]["log"]["path"] = rows
        with pytest.raises(error, match=reason):
            adapter.execute(q, {"log": pd.DataFrame(rows)})
        with pytest.raises(error, match=reason):
            AdaptedDSLRunner(cfg).run()
