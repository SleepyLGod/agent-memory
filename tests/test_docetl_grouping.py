"""Exercise grouping and reduction with the real operators and a loopback model."""

from dataclasses import replace
from collections.abc import Callable
from typing import Any
import json

import pandas as pd
import pytest

import agent_memory as am
from agent_memory.adapters.docetl.grouping import GROUP_ID_COLUMN, reduce_groups
from agent_memory.planner import PolicyDifferentiator
from agent_memory.policy.logical import ColumnSpec, MemorySpec, MemoryView, QueryExpr
from agent_memory.policy.schema import output_columns
from agent_memory.runtime.executor import PolicyExecutor
from adapter_support import build_docetl_adapter, canned_model


def test_group_keys_preserve_occurrences_and_exact_integers() -> None:
    base = 2**53
    frame = pd.DataFrame(
        {"id": [base, base + 1, base, base], "p": [0, 0, 0, 1], "weight": [0.1] * 4},
        index=pd.Index([7, 7, 8, 9]),
    )
    q = QueryExpr(
        "sem_groupby",
        (QueryExpr("log"),),
        {"instruction": "Group by {id}", "input_cols": ["id"], "partition_by": ["p"]},
    )
    with canned_model() as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        result = adapter.execute(q, {"log": frame})
        assert result[GROUP_ID_COLUMN].tolist() == [0, 1, 0, 2]
        pd.testing.assert_frame_equal(result.drop(columns=GROUP_ID_COLUMN), frame)
        assert len(endpoint.requests) == 1
        assert str(base + 1) in str(endpoint.requests)
        assert adapter.execute(q, {"log": frame.iloc[:0]}).empty
        adapter.execute(q, {"log": frame.iloc[:1]})
        assert len(endpoint.requests) == 1


def _grouped_subtree(q: QueryExpr) -> QueryExpr:
    if q.op in {"agg", "sem_agg"} and q.inputs[0].op == "sem_groupby":
        return q
    return _grouped_subtree(q.inputs[0])


@pytest.mark.parametrize("view", ["topics", "entities", "facts"])
def test_policy_grouped_subtree_and_maintenance(view: str) -> None:
    from moar_test_support import legacy_topics_spec

    spec = legacy_topics_spec() if view == "topics" else am.ZepMemory.spec()
    root = (
        spec.private_relations["_deduplicated_facts"]
        if view == "facts"
        else spec.views[view].query
    )
    aggregate = _grouped_subtree(root)
    grouping = aggregate.inputs[0]
    cols = output_columns(grouping.inputs[0])
    log = am.Log({name: name for name in cols})
    q = replace(aggregate, inputs=(replace(grouping, inputs=(log.expr,)),))
    plan = PolicyDifferentiator().differentiate(
        MemorySpec(log, {view: MemoryView(view, q)}, {})
    )
    assert any(
        n.maintenance_query is not None and n.query.op == aggregate.op
        for n in plan.nodes.values()
    )

    def data(*markers: str) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    c: (
                        "endpoint"
                        if c in grouping.params.get("partition_by", ())
                        else i
                        if c in {"add_seq", "fact_ordinal", "entity_ordinal"}
                        else marker
                    )
                    for c in cols
                }
                for i, marker in enumerate(markers)
            ]
        )

    markers = ("OLD_TARGET", "UNTOUCHED", "NEW_ONE", "NEW_TWO")

    def prompt(raw: str) -> str:
        return json.loads(raw)["messages"][-1]["content"]

    def answer(raw: str) -> str:
        body = prompt(raw)
        return " ".join(m for m in markers if m in body)

    answers: dict[str, Callable[[str], object]] = {
        name: answer
        for name in [
            "name",
            "summary",
            "type",
            "description",
            "body",
            "relation_type",
            "fact",
        ]
    }
    answers["is_match"] = lambda raw: (
        "OLD_TARGET" in prompt(raw) and "UNTOUCHED" not in prompt(raw)
    )
    with canned_model(map_answers=answers) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        first = data(*markers[:2])
        initial = adapter.execute(q, {"log": first})
        executor = PolicyExecutor(plan, adapter=adapter)
        executor.apply_delta(first)
        pd.testing.assert_frame_equal(
            executor.read_view(view).reset_index(drop=True),
            initial.reset_index(drop=True),
            check_dtype=False,
        )
        checkpoint = executor.snapshot_state()
        executor = PolicyExecutor(plan, adapter=adapter)
        executor.restore_state(checkpoint)
        endpoint.refuse()
        with pytest.raises(Exception):
            executor.apply_delta(data(*markers[2:]))
        pd.testing.assert_frame_equal(
            executor.read_view(view).reset_index(drop=True),
            initial.reset_index(drop=True),
            check_dtype=False,
        )
        endpoint.refuse(False)
        executor.apply_delta(data(*markers[2:]))
        result = executor.read_view(view)
        field = "fact" if view == "facts" else "name"
        assert sorted(result[field]) == ["OLD_TARGET NEW_ONE NEW_TWO", "UNTOUCHED"]
        if view != "topics":
            column = "mentions" if view == "entities" else "provenance"
            for row in result.to_dict("records"):
                records = json.loads(row[column])
                assert sorted(r["episode_id"] for r in records) == sorted(
                    row[field].split()
                )


@pytest.mark.parametrize(
    "order", [[1, 0], [0], [0, 0], [2, 0], [0, None], [1, "missing"]]
)
def test_reduce_group_identity(order: list, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_memory.adapters.docetl.context import DocetlExecutionContext

    context = build_docetl_adapter("http://127.0.0.1:9/v1")._context

    def respond(self: Any, op: str, spec: dict, records: list) -> list[dict]:
        key = spec["reduce_key"]
        return [
            ({key: 0} if i == "missing" else {key: i, "summary": str(i)}) for i in order
        ]

    monkeypatch.setattr(DocetlExecutionContext, "run_operation", respond)
    groups = [({}, pd.DataFrame({"text": [i]})) for i in range(2)]
    args = ("summarize {text}", ["text"], [ColumnSpec("summary")], groups, context)
    if order == [1, 0]:
        assert reduce_groups(*args) == {0: {"summary": "0"}, 1: {"summary": "1"}}
    elif "missing" in order:
        with pytest.raises(KeyError, match="summary"):
            reduce_groups(*args)
    else:
        with pytest.raises(ValueError):
            reduce_groups(*args)


@pytest.mark.parametrize("grouped", [False, True])
def test_native_reduce_projects_inputs_and_preserves_group_keys(grouped: bool) -> None:
    key = "__am_reduce_group"
    log = am.Log({key: "key", "note": "text", "private": "hidden"})
    q = (
        (log.group_by(key) if grouped else log)
        .sem_agg(
            input_cols=["note"],
            output_cols={"summary": "combined notes"},
            instruction="Combine {note} in given order.",
        )
        .expr
    )
    frame = pd.DataFrame(
        {
            key: pd.array([2**53 + 1, 2**53 + 1, None], dtype="Int64"),
            "note": ["FIRST_NOTE", "FIRST_NOTE", "OTHER_NOTE"],
            "private": ["MUST_NOT_APPEAR"] * 3,
        }
    )
    with canned_model(map_answers={"summary": "combined"}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        assert adapter.execute(q, {"log": frame.iloc[:0]}).empty
        assert not endpoint.requests
        result = adapter.execute(q, {"log": frame})
        prompts = [req["messages"][-1]["content"] for req in endpoint.requests]
        assert len(prompts) == (2 if grouped else 1)
        assert sum(p.count("FIRST_NOTE") for p in prompts) == 2
        assert all(key not in p and "MUST_NOT_APPEAR" not in p for p in prompts)
        if grouped:
            assert result[key].iat[0] == 2**53 + 1
            assert pd.isna(result[key].iat[1])
