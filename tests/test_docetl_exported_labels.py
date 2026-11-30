"""Execute a labeled grouping and its compiled maintenance query from installed wheels."""

from collections import Counter
import json

import pandas as pd
import pytest
import yaml

import agent_memory as am
from adapter_support import build_docetl_adapter, canned_model
from agent_memory.policy.logical import QueryExpr

AdaptedDSLRunner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner


class Classified(am.Memory):
    log = am.Log({"p": "partition", "text": "evidence", "id": "source"})
    groups = log.sem_groupby(
        input_cols=["text"],
        partition_by=["p"],
        labels={"work": "Office", "home": "Household"},
        label_col="category",
        instruction="Classify {text}.",
    ).agg(
        am.sem_agg(
            input_cols=["text"], output_cols=["text"], instruction="Keep the topic."
        ),
        am.array_agg(columns=["id", "category"], output_col="members"),
    )


def test_prepared_labels_preserve_runtime_row_identity() -> None:
    from agent_memory.adapters.docetl.compiled import CompiledDocetlAdapter, compilation_queries

    logical = Classified.differentiate_policy()
    with canned_model(map_answers={"category": "work", "text": "WORK", "is_match": True}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        prepared = CompiledDocetlAdapter(logical, adapter, {
            task.query: adapter.export_pipeline(task.query)
            for task in compilation_queries(logical)
        }, [])
        direct, compiled = Classified(adapter=adapter), Classified(adapter=prepared)
        for p, text, identity in [("a", "WORK", "x"), ("a", "WORK", "x"), ("b", "WORK", "y")]:
            row = {"p": p, "text": text, "id": identity}
            direct.add(row)
            compiled.add(row)
            for name, expected in direct._runtime._state.items():
                pd.testing.assert_frame_equal(expected, compiled._runtime._state[name])


def test_labeled_group_update() -> None:
    full = Classified.spec().views["groups"].query
    plan = Classified.differentiate_policy()
    node = plan.nodes[plan.view_outputs["groups"]]
    update = node.maintenance_query
    assert update is not None
    delta = node.input_node_ids[0] + "__inserted"
    first = pd.DataFrame(
        [
            ("a", "WORK", "x"),
            ("b", "WORK", "y"),
            ("a", "WORK", "x"),
            ("a", "HOME", "z"),
        ],
        columns=["p", "text", "id"],
        index=[7, 7, 7, 9],
    )
    fresh = pd.DataFrame(
        [("a", "WORK", "u"), ("c", "WORK", "v"), ("a", "WORK", "u")],
        columns=first.columns,
        index=[5, 5, 5],
    )

    def body(raw: str) -> str:
        return json.loads(raw)["messages"][-1]["content"]

    answers = {
        "category": lambda raw: (
            "invalid"
            if "BAD" in body(raw)
            else "work"
            if "WORK" in body(raw)
            else "home"
        ),
        "text": lambda raw: "WORK" if "WORK" in body(raw) else "HOME",
        "is_match": lambda raw: not ("WORK" in body(raw) and "HOME" in body(raw)),
    }
    with canned_model(map_answers=answers) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)

        def exported(q: QueryExpr, inputs: dict[str, pd.DataFrame]) -> list[dict]:
            cfg = yaml.safe_load(yaml.safe_dump(adapter.export_pipeline(q)))
            assert set(cfg["datasets"]) == set(inputs)
            for key, frame in inputs.items():
                cfg["datasets"][key]["path"] = frame.to_dict("records")
            rows, _ = AdaptedDSLRunner(cfg).run()
            return rows

        def check(rows: list[dict], expected: dict) -> None:
            assert len(rows) == len(expected)
            assert {
                (r["p"], r["text"]): Counter(
                    (m["id"], m["category"]) for m in json.loads(r["members"])
                )
                for r in rows
            } == expected

        initial = exported(full, {"log": first})
        assert initial == adapter.execute(full, {"log": first}).to_dict("records")
        expected = {
            ("a", "WORK"): Counter({("x", "work"): 2}),
            ("b", "WORK"): Counter({("y", "work"): 1}),
            ("a", "HOME"): Counter({("z", "home"): 1}),
        }
        check(initial, expected)
        inputs = {node.node_id: pd.DataFrame(initial), delta: fresh}
        result = exported(update, inputs)
        assert result == adapter.execute(update, inputs).to_dict("records")
        expected[("a", "WORK")][("u", "work")] = 2
        expected[("c", "WORK")] = Counter({("v", "work"): 1})
        check(result, expected)
        check(exported(full, {"log": pd.concat([first, fresh])}), expected)
        assert exported(full, {"log": first.iloc[:0]}) == []
        for q, bad in [
            (full, {"log": first.assign(text="BAD")}),
            (update, {**inputs, delta: fresh.assign(text="BAD")}),
        ]:
            for run in (adapter.execute, exported):
                with pytest.raises(ValueError, match="undeclared label: 'invalid'"):
                    run(q, bad)
