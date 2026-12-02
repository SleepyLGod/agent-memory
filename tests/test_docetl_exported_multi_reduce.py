"""Multiple semantic descriptors consume one set of group members in Q and Q'."""

import json

import pandas as pd
import pytest
import yaml

import agent_memory as am
from adapter_support import build_docetl_adapter, canned_model
from agent_memory.policy.logical import QueryExpr

AdaptedDSLRunner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner


class Notes(am.Memory):
    log = am.Log({"p": "partition", "notes": "note", "tags": "tag"})
    groups = log.sem_groupby(
        input_cols=["notes"], partition_by=["p"], instruction="Group related notes.", membership=None,
    ).agg(
        am.sem_agg(
            input_cols=["notes"], output_cols=["notes"], instruction="Collect notes."
        ),
        am.array_agg(columns=["tags"], output_col="members"),
        am.sem_agg(
            input_cols=["tags"], output_cols=["tags"], instruction="Collect tags."
        ),
    )


def test_multi_reduce_full_and_update() -> None:
    full = Notes.spec().views["groups"].query
    plan = Notes.differentiate_policy()
    node = plan.nodes[plan.view_outputs["groups"]]
    update = node.maintenance_query
    assert update is not None
    delta = node.input_node_ids[0] + "__inserted"
    first = pd.DataFrame(
        [("b", "B1", "blue"), ("a", "A1", "red"), ("a", "A1", "red")],
        columns=["p", "notes", "tags"],
        index=[7, 7, 7],
    )
    fresh = pd.DataFrame(
        [("a", "A2", "green"), ("c", "C1", "pink")], columns=first.columns
    )

    def collect(raw: str, field: str) -> str:
        prompt = json.loads(raw)["messages"][-1]["content"]
        values = [
            v
            for line in prompt.splitlines()
            if line.startswith(field + ": ")
            for v in line.split(": ", 1)[1].split("|")
        ]
        return "|".join(sorted(values))

    answers = {
        "notes": lambda raw: collect(raw, "notes"),
        "tags": lambda raw: collect(raw, "tags"),
        "keep_row": True,
        "is_match": True,
    }
    with canned_model(map_answers=answers) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)

        def compare(q: QueryExpr, inputs: dict[str, pd.DataFrame]) -> list[dict]:
            config = yaml.safe_load(yaml.safe_dump(adapter.export_pipeline(q)))
            ops = config["operations"]
            packed = {op["name"] for op in ops if op.get("action") == "reduce_groups"}
            assert packed
            payloads = {op["name"] for op in ops if op.get("action") == "reduce_inputs"}
            steps = config["pipeline"]["steps"]
            for name in packed:
                assert (
                    sum(
                        s.get("inputs", {}).get("groups") == name
                        and s["name"] in payloads
                        for s in steps
                    )
                    == 2
                )
            for key, frame in inputs.items():
                config["datasets"][key]["path"] = frame.to_dict("records")
            rows, _ = AdaptedDSLRunner(config).run()
            assert rows == adapter.execute(q, inputs).to_dict("records")
            return rows

        def fields(rows: list[dict]) -> list[tuple]:
            return sorted(
                (
                    r["p"],
                    r["notes"],
                    r["tags"],
                    sorted(m["tags"] for m in json.loads(r["members"])),
                )
                for r in rows
            )

        initial = compare(full, {"log": first})
        assert fields(initial) == [
            ("a", "A1|A1", "red|red", ["red", "red"]),
            ("b", "B1", "blue", ["blue"]),
        ]
        result = compare(update, {node.node_id: pd.DataFrame(initial), delta: fresh})
        expected = [
            ("a", "A1|A1|A2", "green|red|red", ["green", "red", "red"]),
            ("b", "B1", "blue", ["blue"]),
            ("c", "C1", "pink", ["pink"]),
        ]
        assert (
            fields(result)
            == fields(compare(full, {"log": pd.concat([first, fresh])}))
            == expected
        )
        assert compare(full, {"log": first.iloc[:0]}) == []
