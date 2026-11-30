"""Compare direct and installed-graph semantic joins, including their actual requests."""

from collections import Counter
from contextlib import nullcontext
import json
import re
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import yaml

from adapter_support import build_docetl_adapter, canned_model
from agent_memory.policy.logical import QueryExpr
from agent_memory.policy.relation import Relation

AdaptedDSLRunner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner


@pytest.mark.parametrize(
    "how,k,on",
    [
        ("inner", 2, "predicate"),
        ("left", 2, "predicate"),
        ("right", 2, "predicate"),
        ("outer", 2, "predicate"),
        ("outer", None, "predicate"),
        ("inner", 1, "key"),
        ("left", 4, "all"),
    ],
)
@pytest.mark.parametrize("structured", [False, True])
def test_sem_join_limits(how: str, k: int | None, on: str, structured: bool) -> None:
    from am_docetl_runner.outputs import with_output_mode
    cols = ("label", "g", "v")
    a, b = (
        Relation(
            QueryExpr("materialized_view", params={"name": s, "columns": cols})
        ).alias(s)
        for s in ("a", "b")
    )
    restriction = {
        "predicate": [a.col("g") == b.col("g"), a.col("v") < b.col("v")],
        "key": "g",
        "all": None,
    }[on]
    query = a.sem_join(
        b, instruction="Match {label:a} with {label:b}.", on=restriction, how=how, k=k
    ).expr
    left = pd.DataFrame([("L0", "x", 0), ("L1", "x", 2), ("L2", "y", 9)], columns=cols)
    right = pd.DataFrame(
        [
            (f"R{i}", g, v)
            for i, (g, v) in enumerate(
                [("x", 3), ("x", 4), ("x", 5), ("x", 1), ("z", 10)]
            )
        ],
        columns=cols,
    )
    inputs = {"a": left, "b": right}
    eligible = (
        [(i, j) for i in range(3) for j in range(5)]
        if on == "all"
        else [
            (i, j)
            for i in range(2)
            for j in range(4)
            if on != "predicate" or (i, j) != (1, 3)
        ]
    )
    ranked = [[2, 0], [1, 2]]
    overflow = k is not None and k < 3
    hits = [(i, j) for i in range(2) for j in (ranked[i][:k] if overflow else range(3))]
    pairs = [(f"L{i}", f"R{j}") for i, j in hits]
    if how in {"left", "outer"}:
        pairs.append(("L2", None))
    if how in {"right", "outer"}:
        pairs.extend((None, f"R{j}") for j in range(5) if all(r != j for _, r in hits))

    answers = {
        "is_match": lambda raw: not any(s in raw for s in ("L2", "R3", "R4")),
        "selected_right_ids": lambda raw: list(map(str, ranked[int("L1" in raw)][:k])),
    }
    with (
        canned_model(map_answers=answers) as server,
        patch(
            "docetl.operations.utils.api.cache",
            nullcontext(Mock(get=lambda _: None)),
        ),
    ):
        adapter = build_docetl_adapter(server.base_url, model="openai/gpt-4o-mini")
        cfg = yaml.safe_load(yaml.safe_dump(adapter.export_pipeline(query)))
        from agent_memory.adapters.docetl.moar_graph import CandidateGraph

        visible = CandidateGraph(cfg).optimizer_config["operations"]
        rankings = [op for op in visible if op.get("output", {}).get("schema", {}).get("selected_right_ids")]
        assert len(rankings) == (k is not None)
        assert all(op["type"] == "map" for op in rankings)
        assert not any(op.get("action") == "cap_matches" for op in visible)
        if structured:
            cfg = with_output_mode(cfg, "structured_output")
        cfg["bypass_cache"] = True
        for name, frame in inputs.items():
            cfg["datasets"][name]["path"] = frame.to_dict("records")
        direct = adapter.execute(query, inputs).astype(object)
        split = len(server.requests)
        rows, _ = AdaptedDSLRunner(cfg).run()
        assert rows == direct.where(direct.notna(), None).to_dict("records")
        assert [(r["label:left"], r["label:right"]) for r in rows] == pairs
        for requests in (server.requests[:split], server.requests[split:]):
            verdicts, rankings = [], []
            for request in requests:
                prompt = request["messages"][-1]["content"]
                if "selected_right_ids" in json.dumps(request.get("tools", request.get("response_format"))):
                    rankings.append(re.findall(r"[LR]\d+", prompt))
                else:
                    verdicts.append(tuple(re.findall(r"[LR]\d+", prompt)))
            assert Counter(verdicts) == Counter((f"L{i}", f"R{j}") for i, j in eligible)
            assert sorted(rankings) == (
                [[f"L{i}", "R0", "R1", "R2"] for i in range(2)] if overflow else []
            )


@pytest.mark.parametrize("answer", [[], ["1"], ["outside"]])
def test_explicit_ranking_retries_only_unanswered_anchors(answer: list[str], monkeypatch) -> None:
    from agent_memory.adapters.docetl.sem_join import SELECTED_COLUMN

    a, b = [Relation(QueryExpr("materialized_view", params={"name": n, "columns": ("text",)}))
            for n in ("left", "right")]
    q = a.sem_join(b, instruction="Match {text:left} and {text:right}", k=1, how="outer").expr
    tables = {"left": pd.DataFrame({"text": ["L0", "L1", "L2"]}, index=[7, 7, 7]),
              "right": pd.DataFrame({"text": ["R0", "R1"]})}
    attempts: Counter[str] = Counter()

    def choose(raw: str) -> list[str]:
        anchor = "L1" if "L1" in raw else "L0"
        attempts[anchor] += 1
        return ["outside"] if anchor == "L1" and attempts[anchor] == 1 else answer

    monkeypatch.setattr("docetl.operations.utils.api.completion_cost", lambda response: 0.125)
    with (canned_model(map_answers={"is_match": lambda raw: "L2" not in raw, SELECTED_COLUMN: choose}) as server,
          patch("docetl.operations.utils.api.cache", nullcontext(Mock(get=lambda _: None)))):
        adapter = build_docetl_adapter(server.base_url)
        cfg = adapter.export_pipeline(q)
        for name, table in tables.items():
            cfg["datasets"][name]["path"] = table.to_dict("records")
        runner = AdaptedDSLRunner(cfg)
        results = []
        for execute in (lambda: adapter.execute(q, tables), lambda: runner.run()[0]):
            attempts.clear()
            if answer == ["outside"]:
                with pytest.raises(ValueError, match="not a candidate"):
                    execute()
                assert attempts == {"L0": 4, "L1": 4}
            else:
                results.append(execute())
                assert attempts == {"L0": 1, "L1": 2}
        if results:
            direct = results[0].astype(object)
            assert results[1] == direct.where(direct.notna(), None).to_dict("records")
            assert runner.total_cost == adapter._context.handle.total_cost == 9 * 0.125


@pytest.mark.parametrize("left,right", [([], []), ([], ["R0"]), (["L0"], []), (["L0"], ["R0"])])
def test_explicit_ranking_empty_or_within_cap(left: list[str], right: list[str]) -> None:
    a, b = [Relation(QueryExpr("materialized_view", params={"name": n, "columns": ("text",)}))
            for n in ("left", "right")]
    q = a.sem_join(b, instruction="Match {text:left} and {text:right}", k=1, how="outer").expr
    inputs = {"left": pd.DataFrame({"text": left}), "right": pd.DataFrame({"text": right})}
    with canned_model(map_answers={"is_match": True}) as server:
        adapter = build_docetl_adapter(server.base_url)
        cfg = adapter.export_pipeline(q)
        for name, table in inputs.items():
            cfg["datasets"][name]["path"] = table.to_dict("records")
        rows, _ = AdaptedDSLRunner(cfg).run()
        direct = adapter.execute(q, inputs).astype(object)
        assert rows == direct.where(direct.notna(), None).to_dict("records")
        assert not any("selected_right_ids" in json.dumps(r) for r in server.requests)
