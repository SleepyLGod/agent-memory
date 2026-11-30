"""Replay the compiled fact update with identical text on distinct directed edges."""

from collections import Counter
from contextlib import nullcontext
import json
import re
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import yaml

from adapter_support import build_docetl_adapter, canned_model
from agent_memory import ZepMemory


def test_exported_fact_merge() -> None:
    AdaptedDSLRunner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner
    (q,) = [
        n.maintenance_query
        for n in ZepMemory.differentiate_policy().nodes.values()
        if n.query.op == "agg"
        and any(
            getattr(a, "output_col", None) == "provenance"
            for a in n.query.params["aggregates"]
        )
    ]
    initial, prior = q.inputs[0].inputs
    delta = initial.inputs[0].inputs[0]
    a, b, c, d = (0, 0), (0, 1), (1, 0), (1, 1)

    def fresh(i: int, src: tuple, dst: tuple, fact: str) -> dict:
        return dict(
            episode_id=f"ep-{i}",
            content=f"source {i}",
            fact_ordinal=0,
            source_entity_ordinal=0,
            target_entity_ordinal=1,
            source_entity_id=src,
            target_entity_id=dst,
            relation_type="LINK",
            fact=fact,
            add_seq=i,
            created_at=f"2025-01-{i + 1:02}",
            valid_at=None,
            invalid_at=None,
            expired_at=None,
        )

    def old(i: int, src: tuple, dst: tuple, fact: str) -> dict:
        r = fresh(i, src, dst, fact)
        evidence = {
            k: r[k] for k in ("episode_id", "fact_ordinal", "created_at", "content")
        }
        return {
            **{k: r[k] for k in prior.params["columns"] if k in r},
            "provenance": json.dumps([evidence]),
            "fact_id": (i, 0),
            "valid_at": r["created_at"],
        }

    before = [
        old(0, a, b, "Other."),
        old(1, a, b, "Chosen."),
        old(2, a, c, "Same."),
        old(3, c, b, "Same."),
    ]
    # Interleave partitions; keep two separate occurrences of the exact same evidence text.
    added = [
        fresh(4, a, b, "Same."),
        fresh(5, b, a, "Same."),
        fresh(6, a, b, "Repeat."),
        fresh(7, a, b, "Separate."),
        fresh(9, a, d, "Same."),
        fresh(10, d, b, "Same."),
        fresh(8, a, b, "Same."),
    ]
    before[1].update(invalid_at="2025-02-01", expired_at="2025-03-01")

    def prompt(raw: str) -> str:
        return json.loads(raw)["messages"][-1]["content"]

    answers = {
        "keep_row": lambda raw: "Same." in prompt(raw) and "Repeat." in prompt(raw),
        # An over-permissive judge makes any missing endpoint restriction observable.
        "is_match": True,
        "selected_right_ids": ["1"],
        "relation_type": "LINK",
        "fact": lambda raw: next(
            f
            for f in ("Chosen.", "Same.", "Separate.", "Repeat.")
            if f in re.findall(r"^fact: (.+)$", prompt(raw), re.M)
        ),
    }
    with canned_model(map_answers=answers) as server:
        adapter = build_docetl_adapter(server.base_url)
        template = yaml.safe_dump(adapter.export_pipeline(q))
        for old_rows, new_rows in [
            (before, added),
            (before, [added[1]]),
            ([], added),
            (before, []),
            ([], []),
        ]:
            cfg = yaml.safe_load(template)
            bindings = {}
            for ref, rows in ((prior, old_rows), (delta, new_rows)):
                key = ref.params["name"]
                cfg["datasets"][key]["path"] = rows
                bindings[key] = pd.DataFrame(rows, columns=ref.params["columns"])
            cfg["bypass_cache"] = True
            start = len(server.requests)
            with patch(
                "docetl.operations.utils.api.cache",
                nullcontext(Mock(get=lambda _: None)),
            ):
                expected = adapter.execute(q, bindings)
                split = len(server.requests)
                runner = AdaptedDSLRunner(cfg)
                actual, _ = runner.run()
            assert actual == expected.astype(object).where(
                expected.notna(), None
            ).to_dict("records")
            assert all(list(row) == list(prior.params["columns"]) for row in actual)

            def prompts(requests: list) -> Counter:
                return Counter(
                    json.dumps(r["messages"], sort_keys=True) for r in requests
                )

            assert prompts(server.requests[start:split]) == prompts(
                server.requests[split:]
            )
            if old_rows and new_rows:
                counts = Counter(
                    k
                    for r in server.requests[split:]
                    for t in r.get("tools", [])
                    for k in t["function"]["parameters"]["properties"]
                )
                mixed = len(new_rows) > 1
                assert (
                    counts["keep_row"],
                    counts["is_match"],
                    counts["selected_right_ids"],
                ) == ((3, 4, 2) if mixed else (0, 0, 0))
                by_id = {row["fact_id"]: row for row in actual}
                assert len(actual) == len(by_id) == (7 if mixed else 5)
                for i in (0, 2, 3):
                    assert by_id[(i, 0)] == before[i]
                reverse = by_id[(5, 0)]
                assert (
                    reverse["source_entity_id"],
                    reverse["target_entity_id"],
                    reverse["fact"],
                ) == (b, a, "Same.")
                assert [m["episode_id"] for m in json.loads(reverse["provenance"])] == [
                    "ep-5"
                ]
                winner = by_id[(1, 0)]
                assert winner["fact"] == "Chosen."
                assert (winner["invalid_at"], winner["expired_at"]) == (
                    "2025-02-01",
                    "2025-03-01",
                )
                if mixed:
                    for i, src, dst in ((9, a, d), (10, d, b)):
                        row = by_id[(i, 0)]
                        assert (
                            row["source_entity_id"],
                            row["target_entity_id"],
                            row["fact"],
                        ) == (src, dst, "Same.")
                        assert [
                            m["episode_id"] for m in json.loads(row["provenance"])
                        ] == [f"ep-{i}"]
                assert Counter(
                    m["episode_id"] for m in json.loads(winner["provenance"])
                ) == Counter(f"ep-{i}" for i in ([1, 4, 6, 7, 8] if mixed else [1]))
