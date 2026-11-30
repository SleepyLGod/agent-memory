"""Exercise the compiled entity update with ambiguous matches and repeated mentions."""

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


def test_exported_entity_merge() -> None:
    AdaptedDSLRunner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner
    plan = ZepMemory.differentiate_policy()
    (node,) = [
        n
        for n in plan.nodes.values()
        if n.query.op == "agg"
        and any(
            getattr(a, "output_col", None) == "mentions"
            for a in n.query.params["aggregates"]
        )
    ]
    query = node.maintenance_query
    initial, old = query.inputs[0].inputs
    delta = initial.inputs[0].inputs[0]

    def mention(name: str, i: int) -> dict:
        return dict(
            episode_id=f"ep-{i}",
            add_seq=i,
            entity_ordinal=0,
            name=name,
            content=f"evidence {i}",
            created_at="2025-01-01",
            entity_type="person",
        )

    old_rows = [
        dict(
            name=name,
            summary=f"old {i}",
            mentions=json.dumps([dict(episode_id=f"ep-{i}")]),
            entity_id=(i, 0),
        )
        for i, name in enumerate(("Ada One", "Ada Two", "Quiet"))
    ]
    new_rows = [
        mention(n, i) for i, n in enumerate(("Ada A", "Ada A", "Ada B", "Solo"), 3)
    ]

    def prompt(raw: str) -> str:
        return json.loads(raw)["messages"][-1]["content"]

    answers = {
        "keep_row": False,
        "is_match": lambda raw: prompt(raw).count("Ada ") == 2,
        "selected_right_ids": ["1"],
        "name": lambda raw: next(
            n
            for n in ("Ada Two", "Ada A", "Ada B", "Solo")
            if n in re.findall(r"^name: (.+)$", prompt(raw), re.M)
        ),
        "summary": "canonical summary",
    }
    with canned_model(map_answers=answers) as server:
        adapter = build_docetl_adapter(server.base_url)
        template = yaml.safe_dump(adapter.export_pipeline(query))
        for before, added in [
            (old_rows, new_rows),
            ([], new_rows),
            (old_rows, []),
            ([], []),
        ]:
            cfg = yaml.safe_load(template)
            bindings = {}
            for ref, records in ((old, before), (delta, added)):
                key = ref.params["name"]
                cfg["datasets"][key]["path"] = records
                bindings[key] = pd.DataFrame(records, columns=ref.params["columns"])
            cfg["bypass_cache"] = True
            start = len(server.requests)
            with patch(
                "docetl.operations.utils.api.cache",
                nullcontext(Mock(get=lambda _: None)),
            ):
                expected = adapter.execute(query, bindings)
                split = len(server.requests)
                runner = AdaptedDSLRunner(cfg)
                actual, _ = runner.run()
            assert actual == expected.to_dict("records")
            assert all(list(r) == list(expected.columns) for r in actual)

            def prompts(requests: list[dict]) -> Counter:
                return Counter(
                    json.dumps(r["messages"], sort_keys=True) for r in requests
                )

            assert prompts(server.requests[start:split]) == prompts(
                server.requests[split:]
            )
            if before and added:
                rankings = [
                    r
                    for r in server.requests[split:]
                    if "selected_right_ids" in json.dumps(r.get("tools", []))
                ]
                assert len(rankings) == 2
                assert all(
                    "Ada One" in r["messages"][-1]["content"]
                    and "Ada Two" in r["messages"][-1]["content"]
                    for r in rankings
                )
                by_name = {r["name"]: r for r in actual}
                assert len(actual) == len(by_name) == 4
                assert by_name["Ada One"] == before[0] and by_name["Quiet"] == before[2]
                assert by_name["Ada Two"]["entity_id"] == (1, 0)
                for name, episodes in (("Ada Two", [3, 4, 5, 1]), ("Solo", [6])):
                    assert [
                        m["episode_id"] for m in json.loads(by_name[name]["mentions"])
                    ] == [f"ep-{i}" for i in episodes]
