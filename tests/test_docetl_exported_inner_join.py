"""Exercise full compiled append-join expressions without a model provider."""

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import yaml

from agent_memory import Mem0Memory, ZepMemory
from agent_memory.adapters.docetl.adapter import DocetlAdapter
from agent_memory.policy.schema import output_columns


@pytest.mark.parametrize("policy,expected_nodes", [(Mem0Memory, 1), (ZepMemory, 4)])
def test_exported_inner_updates(policy, expected_nodes: int, tmp_path: Path) -> None:
    from docetl.operations.utils.api import APIWrapper

    AdaptedDSLRunner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner
    plan = policy.differentiate_policy()
    joins = [
        n
        for n in plan.nodes.values()
        if n.execution_kind == "relational_state" and n.query.op == "join"
    ]
    assert len(joins) == expected_nodes
    adapter = DocetlAdapter(model="openai/canned-model")
    big = 2**53
    for n in joins:
        q = n.maintenance_query
        assert q is not None
        cfg = adapter.export_pipeline(q)
        assert {op["type"] for op in cfg["operations"]} == {"am_rows"}
        on = n.query.params["on"]
        predicate = not isinstance(on[0], str)
        keys = [on[0]["left"]["name"]] if predicate else list(on)
        for empty in (True, False):
            inputs, old = {}, {}
            for pid in dict.fromkeys(n.input_node_ids):
                cols = plan.nodes[pid].output_columns

                def frame(values: list[int]) -> pd.DataFrame:
                    rows = []
                    for value in values:
                        row = {col: f"{pid}:{col}" for col in cols}
                        # Equal first components are not enough for a composite key.
                        row.update(dict.fromkeys(keys, big))
                        row[keys[-1]] = value
                        rows.append(row)
                    return pd.DataFrame(rows, columns=cols)

                inputs[pid] = old[pid] = frame([] if empty else [big])
                inputs[pid + "__inserted"] = frame([] if empty else [big + 1, big + 1])
            inputs[n.node_id] = adapter.execute(n.query, old)
            expected = adapter.execute(q, inputs)
            assert list(expected.columns) == list(output_columns(n.query))
            assert len(expected) == (0 if empty else (2 if predicate else 5))
            for name in cfg["datasets"]:
                cfg["datasets"][name]["path"] = inputs[name].to_dict("records")
            path = tmp_path / f"{n.node_id}-{empty}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            with patch.object(
                APIWrapper, "call_llm", side_effect=AssertionError
            ) as llm:
                records, _ = AdaptedDSLRunner.from_yaml(path).run()
                llm.assert_not_called()
            # JSON comparison distinguishes an exact integer from a coerced float
            # and checks key order, repeated rows and output order.
            assert json.dumps(records) == json.dumps(expected.to_dict("records"))
