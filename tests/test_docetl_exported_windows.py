"""Run policy window updates through the same serialized graph as the full query."""

import json
from pathlib import Path
import re
from unittest.mock import Mock, patch

from docetl.operations.utils.api import APIWrapper
import pandas as pd
import pytest

from adapter_support import build_docetl_adapter, canned_model
from agent_memory import Log, Mem0Memory, Memory, ZepMemory
from agent_memory.adapters.docetl.adapter import DocetlAdapter
from agent_memory.runtime.executor import NodeOutputUpdate, PolicyExecutor


AdaptedDSLRunner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner


def _run(template: dict, bindings: dict) -> list[dict]:
    cfg = json.loads(json.dumps(template))
    assert set(cfg["datasets"]) == set(bindings)
    for name, frame in bindings.items():
        cfg["datasets"][name]["path"] = frame.to_dict("records")
    with patch.object(APIWrapper, "call_llm", side_effect=AssertionError) as llm:
        runner = AdaptedDSLRunner(cfg)
        records, _ = runner.run()
        llm.assert_not_called()
    assert runner.total_cost == 0
    return records


@pytest.mark.parametrize("policy", [Mem0Memory, ZepMemory])
def test_runtime_window_export(policy: type) -> None:
    adapter = DocetlAdapter(model="openai/canned-model")
    plan = policy.differentiate_policy()
    (node,) = (
        n
        for n in plan.nodes.values()
        if n.query.op == "array_agg" and n.query.inputs[0].op == "over"
    )
    (parent,) = node.input_node_ids
    schema = plan.nodes[parent].output_columns
    capture = Mock(wraps=adapter)
    engine = PolicyExecutor(plan, adapter=capture)
    selected = node.query.params["columns"]
    out = node.query.params["output_col"]
    template = None
    for labels, count in [
        (["A"], 1),
        (list("ABC"), 1),
        (list("ABCD"), 2),
        (list("ABBC"), 2),
        (list("ABCDEFGHIJKLM"), 1),
    ]:
        history = pd.DataFrame(
            [
                {c: (ord(s) if c == "add_seq" else f"{c}:{s}") for c in schema}
                for s in labels
            ]
        )
        emit = history.tail(count).reset_index(drop=True)
        # Exercise the real executor branch, stopping at this node rather than running
        # an unrelated extractor, storage backend or model.
        engine._execute_over_window(
            node.node_id,
            old_state=pd.DataFrame(columns=node.output_columns),
            parent_update=NodeOutputUpdate(history, emit, history.iloc[:0]),
            parent_state=history,
        )
        q, bindings = capture.execute.call_args.args
        if template is None:
            template = adapter.export_pipeline(q)
        expected = adapter.execute(q, bindings).to_dict("records")
        got = _run(template, bindings)
        assert got == expected
        assert all(list(row) == list(node.output_columns) for row in got)
        assert [{c: row[c] for c in schema} for row in got] == emit.to_dict("records")
        for row, i in zip(got, range(len(history) - count, len(history)), strict=True):
            assert json.loads(row[out]) == history.iloc[max(0, i - 10) : i][
                list(selected)
            ].to_dict("records")

    emit_name = q.inputs[0].inputs[0].params["name"]
    empty = {**bindings, emit_name: history.iloc[:0]}
    assert _run(template, empty) == adapter.execute(q, empty).to_dict("records") == []
    bad = {**bindings, emit_name: history.head(1)}
    for run in (lambda: adapter.execute(q, bad), lambda: _run(template, bad)):
        with pytest.raises(NotImplementedError, match="append suffix"):
            run()


def test_full_window_reuses_upstream() -> None:
    q = (
        Log({"text": "string"})
        .select(["text"])
        .over(rows=(-1, -1))
        .array_agg(columns=["text"], output_col="previous")
        .expr
    )
    adapter = DocetlAdapter(model="openai/canned-model")
    cfg = adapter.export_pipeline(q)
    assert len(cfg["pipeline"]["steps"][-1]["inputs"]) == 1
    assert [op.get("action") for op in cfg["operations"]].count("select") == 1
    inputs = {"log": pd.DataFrame({"text": list("ABC")})}
    got = _run(cfg, inputs)
    assert got == adapter.execute(q, inputs).to_dict("records")
    assert [json.loads(row["previous"]) for row in got] == [
        [],
        [{"text": "A"}],
        [{"text": "B"}],
    ]


@pytest.mark.parametrize("end", [0, -1])
@pytest.mark.parametrize("structured", [False, True])
def test_exported_semantic_window(end: int, structured: bool) -> None:
    from am_docetl_runner.outputs import with_output_mode
    class Recent(Memory):
        log = Log({"note": "message", "tag": "metadata"})
        recent = log.over(rows=(-1, end)).sem_agg(
            input_cols=["note"], output_cols=["seen"], instruction="List the members in order."
        )

    full = Recent.spec().views["recent"].query
    plan = Recent.differentiate_policy()
    node = plan.nodes[plan.view_outputs["recent"]]
    history = pd.DataFrame({"note": list("ABCCC"), "tag": ["PRIVATE"] * 5}, index=[7] * 5)
    expected = ["A", "AB", "BC", "CC", "CC"] if end == 0 else [None, "A", "B", "C", "C"]

    def members(request: dict) -> str:
        prompt = request["messages"][-1]["content"]
        assert "PRIVATE" not in prompt
        return "".join(re.findall(r"^note: ([ABC])$", prompt, re.MULTILINE))

    with canned_model(map_answers={"seen": lambda raw: members(json.loads(raw))}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url, model="openai/gpt-4o-mini")
        capture = Mock(wraps=adapter)
        engine = PolicyExecutor(plan, adapter=capture)

        def check(template: dict, bindings: dict, result: list[dict]) -> None:
            cfg = json.loads(json.dumps(template))
            if structured:
                cfg = with_output_mode(cfg, "structured_output")
            assert set(bindings) == set(cfg["datasets"])
            for name, frame in bindings.items():
                cfg["datasets"][name]["path"] = frame.to_dict("records")
            before = len(endpoint.requests)
            rows, _ = AdaptedDSLRunner(cfg).run()
            assert rows == result
            assert sorted(members(r) for r in endpoint.requests[before:]) == sorted(
                r["seen"] for r in result if r["seen"] is not None
            )

        template = adapter.export_pipeline(full)
        direct = adapter.execute(full, {"log": history})
        assert direct.to_dict("records") == history.assign(seen=expected).to_dict("records")
        check(template, {"log": history}, direct.to_dict("records"))
        check(template, {"log": history.iloc[:0]}, [])
        update_template = None
        for start, stop in [(0, 1), (2, 3), (3, 5)]:
            state, emit = history.iloc[:stop], history.iloc[start:stop]
            old = direct.iloc[:start]
            updated = engine._execute_over_window(
                node.node_id, old_state=old, parent_state=state,
                parent_update=NodeOutputUpdate(state, emit, state.iloc[:0]),
            )
            assert updated.to_dict("records") == direct.iloc[:stop].to_dict("records")
            query, bindings = capture.execute.call_args.args
            if update_template is None:
                update_template = adapter.export_pipeline(query)
            check(update_template, bindings, direct.iloc[start:stop].to_dict("records"))


def test_shared_results_do_not_survive_another_run(tmp_path: Path) -> None:
    q = Log({"text": "string"}).over(rows=(-1, -1)).array_agg(
        columns=["text"], output_col="previous"
    ).expr
    cfg = DocetlAdapter(model="openai/canned-model").export_pipeline(q)
    source = tmp_path / "log.json"
    cfg["datasets"]["log"] = {"type": "file", "path": str(source)}
    source.write_text(json.dumps([{"text": "A"}]))
    runner = AdaptedDSLRunner(cfg)
    assert runner.run()[0] == [{"text": "A", "previous": "[]"}]
    source.write_text(json.dumps([{"text": "B"}]))
    assert runner.run()[0] == [{"text": "B", "previous": "[]"}]
