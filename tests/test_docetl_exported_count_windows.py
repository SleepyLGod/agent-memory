"""Full and cursor-driven count windows use the same exported callback."""

import json
import re
from unittest.mock import patch

import pandas as pd
import pytest

import agent_memory as am
from adapter_support import build_docetl_adapter, canned_model
from agent_memory.runtime.executor import PolicyExecutor
from agent_memory.runtime.window import WINDOW_SOURCE_INPUT

AdaptedDSLRunner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner


class Blocks(am.Memory):
    log = am.Log({"note": "message"})
    blocks = log.count_window(size=3, slide=2).process_window(
        lambda window: window.select(["note"]).sem_agg(
            input_cols=["note"],
            output_cols=["seen"],
            instruction="Read the notes in order.",
        )
    )


def run(template: dict, inputs: dict) -> list[dict]:
    cfg = json.loads(json.dumps(template))
    for name, dataset in cfg["datasets"].items():
        dataset["path"] = inputs[name].to_dict("records")
    return AdaptedDSLRunner(cfg).run()[0]


@pytest.mark.parametrize("structured", [False, True])
def test_count_window_full_and_resumed_update(structured: bool) -> None:
    from am_docetl_runner.outputs import with_output_mode
    def members(request: dict) -> str:
        return "".join(
            re.findall(r"^note: ([ABCDEF])$", request["messages"][-1]["content"], re.M)
        )

    source = pd.DataFrame({"note": list("ABCCDEF")}, index=[7] * 7)
    full = Blocks.spec().views["blocks"].query
    plan = Blocks.differentiate_policy()
    with canned_model(
        map_answers={"seen": lambda raw: members(json.loads(raw))}
    ) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url, model="openai/gpt-4o-mini")
        template = adapter.export_pipeline(full)
        if structured:
            template = with_output_mode(template, "structured_output")
        for size, expected in [(0, []), (2, []), (7, ["ABC", "CCD", "DEF"])]:
            bindings = {"log": source.iloc[:size]}
            direct = adapter.execute(full, bindings).to_dict("records")
            before = len(endpoint.requests)
            assert run(template, bindings) == direct == [{"seen": v} for v in expected]
            assert [members(r) for r in endpoint.requests[before:]] == expected

        engine = PolicyExecutor(plan, adapter=adapter)
        published = []
        callback = None
        for start, stop, expected in [
            (0, 2, []),
            (2, 4, ["ABC"]),
            (4, 7, ["CCD", "DEF"]),
        ]:
            if (
                start == 4
            ):  # One finished window and a partial next window at checkpoint.
                snapshot = engine.snapshot_state()
                engine = PolicyExecutor(plan, adapter=adapter)
                engine.restore_state(snapshot)
            before = len(endpoint.requests)
            with patch.object(adapter, "execute", wraps=adapter.execute) as calls:
                engine.apply_delta(source.iloc[start:stop])
            assert [members(r) for r in endpoint.requests[before:]] == expected
            actual = [
                call.args
                for call in calls.call_args_list
                if call.args[0].op == "sem_agg" and WINDOW_SOURCE_INPUT in call.args[1]
            ]
            assert len(actual) == len(expected)
            before = len(endpoint.requests)
            for (q, bindings), notes in zip(actual, expected, strict=True):
                if callback is None:
                    callback = adapter.export_pipeline(q)
                    if structured:
                        callback = with_output_mode(callback, "structured_output")
                    assert list(callback["datasets"]) == [WINDOW_SOURCE_INPUT]
                rows = run(callback, bindings)
                assert rows == [{"seen": notes}]
                published.extend(rows)
            assert [members(r) for r in endpoint.requests[before:]] == expected
            assert published == engine.read_view("blocks").to_dict("records")


def test_count_window_preserves_overlapping_callback_rows() -> None:
    q = (
        am.Log({"n": "number"})
        .count_window(size=2, slide=1)
        .process_window(lambda window: window.select(["n"]))
        .expr
    )
    adapter = build_docetl_adapter("http://127.0.0.1:9/v1")
    inputs = {"log": pd.DataFrame({"n": [1, 2, 2]})}
    assert (
        run(adapter.export_pipeline(q), inputs)
        == adapter.execute(q, inputs).to_dict("records")
        == [{"n": n} for n in [1, 2, 2, 2]]
    )
