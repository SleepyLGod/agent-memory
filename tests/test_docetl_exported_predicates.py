"""Check that exported predicates distinguish rejection from an invalid verdict."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from docetl.operations.utils.api import APIWrapper

from adapter_support import build_docetl_adapter, canned_model
from agent_memory import Log
from agent_memory.adapters.docetl.grouping import GROUP_ID_COLUMN
from agent_memory.policy.logical import QueryExpr


AdaptedDSLRunner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner


@pytest.mark.parametrize("op", ["group", "join"])
@pytest.mark.parametrize(
    "verdict", [False, "false", None], ids=["reject", "wrong-type", "missing"]
)
def test_exported_predicate_contract(op: str, verdict: bool | str | None) -> None:
    if op == "group":
        q = (
            Log({"text": "string"})
            .sem_groupby(input_cols=["text"], instruction="Group matching {text}", membership=None)
            .expr
        )
        inputs = {"log": pd.DataFrame({"text": ["A", "B"]})}
    else:
        sources = tuple(
            QueryExpr("materialized_view", params={"name": s, "columns": ("text",)})
            for s in ("left", "right")
        )
        q = QueryExpr(
            "sem_join",
            sources,
            {
                "how": "outer",
                "k": 1,
                "instruction": "Compare {text:left} to {text:right}",
            },
        )
        inputs = {s: pd.DataFrame({"text": [s]}) for s in ("left", "right")}
    with canned_model(map_answers={"keep_row": verdict, "is_match": verdict}) as server:
        adapter = build_docetl_adapter(server.base_url)
        cfg = adapter.export_pipeline(q)
        for name, frame in inputs.items():
            cfg["datasets"][name]["path"] = frame.to_dict("records")
        cfg["bypass_cache"] = True
        runner = AdaptedDSLRunner(cfg)
        missing = (
            patch.object(
                APIWrapper,
                "call_llm",
                return_value=SimpleNamespace(
                    validated=False, response=None, total_cost=0.0
                ),
            )
            if verdict is None
            else nullcontext()
        )
        with (
            missing,
            patch(
                "docetl.operations.utils.api.cache",
                nullcontext(Mock(get=lambda _: None)),
            ),
        ):
            for execute in (
                lambda: adapter.execute(q, inputs),
                lambda: pd.DataFrame(runner.run()[0]),
            ):
                if verdict is not False:
                    reason = (
                        "needs exactly one boolean answer"
                        if op == "group"
                        else "got no answer"
                        if verdict is None
                        else "not a boolean"
                    )
                    with pytest.raises(RuntimeError, match=reason):
                        execute()
                elif op == "group":
                    assert execute()[GROUP_ID_COLUMN].tolist() == [0, 1]
                else:
                    frame = execute().astype(object)
                    assert frame.where(frame.notna(), None).to_dict("records") == [
                        {"text:left": "left", "text:right": None},
                        {"text:left": None, "text:right": "right"},
                    ]
