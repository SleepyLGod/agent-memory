"""Compare the exported maintenance query with AM, including observable intermediate rows."""

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import yaml

from adapter_support import build_docetl_adapter, canned_model
from moar_test_support import topics_case, topics_candidate, topics_summary
from agent_memory.adapters.docetl.grouping import GROUP_ID_COLUMN


def _run_export(path: Path, result: Path) -> None:
    from docetl.operations import get_operation
    from docetl.operations.equijoin import EquijoinOperation
    from am_docetl_runner import AdaptedDSLRunner

    runner = AdaptedDSLRunner.from_yaml(path)
    assert get_operation("equijoin") is EquijoinOperation
    assert runner.config["bypass_cache"]
    with patch(
        "docetl.operations.utils.api.cache", nullcontext(Mock(get=lambda _: None))
    ):
        rows, _ = runner.run()
    intermediate = {
        op["action"]: runner.datasets[op["name"]].load()
        for op in runner.config["operations"]
        if op.get("action") in {"membership", "assemble_join"}
    }
    result.write_text(json.dumps({"topics": rows, **intermediate}))


@pytest.mark.parametrize("structured", [False, True])
def test_compiled_topics_update(tmp_path: Path, structured: bool) -> None:
    pytest.importorskip("am_docetl_runner")
    from am_docetl_runner.outputs import with_output_mode
    q, old, fresh, answers = topics_case()
    join = q.inputs[0]
    first, prior = join.inputs
    group = first.inputs[0]
    delta = group.inputs[0]
    evidence = []
    with canned_model(map_answers=answers) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url, model="openai/gpt-4o-mini")
        exported = adapter.export_pipeline(q)
        if structured:
            exported = with_output_mode(exported, "structured_output")
        exported["bypass_cache"] = True
        assert set(exported["datasets"]) == {prior.params["name"], delta.params["name"]}
        assert not endpoint.requests
        for op in exported["operations"]:
            op["bypass_cache"] = True
        (tmp_path / "template.yaml").write_text(
            yaml.safe_dump(exported, sort_keys=False)
        )
        for case, before, added, calls in [
            ("mixed", old, fresh, 16),
            ("disjoint", old, [topics_candidate(4, "solo")], 3),
            ("no_old", [], fresh[:1], 1),
            ("no_delta", old, [], 0),
            ("empty", [], [], 0),
        ]:
            case_dir = tmp_path / case
            case_dir.mkdir()
            cfg = {
                **exported,
                "datasets": {
                    k: {"type": "memory", "path": rows}
                    for k, rows in [
                        (prior.params["name"], before),
                        (delta.params["name"], added),
                    ]
                },
            }
            path, result = case_dir / "pipeline.yaml", case_dir / "output.json"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            inputs = {
                prior.params["name"]: pd.DataFrame(before, columns=list(old[0])),
                delta.params["name"]: pd.DataFrame(
                    added, columns=first.params["input_cols"]
                ),
            }
            expected = {}
            execute = adapter.execute

            def traced(query, bindings):
                frame = execute(query, bindings)
                for label, expr in (
                    ("membership", group),
                    ("assemble_join", join),
                    ("topics", q),
                ):
                    if query is expr:
                        expected[label] = (
                            frame.astype(object)
                            .where(frame.notna(), None)
                            .to_dict("records")
                        )
                return frame

            start = len(endpoint.requests)
            with patch.object(adapter, "execute", side_effect=traced):
                adapter.execute(q, inputs)
            split = len(endpoint.requests)
            proc = subprocess.run(
                [sys.executable, __file__, str(path), str(result)],
                capture_output=True,
                text=True,
                timeout=180,
            )
            (case_dir / "execution.log").write_text(proc.stdout + proc.stderr)
            assert proc.returncode == 0, proc.stderr[-3000:]
            actual = json.loads(result.read_text())
            assert actual == expected
            assert all(list(row) == list(old[0]) for row in actual["topics"])

            def prompts(requests):
                return Counter(
                    json.dumps([m for m in r["messages"] if m["role"] != "system"], sort_keys=True) for r in requests
                )

            assert prompts(endpoint.requests[start:split]) == prompts(
                endpoint.requests[split:]
            )
            assert len(endpoint.requests) - split == calls
            if case == "mixed":
                bodies = Counter(
                    topics_summary(json.dumps(req))["body"] for req in endpoint.requests[split:]
                    if "body" in (
                        req["response_format"]["json_schema"]["schema"]["properties"]
                        if structured else req["tools"][0]["function"]["parameters"]["properties"]
                    )
                )
                assert bodies == Counter([
                    "detail-a", "detail-b", "detail-c detail-d detail-e",
                    "detail-a detail-b detail-old1",
                ])
                assert [r[GROUP_ID_COLUMN] for r in actual["membership"]] == [
                    0,
                    1,
                    2,
                    2,
                    2,
                ]
                assert [r["body"] for r in actual["topics"]] == [
                    "detail-old2",
                    "detail-a detail-b detail-old1",
                    "detail-c detail-d detail-e",
                ]
            evidence.append(
                dict(
                    case=case,
                    requests=calls,
                    members=len(actual["membership"]),
                    joined=len(actual["assemble_join"]),
                    topics=len(actual["topics"]),
                )
            )
            (tmp_path / "evidence.json").write_text(json.dumps(evidence, indent=2))


def test_moar_scores_topics_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("am_docetl_runner")
    from litellm import ModelResponse
    from agent_memory.adapters.docetl.moar_search import AdaptedSearch

    monkeypatch.chdir(tmp_path)
    prices = {"canned-model": 0.125, "canned-alternative": 0.0625}
    def priced_response(response: ModelResponse) -> float:
        response._completion_cost = prices[response.model.removeprefix("openai/")]
        return response._completion_cost

    monkeypatch.setattr("docetl.operations.utils.api.completion_cost", priced_response)
    q, old, fresh, answers = topics_case()
    first, prior = q.inputs[0].inputs
    delta = first.inputs[0].inputs[0]
    tables = {prior.params["name"]: old, delta.params["name"]: fresh}

    def write_plan(config: dict, label: str) -> str:
        config["pipeline"]["output"]["path"] = str(tmp_path / f"{label}.json")
        path = tmp_path / f"{label}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        return str(path)

    with canned_model(map_answers=answers) as endpoint, patch(
        "docetl.operations.utils.api.cache", nullcontext(Mock(get=lambda _: None))
    ):
        adapter = build_docetl_adapter(endpoint.base_url)
        truth = adapter.execute(q, {k: pd.DataFrame(v) for k, v in tables.items()}).to_dict("records")
        assert [r["body"] for r in truth] == [
            "detail-old2", "detail-a detail-b detail-old1", "detail-c detail-d detail-e",
        ]
        prompts = Counter(json.dumps(r["messages"]) for r in endpoint.requests)
        assert prompts.total() == 16
        config = adapter.export_pipeline(q)
        config["bypass_cache"] = True
        for op in config["operations"]:
            op["bypass_cache"] = True
        for name, rows in tables.items():
            config["datasets"][name]["path"] = rows
        baseline = write_plan(config, "baseline")
        scored = {}
        request_offset = len(endpoint.requests)

        def score(path: str) -> dict[str, float]:
            rows = json.loads(Path(path).read_text())
            nonlocal request_offset
            scored[path] = endpoint.requests[request_offset:]
            request_offset = len(endpoint.requests)
            return {"exact": float(rows == truth and all(list(r) == list(old[0]) for r in rows))}

        cheaper = "openai/canned-alternative"
        target = next(op["name"] for op in config["operations"] if op["type"] == "reduce")
        driver = AdaptedSearch(
            baseline, models=[cheaper], planning_model="offline-planner",
            sample=fresh, evaluate=score, output_dir=str(tmp_path), metric="exact",
            strategies=["change_model_cost"], goal="cost", max_iterations=1, initialize_models=False,
        )
        proposal_fees = []

        def reply(payload: dict, fee: float) -> ModelResponse:
            proposal_fees.append(fee)
            response = ModelResponse(choices=[{"message": {"role": "assistant", "content": json.dumps(payload)}}])
            response._hidden_params["response_cost"] = fee
            return response

        # Mock only the two planning-model responses. MOAR parses them, applies
        # its directive and writes the child plan, including all graph edges.
        with patch("docetl.moar.MOARSearch.litellm.completion", side_effect=lambda **_: reply(
            {"directive": "change model cost", "operators": [target]}, 0.03125
        )), patch("docetl.reasoning_optimizer.directives.change_model_cost.completion",
                  side_effect=lambda **_: reply({"model": cheaper}, 0.015625)):
            frontier = driver.search()
        child, = driver.root.children
        assert frontier == [child.get_id()] and driver.iteration_count == 1
        assert proposal_fees == [0.03125, 0.015625]
        alternative = child.yaml_file_path
        assert child.result_path and child.result_path != driver.root.result_path
        # Verify the saved candidate independently of the in-memory execution guard.
        expected = deepcopy(config)
        expected["pipeline"]["output"]["path"] = child.result_path
        next(op for op in expected["operations"] if op["name"] == target)["model"] = cheaper
        saved = yaml.safe_load(Path(alternative).read_text())
        # Independent branches can be topologically reordered; compare named edges.
        for plan in (saved, expected):
            plan["pipeline"]["steps"] = {step["name"]: step for step in plan["pipeline"]["steps"]}
        assert saved == expected
        assert list(scored) == [driver.root.result_path, child.result_path]
        for node, expected_cost in [(driver.root, 2.0), (child, 1.8125)]:
            calls = scored[node.result_path]
            assert driver.pareto_frontier.plans_accuracy[node] == 1
            assert prompts == Counter(json.dumps(r["messages"]) for r in calls)
            assert node.cost == sum(prices[r["model"]] for r in calls) == expected_cost
            changed = [r for r in calls if r["model"] == "canned-alternative"]
            bodies = Counter(topics_summary(json.dumps(r))["body"] for r in changed)
            assert bodies == (Counter(["detail-a", "detail-b", "detail-c detail-d detail-e"])
                              if node is child else Counter())

        assert driver.total_search_cost == sum(proposal_fees) + driver.root.cost + child.cost
        assert not driver.failures
        assert len(endpoint.requests) == 48


if __name__ == "__main__":
    _run_export(Path(sys.argv[1]), Path(sys.argv[2]))
