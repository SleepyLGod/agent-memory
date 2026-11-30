"""Independent sample execution, scores and current candidate inputs."""

from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from adapter_support import build_docetl_adapter, canned_model
from agent_memory.adapters.docetl.moar_directives import target_input
from agent_memory.adapters.docetl.moar_evaluation import (
    EvaluationSample,
    SampleEvaluation,
)
from moar_test_support import offline, proposal, query, reply, setup_search  # noqa: F401


def test_multi_sample_native_initialization_publishes_representative_output(tmp_path: Path) -> None:
    from docetl.moar.MOARSearch import MOARSearch

    first = [{"g": "A", "text": "first", "id": 1}, {"g": "B", "text": "second", "id": 2}]
    second = [{"g": "C", "text": "other sample", "id": 3}]
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, cfg, _ = setup_search(
            tmp_path, build_docetl_adapter(endpoint.base_url), query("map"),
            "chaining", first, initialize_models=True,
        )
        driver.evaluation = SampleEvaluation([
            EvaluationSample("first", {key: first for key in cfg["datasets"]}, {}),
            EvaluationSample("second", {key: second for key in cfg["datasets"]}, {}),
        ], lambda sample, rows: {"exact": 1.0}, "exact")
        endpoint.requests.clear()
        with patch.object(MOARSearch, "search", return_value=[]):
            driver.search()
        assert len(endpoint.requests) == 9  # Three plans, each with two independent samples.
        assert len(driver.completed_candidates) == 3
        for node, score in driver.completed_candidates:
            assert score == 1.0
            assert node.cost == 3 * 0.125 / 2
            reports = node.evaluation_report
            assert [r["sample"] for r in reports] == ["first", "second"]
            assert json.loads(Path(node.result_path).read_text()) == json.loads(Path(reports[0]["output"]).read_text())
            assert len(json.loads(Path(node.result_path).read_text())) == 2


@pytest.mark.parametrize("kind", ["map", "filter", "grouped", "global"])
def test_multiple_samples_native_search(tmp_path: Path, kind: str) -> None:
    row = {"g": "A", "text": "A1", "id": 2**53 + 1}
    scored = []
    with canned_model(map_answers={"summary": "ok", "keep_row": True}) as endpoint:
        driver, cfg, _ = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query(kind),
            "change_model_cost",
            [row],
        )
        samples = [
            EvaluationSample(
                "first", {k: [row] for k in cfg["datasets"]}, {"score": 0.0}
            ),
            EvaluationSample(
                "second", {k: [row, row] for k in cfg["datasets"]}, {"score": 1.0}
            ),
        ]

        def score(sample: EvaluationSample, rows: list[dict]) -> dict:
            assert len(rows) == (
                1
                if kind in {"global", "grouped"}
                else len(next(iter(sample.inputs.values())))
            )
            if kind == "map":
                assert all(r["id"] == 2**53 + 1 for r in rows)
            scored.append(sample.name)
            return {"exact": sample.evidence["score"], "eligible": True}

        driver.evaluation = SampleEvaluation(samples, score, "exact")
        driver._capture_inputs = driver.root.capture_inputs = True
        before = deepcopy(driver.root.parsed_yaml)
        target, action = driver._build_action_options(driver.root, "cost")[0]
        start = len(endpoint.requests)
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": action, "operators": [target]}),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.change_model_cost.completion",
                return_value=reply(proposal("change_model_cost", {})),
            ),
        ):
            driver.search()
        assert not driver.failures
        assert scored == ["first", "second"] * 2
        assert driver.root.parsed_yaml == before
        expected_calls = 4 if kind in {"global", "grouped"} else 6
        assert len(endpoint.requests) - start == expected_calls
        assert driver.execution_cost == expected_calls * 0.125
        assert driver.total_search_cost == driver.execution_cost + driver.proposal_cost
        for node in [driver.root, *driver.root.children]:
            assert node.cost == expected_calls * 0.125 / 4
            assert node.eligible
            assert list(node.sample_operation_inputs) == ["first", "second"]
            assert len(target_input(node, target)) == 1
            assert node.selected_input_sample == "first"
            report = json.loads(
                Path(node.result_path).with_suffix(".evaluation.json").read_text()
            )
            assert [r["assessment"]["exact"] for r in report] == [0.0, 1.0]


def test_failed_sample_keeps_spend_not_inputs(tmp_path: Path) -> None:
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, cfg, _ = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("map"),
            "change_model_cost",
            [{"g": "A", "text": "A1", "id": 1}],
        )

        def score(sample: EvaluationSample, rows: list[dict]) -> dict:
            if sample.name == "bad":
                raise ValueError("judge did not answer")
            return {"exact": 1.0}

        driver.evaluation = SampleEvaluation(
            [
                EvaluationSample(
                    name,
                    {k: [{"g": "A", "text": "A1", "id": 1}] for k in cfg["datasets"]},
                    {},
                )
                for name in ["good", "bad"]
            ],
            score,
            "exact",
        )
        assert driver.simulate(driver.root) == (-1.0, float("-inf"))
        assert driver.execution_cost == driver.total_search_cost == 0.25
        assert driver.root.cost == -1
        assert not driver.root.sample_operation_inputs
        assert not driver.root.sample_result
        assert driver.root.evaluation_report is not None
        assert len(driver.root.evaluation_report) == 2


def test_sample_names_and_binding_validation(tmp_path: Path) -> None:
    sample = EvaluationSample("a", {}, {})
    with pytest.raises(ValueError, match="unique"):
        SampleEvaluation([sample, sample], lambda *_: {}, "quality")


def test_input_selection_skips_empty_without_merging() -> None:
    from types import SimpleNamespace

    node = SimpleNamespace(
        parsed_yaml={"pipeline": {"steps": [{"name": "s", "operations": ["m"]}]}},
        sample_operation_inputs={
            "empty": {"s/m": []},
            "later": {"s/m": [{"id": 2}]},
            "last": {"s/m": [{"id": 3}]},
        },
    )
    assert target_input(node, "m") == [{"id": 2}]
    assert node.selected_input_sample == "later"


def test_two_named_tables_never_cross_samples(tmp_path: Path) -> None:
    import yaml
    from agent_memory.adapters.docetl.adapter import DocetlAdapter
    from agent_memory.adapters.docetl.moar import AdaptedCandidate
    from agent_memory.policy.logical import QueryExpr
    from agent_memory.policy.relation import Relation

    a, b = [
        Relation(QueryExpr("materialized_view", params={"name": n, "columns": ("id",)}))
        for n in ("a", "b")
    ]
    cfg = DocetlAdapter().export_pipeline(a.join(b, on="id").expr)
    cfg["pipeline"]["output"]["path"] = str(tmp_path / "results.json")
    path = tmp_path / "query.yaml"
    path.write_text(yaml.safe_dump(cfg))
    node = AdaptedCandidate(str(path))

    def score(s: EvaluationSample, rows: list[dict]) -> dict:
        assert len(rows) == s.evidence["count"]
        assert all(all(v == 2**53 + 1 for v in r.values()) for r in rows)
        return {"quality": 1.0}

    evaluation = SampleEvaluation(
        [
            EvaluationSample(
                "disjoint", {"a": [{"id": 1}], "b": [{"id": 2}]}, {"count": 0}
            ),
            EvaluationSample(
                "duplicates",
                {"a": [{"id": 2**53 + 1}] * 2, "b": [{"id": 2**53 + 1}] * 2},
                {"count": 4},
            ),
            EvaluationSample("empty", {"a": [], "b": []}, {"count": 0}),
        ],
        score,
        "quality",
    )
    with patch(
        "docetl.operations.utils.api.APIWrapper.call_llm",
        side_effect=AssertionError("no model needed"),
    ):
        assert evaluation.evaluate(node, 1) == (0.0, 1.0)
    with pytest.raises(ValueError, match="all named inputs"):
        SampleEvaluation(
            [EvaluationSample("missing", {"a": []}, {})], score, "quality"
        ).evaluate(node)
    assert node.cost == -1
    assert not node.sample_operation_inputs


def test_evaluation_serializes_carried_timestamp_without_changing_input(tmp_path: Path) -> None:
    import pandas as pd
    import yaml
    from agent_memory.adapters.docetl.adapter import DocetlAdapter
    from agent_memory.adapters.docetl.records import FrameRecords
    from agent_memory.adapters.docetl.moar_search import AdaptedSearch
    from agent_memory.adapters.docetl.moar_rewrites import graph_samples
    from agent_memory.policy.logical import QueryExpr
    from agent_memory.policy.relation import Relation

    relation = Relation(QueryExpr("materialized_view", params={"name": "rows", "columns": ("id", "at")}))
    config = DocetlAdapter().export_pipeline(relation.select(["id", "at"]).expr)
    config["pipeline"]["output"]["path"] = str(tmp_path / "result.json")
    path = tmp_path / "query.yaml"
    path.write_text(yaml.safe_dump(config))
    timestamp = pd.Timestamp("2026-11-28T10:00:00+08:00")
    frame = pd.DataFrame({"id": [2**53 + 1], "at": [timestamp]})
    rows = FrameRecords(frame)

    def score(sample: EvaluationSample, result: list[dict]) -> dict:
        assert result == [{"id": 2**53 + 1, "at": timestamp.isoformat()}]
        assert sample.inputs["rows"][0]["at"] == timestamp
        return {"quality": 1.0}

    evaluation = SampleEvaluation([EvaluationSample("dated", {"rows": rows}, {})], score, "quality")
    search = AdaptedSearch(str(path), models=["openai/canned-model"],
        planning_model="openai/canned-model", sample={"rows": rows}, evaluation=evaluation,
        metric="quality", output_dir=str(tmp_path / "search"),
        strategies=["change_model_cost"], initialize_models=False)
    node = search.root
    node.capture_inputs = True
    assert evaluation.evaluate(node, 1) == (0.0, 1.0)
    prompt, _ = search._expansion_prompt(node, [], "cost")
    assert timestamp.isoformat() in prompt
    assert timestamp.isoformat() in json.dumps(graph_samples(node))
    assert rows[0]["at"] == timestamp
    pd.testing.assert_frame_equal(rows.frame, frame)


@pytest.mark.parametrize(
    "baseline_eligible,candidate_eligible",
    [(True, False), (False, True), (False, False)],
)
def test_ineligible_scores_preserve_evaluator_score_costs_and_reports(
    tmp_path: Path, baseline_eligible: bool, candidate_eligible: bool
) -> None:
    from unittest.mock import Mock

    row = {"g": "A", "text": "A1", "id": 1}
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, cfg, _ = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("map"),
            "change_model_cost",
            [row],
        )
        samples = [
            EvaluationSample("first", {k: [row] for k in cfg["datasets"]}, {}),
            EvaluationSample("second", {k: [row, row] for k in cfg["datasets"]}, {}),
        ]
        # Only one failed sample gate suffices; the candidate's raw mean is better.
        assessments = [
            {"exact": 0.25, "eligible": True, "assessment_valid": True},
            {"exact": 0.75, "eligible": baseline_eligible, "assessment_valid": True},
            {"exact": 0.75, "eligible": True, "assessment_valid": True},
            {"exact": 1.0, "eligible": candidate_eligible, "assessment_valid": True},
        ]
        score = Mock(side_effect=deepcopy(assessments))
        driver.evaluation = SampleEvaluation(samples, score, "exact")
        baseline_config = deepcopy(driver.root.parsed_yaml)
        target, action = driver._build_action_options(driver.root, "cost")[0]
        simulate_original = driver.simulate
        simulations = []

        def simulate(node) -> tuple[float, float]:
            result = simulate_original(node)
            simulations.append((node, result))
            return result

        start = len(endpoint.requests)
        with (
            patch.object(driver, "simulate", side_effect=simulate),
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": action, "operators": [target]}),
            ),
            patch(
                "docetl.reasoning_optimizer.directives.change_model_cost.completion",
                return_value=reply(proposal("change_model_cost", {})),
            ),
        ):
            driver.search()

        assert not driver.failures
        assert score.call_count == 4
        assert len(driver.root.children) == 1
        candidate = driver.root.children[0]
        assert driver.root.parsed_yaml == baseline_config
        assert driver.completed_candidates == [(driver.root, 0.5), (candidate, 0.875)]
        assert simulations == [
            (driver.root, (0.1875, 0.5)),
            (candidate, (0.1875, 0.875)),
        ]
        assert driver.pareto_frontier.frontier_plans == [candidate]
        assert len(endpoint.requests) - start == 6
        assert driver.execution_cost == 0.75
        assert driver.execution_cost_complete
        assert driver.total_search_cost == pytest.approx(
            driver.execution_cost + driver.proposal_cost
        )
        for index, (node, eligible) in enumerate(
            [(driver.root, baseline_eligible), (candidate, candidate_eligible)]
        ):
            assert node.eligible is eligible
            assert node.cost == 0.1875
            assert node.execution_spend == 0.375
            assert node.execution_cost_complete
            assert node.sample_result
            assert node.result_path is not None
            report = json.loads(
                Path(node.result_path).with_suffix(".evaluation.json").read_text()
            )
            assert report == node.evaluation_report
            assert [r["sample"] for r in report] == ["first", "second"]
            assert [r["assessment"] for r in report] == assessments[
                index * 2 : index * 2 + 2
            ]
            assert [r["execution_cost"] for r in report] == [0.125, 0.25]
            assert all("error" not in r for r in report)
