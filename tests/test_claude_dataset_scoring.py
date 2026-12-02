"""The v2 scoring contract, independent of provider judgment quality."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_memory.adapters.docetl.moar_evaluation import EvaluationSample  # noqa: E402
from tools.evaluation.moar_dataset.claude import make_scorer  # noqa: E402


def sample(*, required: bool = True) -> EvaluationSample:
    text = "I want to teach dance." if required else "Hello, nice to see you."
    criterion = ("Jon wants to teach dance." if required
                 else "Do not invent a durable preference from a greeting; empty is valid.")
    return EvaluationSample("career", {"log": [{"message": text}]}, {
        "checks": [{"id": "goal", "criterion": criterion,
                    "source_event_ids": ["D1:4"], "required": required}],
        "source_events": [{"event_id": "D1:4", "speaker": "Jon",
                           "text": text, "timestamp": "2023-01-20"}],
        "qa_references": ([{"question": "Why start a studio?", "answer": "To teach dance",
                            "evidence_event_ids": ["D1:4"]}]
                          if required else []),
        "historical_output": "MUST NOT REACH JUDGE",
        "source_notes": ["This is extraction; consolidation is not required."],
    })


def assessment(status: str = "pass", **gates: str) -> dict:
    return {
        "checks": [{"id": "goal", "status": status,
                    "reason": "D1:4 supports the stated goal; inspect output row 0."}],
        **{key: {"status": gates.get(key, "pass"), "reason": "Checked all output rows."}
           for key in ("no_unsupported_facts", "correct_attribution",
                       "unrelated_old_memory_preserved")},
    }


@pytest.mark.parametrize(("body", "verdict", "gates", "quality", "eligible"), [
    ("Jon hopes to teach dancing.", "pass", {}, 1.0, True),
    ("Jon enjoys dance.", "fail", {}, 0.0, True),
    ("Gina wants to teach dance.", "fail", {"correct_attribution": "fail"}, 0.0, False),
    ("Jon opened his studio on February 9.", "fail", {"no_unsupported_facts": "fail"}, 0.0, False),
])
def test_fixed_judgments_remain_distinct(body, verdict, gates, quality, eligible):
    """These are saved judge fixtures, not proof a real judge recognizes errors."""
    requests = []

    def complete(**kwargs):
        requests.append(kwargs)
        return assessment(verdict, **gates)

    output = [{"name": "goal", "description": "Career goal", "type": "user",
               "body": body, "source": "extra declared business column"}]
    original = deepcopy(output)
    result = make_scorer(complete=complete, model="configured-judge")(sample(), output)
    assert result["quality"] == quality
    assert result["eligible"] is eligible
    assert output == original
    assert len(requests) == result["request_count"] == 1
    assert requests[0]["model"] == "configured-judge"
    content = requests[0]["messages"][1]["content"]
    assert "MUST NOT REACH JUDGE" not in content
    assert json.loads(content)["qa_references"]
    assert json.loads(content)["source_notes"] == sample().evidence["source_notes"]


def test_empty_required_memory_is_low_quality_not_execution_failure():
    scorer = make_scorer(complete=lambda **_: assessment(), model="judge")
    required = scorer(sample(), [])
    assert required["quality"] == required["required_recall"] == 0
    assert required["assessment_valid"] is True
    assert required["checks"][0]["status"] == "fail"
    greeting = scorer(sample(required=False), [])
    assert greeting["quality"] == 1
    assert greeting["required_recall"] is None


@pytest.mark.parametrize("memory_type", ["user", "feedback", "project", "reference"])
def test_policy_memory_types_are_accepted(memory_type):
    output = [{"name": "goal", "description": "Career goal", "type": memory_type,
               "body": "Jon wants to teach dance.", "extra": "allowed"}]
    result = make_scorer(complete=lambda **_: assessment(), model="judge")(sample(), output)
    assert result["quality"] == 1


def test_unknown_memory_type_fails_before_judge():
    def unexpected(**kwargs):
        pytest.fail("invalid memory type must not trigger a judge request")

    output = [{"name": "goal", "description": "Career goal", "type": "invented",
               "body": "Jon wants to teach dance."}]
    with pytest.raises(ValueError, match="memory type"):
        make_scorer(complete=unexpected, model="judge")(sample(), output)


@pytest.mark.parametrize("response", [
    "not JSON", {}, assessment("uncertain"),
    {**assessment(), "checks": []},
    {**assessment(), "checks": assessment()["checks"] * 2},
])
def test_invalid_judge_is_not_zero_or_success(response):
    scorer = make_scorer(complete=lambda **_: response, model="judge")
    with pytest.raises(ValueError):
        scorer(sample(), [])


def test_future_qa_evidence_is_rejected_before_judging():
    case = sample()
    case.evidence["qa_references"][0]["evidence_event_ids"] = ["D9:1"]

    def unexpected(**kwargs):
        pytest.fail("invalid evidence must not trigger a model request")

    with pytest.raises(ValueError, match="unsupplied events"):
        make_scorer(complete=unexpected, model="judge")(case, [])


def test_in_memory_timestamp_uses_existing_serializer_without_changing_inputs():
    case = sample()
    timestamp = pd.Timestamp("2023-01-20T16:04:00+08:00")
    case.inputs["log"][0]["timestamp"] = timestamp
    requests = []

    def complete(**kwargs):
        requests.append(kwargs)
        return assessment()

    make_scorer(complete=complete, model="judge")(case, [])
    material = json.loads(requests[0]["messages"][1]["content"])
    assert material["inputs"]["log"][0]["timestamp"] == "2023-01-20T16:04:00+08:00"
    assert case.inputs["log"][0]["timestamp"] is timestamp
