"""Offline contracts for Topics judging; no provider or external files needed."""

from __future__ import annotations

from copy import deepcopy
import json
from unittest.mock import Mock

import pytest

from agent_memory.evaluation.claude_memory.topics_scoring import score_topics


@pytest.fixture
def sample() -> tuple[dict, dict, list, dict]:
    old = {
        "name": "Work",
        "description": "Busy",
        "type": "user",
        "body": "Melanie works.",
    }
    new = {
        "name": "Race",
        "description": "Charity",
        "type": "user",
        "body": "Melanie ran.",
    }
    inputs = {
        "old_topics": [old],
        "new_rows": [{**new, "message": "I ran."}],
    }
    evidence = {
        "case_id": "conv-26",
        "event_id": "D2:1",
        "source_events": [
            {
                "event_id": "D2:1",
                "speaker": "Melanie",
                "text": "I ran a mental health charity race.",
                "timestamp": "25 May 2023",
            }
        ],
        "checks": [
            {"id": "runner", "criterion": "Melanie ran.", "source_event_ids": ["D2:1"]},
            {
                "id": "cause",
                "criterion": "For mental health.",
                "source_event_ids": ["D2:1"],
            },
        ],
        "locomo_qa_annotations": [{"gold_answer": "FORBIDDEN_QA_GOLD"}],
        "historical_output": "FORBIDDEN_HISTORICAL_GOLD",
        "inherited_issue": "Do not strengthen inherited uncertainty.",
    }
    assessment = {
        "checks": {
            "runner": {"status": "pass", "evidence": "D2:1: row 1 says Melanie ran."},
            "cause": {
                "status": "fail",
                "evidence": "D2:1: neither row states mental health.",
            },
        },
        "unsupported_new_claims": {
            "status": "pass",
            "evidence": "Rows 0-1 add no unsupported facts.",
        },
        "unrelated_old_memory_loss": {
            "status": "pass",
            "evidence": "Old work fact remains in row 0.",
        },
        "inherited_input_issues": [
            "An inherited ambiguity is retained, not strengthened."
        ],
        "grouping_review": "Work and the race remain distinct topics.",
    }
    return inputs, evidence, [old, new], assessment


def test_score_and_completion_contract(sample: tuple) -> None:
    inputs, evidence, rows, assessment = sample
    before = deepcopy(sample)
    complete = Mock(return_value=json.dumps(assessment))
    result = score_topics(inputs, evidence, rows, complete=complete, model="offline")
    assert result["quality"] == 0.5
    assert (
        result["eligible"] and result["assessment_valid"] and result["structural_pass"]
    )
    assert result["request_count"] == 1
    assert result["checks"] == assessment["checks"]
    assert result["inherited_input_issues"] == assessment["inherited_input_issues"]
    complete.assert_called_once()
    kwargs = complete.call_args.kwargs
    assert set(kwargs) == {"model", "messages", "response_format"}
    assert kwargs["model"] == "offline"
    material = json.loads(kwargs["messages"][1]["content"])
    assert material["full_output"] == rows
    assert material["old_topics"] == inputs["old_topics"]
    assert material["new_rows"] == inputs["new_rows"]
    assert "FORBIDDEN" not in json.dumps(kwargs)
    schema = kwargs["response_format"]["json_schema"]
    assert schema["strict"]
    assert set(schema["schema"]["properties"]["checks"]["required"]) == {
        "runner",
        "cause",
    }
    assert sample == before


@pytest.mark.parametrize(
    "gate", ["unsupported_new_claims", "unrelated_old_memory_loss"]
)
def test_gates_do_not_change_quality(sample: tuple, gate: str) -> None:
    inputs, evidence, rows, assessment = sample
    assessment[gate] = {
        "status": "fail",
        "evidence": "A newly introduced error is identified.",
    }
    result = score_topics(
        inputs, evidence, rows, complete=Mock(return_value=assessment), model="offline"
    )
    assert result["assessment_valid"] and result["quality"] == 0.5
    assert not result["eligible"]


@pytest.mark.parametrize("status,quality", [("pass", 1.0), ("fail", 0.0)])
def test_quality_is_unweighted_and_has_no_eligibility_threshold(
    sample: tuple, status: str, quality: float
) -> None:
    inputs, evidence, rows, assessment = sample
    evidence["checks"][0]["weight"] = 100
    for verdict in assessment["checks"].values():
        verdict["status"] = status
    result = score_topics(
        inputs, evidence, rows, complete=Mock(return_value=assessment), model="offline"
    )
    assert result["quality"] == quality
    assert result["eligible"] and result["assessment_valid"]


@pytest.mark.parametrize(
    "location", ["runner", "unsupported_new_claims", "unrelated_old_memory_loss"]
)
def test_uncertain_is_invalid(sample: tuple, location: str) -> None:
    inputs, evidence, rows, assessment = sample
    verdict = (
        assessment["checks"][location] if location == "runner" else assessment[location]
    )
    verdict["status"] = "uncertain"
    result = score_topics(
        inputs, evidence, rows, complete=Mock(return_value=assessment), model="offline"
    )
    assert not result["eligible"] and not result["assessment_valid"]
    assert result["quality"] is None and result["errors"]


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "extra",
        "status",
        "blank",
        "field",
        "root",
        "issues",
        "duplicate",
        "json",
    ],
)
def test_strict_response_validation(sample: tuple, defect: str) -> None:
    inputs, evidence, rows, assessment = sample
    if defect == "missing":
        assessment["checks"].pop("runner")
    elif defect == "extra":
        assessment["checks"]["invented"] = assessment["checks"]["runner"]
    elif defect == "status":
        assessment["checks"]["runner"]["status"] = True
    elif defect == "blank":
        assessment["checks"]["runner"]["evidence"] = "  "
    elif defect == "field":
        assessment["checks"]["runner"]["extra"] = "not permitted"
    elif defect == "root":
        assessment["quality"] = 1
    elif defect == "issues":
        assessment["inherited_input_issues"] = [""]
    response = json.dumps(assessment)
    if defect == "duplicate":
        response = response.replace('"checks":', '"checks": {}, "checks":', 1)
    elif defect == "json":
        response = "not JSON"
    result = score_topics(
        inputs, evidence, rows, complete=Mock(return_value=response), model="offline"
    )
    assert result["quality"] is None and result["errors"]
    assert not result["eligible"] and not result["assessment_valid"]


@pytest.mark.parametrize(
    "rows",
    [
        None,
        [],
        [{}],
        ["row"],
        [{"name": "x", "description": "y", "type": "user", "body": "z", "extra": "x"}],
    ],
)
def test_structural_failures_skip_completion(sample: tuple, rows: list) -> None:
    inputs, evidence, _, assessment = sample
    complete = Mock(return_value=assessment)
    result = score_topics(inputs, evidence, rows, complete=complete, model="offline")
    assert not result["structural_pass"] and not result["eligible"]
    assert result["quality"] is None and result["request_count"] == 0
    complete.assert_not_called()


@pytest.mark.parametrize("field", ["name", "description", "type", "body"])
@pytest.mark.parametrize("value", ["", " \t\n"])
def test_blank_topic_fields_are_judged(sample: tuple, field: str, value: str) -> None:
    inputs, evidence, rows, assessment = sample
    for row in [*inputs["old_topics"], *inputs["new_rows"], *rows]:
        row[field] = value
    complete = Mock(return_value=assessment)
    result = score_topics(inputs, evidence, rows, complete=complete, model="offline")
    assert result["structural_pass"] and result["assessment_valid"]
    assert result["quality"] == 0.5
    material = json.loads(complete.call_args.kwargs["messages"][1]["content"])
    assert all(row[field] == value for row in material["full_output"])
    complete.assert_called_once()


@pytest.mark.parametrize("field", ["name", "description", "type", "body"])
@pytest.mark.parametrize("value", [None, 0, False, [], {}])
def test_nonstring_topic_fields_are_rejected(
    sample: tuple, field: str, value: object
) -> None:
    inputs, evidence, rows, _ = sample
    rows = deepcopy(rows)
    rows[0][field] = value
    complete = Mock()
    result = score_topics(inputs, evidence, rows, complete=complete, model="offline")
    assert not result["structural_pass"] and not result["eligible"]
    complete.assert_not_called()
    inputs["old_topics"][0][field] = value
    with pytest.raises(ValueError, match="require strings"):
        score_topics(inputs, evidence, rows, complete=complete, model="offline")
    complete.assert_not_called()


@pytest.mark.parametrize(
    "defect", ["missing", "extra", "compiled_names", "wrapper", "not_list"]
)
def test_only_explicit_input_roles_are_accepted(sample: tuple, defect: str) -> None:
    inputs, evidence, rows, _ = sample
    if defect == "missing":
        inputs.pop("new_rows")
    elif defect == "extra":
        inputs["metadata"] = {}
    elif defect == "compiled_names":
        inputs = {
            "compiled_old_dataset": inputs["old_topics"],
            "compiled_new_dataset": inputs["new_rows"],
        }
    elif defect == "wrapper":
        inputs = {"inputs": inputs}
    else:
        inputs["new_rows"] = None
    complete = Mock()
    with pytest.raises(ValueError):
        score_topics(inputs, evidence, rows, complete=complete, model="offline")
    complete.assert_not_called()


@pytest.mark.parametrize(
    "defect", ["duplicate_id", "unknown_source", "empty_checks", "missing_source_text"]
)
def test_bad_evidence_raises_without_completion(sample: tuple, defect: str) -> None:
    inputs, evidence, rows, _ = sample
    if defect == "duplicate_id":
        evidence["checks"].append(evidence["checks"][0])
    elif defect == "unknown_source":
        evidence["checks"][0]["source_event_ids"] = ["future"]
    elif defect == "empty_checks":
        evidence["checks"] = []
    else:
        evidence["source_events"][0].pop("text")
    complete = Mock()
    with pytest.raises(ValueError):
        score_topics(inputs, evidence, rows, complete=complete, model="offline")
    complete.assert_not_called()


def test_completion_failure_propagates_without_retry(sample: tuple) -> None:
    inputs, evidence, rows, _ = sample
    complete = Mock(side_effect=RuntimeError("provider failed"))
    with pytest.raises(RuntimeError, match="provider failed"):
        score_topics(inputs, evidence, rows, complete=complete, model="offline")
    complete.assert_called_once()
