"""Check the native input edges needed to export an AM maintenance expression."""

import pandas as pd
import pytest

from adapter_support import build_docetl_adapter, canned_model
from agent_memory.planner.differential_policy import PolicyDifferentiator
from moar_test_support import legacy_topics_spec
from agent_memory.adapters.docetl.adapter import DocetlAdapter
from agent_memory.adapters.docetl.prompt import compared_columns, join_slot
from agent_memory.adapters.docetl.sem_join import _join_params, build_verdict_config


def _run(
    adapter: DocetlAdapter, datasets: dict, operation: dict, step: dict
) -> list[dict]:
    from docetl.runner import DSLRunner

    cfg = adapter.config.runner_config(adapter.model)
    cfg.update(
        bypass_cache=True,
        datasets={k: {"type": "memory", "path": v} for k, v in datasets.items()},
        operations=[{**operation, "bypass_cache": True}],
        pipeline={**cfg["pipeline"], "steps": [step]},
    )
    runner = DSLRunner(cfg, max_threads=1)
    assert not runner.checkpoints
    rows, _ = runner.run()
    return rows


@pytest.mark.parametrize("name", ["project-A", "project-B"])
def test_unmatched_topics_are_not_recoverable_from_verdicts(name: str) -> None:
    """Same empty native outputs, different required results of the real Q'."""
    plan = PolicyDifferentiator().differentiate(legacy_topics_spec())
    q = next(
        n.maintenance_query for n in plan.nodes.values() if n.query.op == "sem_agg"
    )
    assert q is not None and q.op == "let"
    join = q.inputs[0]
    initial, old_source = join.inputs
    group = initial.inputs[0]
    delta_source = group.inputs[0]
    new = dict(name=name, description="new description", type="project", body=name)
    old = dict(
        name="old", description="old description", type="project", body="old text"
    )
    raw = {**new, "message": name, "role": "user", "timestamp": None, "session_id": "s"}
    with canned_model(map_answers={**new, "is_match": False}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        expected = adapter.execute(
            q,
            {
                delta_source.params["name"]: pd.DataFrame([raw]),
                old_source.params["name"]: pd.DataFrame([old]),
            },
        )
        assert expected.to_dict("records") == [old, new]
        # One unique candidate makes no group pairs, but must yield one member.
        assert adapter.execute(
            group, {delta_source.params["name"]: pd.DataFrame([raw])}
        )["name"].tolist() == [name]
        spec = {
            "type": "filter",
            "name": "compare",
            "prompt": "Are {{ input.a }} and {{ input.b }} alike?",
            "output": {"schema": {"keep_row": "bool"}},
        }
        before = len(endpoint.requests)
        assert (
            _run(
                adapter,
                {"pairs": []},
                spec,
                {"name": "edges", "input": "pairs", "operations": ["compare"]},
            )
            == []
        )
        assert len(endpoint.requests) == before
        params = _join_params(join)
        scope = compared_columns(params.instruction, params.scope(new, old))
        verdict = build_verdict_config(params.instruction, scope=scope)
        left = {join_slot("left", i): new[col] for i, col in enumerate(scope.left)}
        right = {join_slot("right", i): old[col] for i, col in enumerate(scope.right)}
        result = _run(
            adapter,
            {
                "fresh": [{**left, "left_id": 0, "allowed_right_ids": "|0|"}],
                "prior": [{**right, "right_id": 0}],
            },
            verdict,
            {
                "name": "hits",
                "operations": [{verdict["name"]: {"left": "fresh", "right": "prior"}}],
            },
        )
        assert result == []
        assert len(endpoint.requests) == before + 1


def test_native_code_reduce_does_not_receive_two_declared_inputs() -> None:
    from docetl.base_schemas import PipelineStep
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="input"):
        PipelineStep.model_validate(
            dict(name="both", input=["a", "b"], operations=["identity"])
        )

    with canned_model() as endpoint:
        rows = _run(
            build_docetl_adapter(endpoint.base_url),
            {
                "a": [{"from_a": 1}],
                "b": [{"from_b": 2}],
            },
            {
                "name": "identity",
                "type": "code_reduce",
                "code": "def transform(rows):\n    return {'received': rows}",
            },
            {"name": "both", "operations": [{"identity": {"left": "a", "right": "b"}}]},
        )
        assert rows[0]["received"] == [{"from_a": 1}]
        assert not endpoint.requests


def test_named_input_does_not_materialize_its_producer_once() -> None:
    """Both binary scans pull the preceding semantic step without a checkpoint."""
    from docetl.runner import DSLRunner

    with canned_model(
        map_answers={"body": "generated body", "is_match": True}
    ) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        cfg = adapter.config.runner_config(adapter.model)
        cfg.update(
            bypass_cache=True,
            datasets={"raw": {"type": "memory", "path": [{"text": "one"}]}},
            operations=[
                {
                    "name": "generate",
                    "type": "map",
                    "prompt": "Summarize {{ input.text }}.",
                    "output": {"schema": {"body": "string"}},
                    "bypass_cache": True,
                },
                {
                    "name": "compare",
                    "type": "equijoin",
                    "comparison_prompt": "Do {{ left.body }} and {{ right.body }} match?",
                    "blocking_conditions": ["True"],
                    "blocking_threshold": None,
                    "bypass_cache": True,
                },
            ],
            pipeline={
                **cfg["pipeline"],
                "steps": [
                    {"name": "fresh", "input": "raw", "operations": ["generate"]},
                    {
                        "name": "matches",
                        "operations": [
                            {"compare": {"left": "fresh", "right": "fresh"}}
                        ],
                    },
                ],
            },
        )
        runner = DSLRunner(cfg, max_threads=1)
        assert not runner.checkpoints
        rows, _ = runner.run()
        assert len(rows) == 1
        prompts = [r["messages"][-1]["content"] for r in endpoint.requests]
        assert len(prompts) == 3
        assert sum("Summarize one." in prompt for prompt in prompts) == 2
