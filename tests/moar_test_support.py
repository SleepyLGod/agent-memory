"""Shared offline services, proposals and query builders for MOAR tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import nullcontext
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import yaml

from agent_memory import ClaudeMemory, Log, Relation
from agent_memory.policy.logical import MemorySpec, MemoryView, QueryExpr

if TYPE_CHECKING:
    from agent_memory.adapters.docetl.adapter import DocetlAdapter
    from agent_memory.adapters.docetl.moar_search import AdaptedSearch


@pytest.fixture(autouse=True)
def offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Disable answer caching and give simulated model calls a fixed test cost."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "canned-endpoint")

    def priced(response: Any) -> float:
        response._completion_cost = 0.125
        return response._completion_cost

    monkeypatch.setattr("docetl.operations.utils.api.completion_cost", priced)
    with patch(
        "docetl.operations.utils.api.cache", nullcontext(Mock(get=lambda _: None))
    ):
        yield


@pytest.fixture(autouse=True)
def graph_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Disable graph-test answer caching without replacing native cost calculation."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "canned-endpoint")
    with patch(
        "docetl.operations.utils.api.cache", nullcontext(Mock(get=lambda _: None))
    ):
        yield


def reply(payload: dict) -> Any:
    """Wrap a simulated native directive response with its proposal cost."""
    from litellm import ModelResponse

    response = ModelResponse(
        choices=[{"message": {"role": "assistant", "content": json.dumps(payload)}}]
    )
    response._hidden_params["response_cost"] = 0.015625
    return response


def contents(raw: str) -> str:
    """Make group membership and duplicate contributions observable in answers."""
    prompt = json.loads(raw)["messages"][-1]["content"]
    return "|".join(re.findall(r"[AB][0-9]+", prompt))


def proposal(strategy: str, op: dict) -> dict:
    """Return native directive inputs for the shared single-target test queries."""
    if strategy == "change_model_cost":
        return {"model": "openai/canned-alternative"}
    if strategy in {"gleaning", "reduce_gleaning"}:
        return {
            "validation_prompt": "Check completeness.",
            "num_rounds": 1,
            "model": "openai/canned-model",
        }
    if strategy == "chaining":
        return {
            "new_ops": [
                {
                    "name": "extract",
                    "prompt": "Read {{ input.text }}",
                    "output_keys": ["detail"],
                },
                {
                    "name": "finish",
                    "prompt": "Use {{ input.detail }}",
                    "output_keys": list(op["output"]["schema"]),
                },
            ]
        }
    if strategy == "reduce_chaining":
        return {
            "map_name": "extract",
            "map_prompt": "Read {{ input.text }}",
            "new_key": "detail",
            "modified_reduce_prompt": "Summarize {% for input in inputs %}{{ input.detail }}{% endfor %}",
        }
    return {
        "map_config": {
            "name": "subgroup",
            "prompt": "Classify {{ input.text }}",
            "output_keys": ["bucket"],
        },
        "additional_key": "bucket",
        "reduce_1_name": "partial",
        "reduce_1_prompt": "{% for input in inputs %}{{ input.text }}{% endfor %}",
        "reduce_2_prompt": "{% for input in inputs %}{{ input.summary }}{% endfor %}",
    }


def query(kind: str, renamed: bool = False) -> QueryExpr:
    """Build the public queries shared by search and strategy regressions."""
    log = Log({"g": "group", "text": "text", "id": "id"})
    if renamed:
        log = log.alias("renamed")
    if kind in {"map", "composed"}:
        mapped = log.sem_map(
            input_cols=["text"], instruction="Read {text}", output_cols=["summary"]
        )
        return (mapped.concat(mapped) if kind == "composed" else mapped).expr
    if kind == "filter":
        return log.sem_filter(instruction="Keep {text}?").expr
    parent = log.group_by("g") if kind == "grouped" else log
    return parent.sem_agg(
        input_cols=["text"], instruction="Summarize", output_cols=["summary"]
    ).expr


def setup_search(
    tmp_path: Path,
    adapter: DocetlAdapter,
    q: QueryExpr,
    strategy: str,
    rows: list[dict] | dict[str, list[dict]],
    **kwargs: Any,
) -> tuple[AdaptedSearch, dict, list]:
    """Export a query and evaluate candidates against its direct execution."""
    from agent_memory.adapters.docetl.moar_search import AdaptedSearch

    cfg = adapter.export_pipeline(q)
    tables = rows if isinstance(rows, dict) else {k: rows for k in cfg["datasets"]}
    for name, spec in cfg["datasets"].items():
        spec["path"] = tables[name]
    cfg["bypass_cache"] = True
    cfg["pipeline"]["output"]["path"] = str(tmp_path / "baseline.json")
    path = tmp_path / "baseline.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    direct = adapter.execute(q, {k: pd.DataFrame(v) for k, v in tables.items()}).astype(
        object
    )
    expected = direct.where(direct.notna(), None).to_dict("records")
    scored = []

    def score(path: str) -> dict[str, float]:
        actual = json.loads(Path(path).read_text())
        assert actual == expected
        scored.append(actual)
        return {"exact": 1.0}

    options = {
        "initialize_models": False,
        "strategies": [strategy],
        "max_iterations": 1,
        "goal": "cost" if strategy == "change_model_cost" else "acc",
        **kwargs,
    }
    driver = AdaptedSearch(
        str(path),
        models=options.pop("models", ["openai/canned-model", "openai/canned-alternative"]),
        planning_model=options.pop("planning_model", "offline-planner"),
        sample=tables,
        evaluate=score,
        metric="exact",
        output_dir=str(tmp_path / "search"),
        **options,
    )
    return driver, cfg, scored


def graph() -> dict:
    """Build a two-step graph with duplicate input occurrences."""
    return {
        "named_graph": True,
        "default_model": "openai/canned-model",
        "bypass_cache": True,
        "max_threads": 1,
        "datasets": {"raw": {"type": "memory", "path": [{"x": 1}, {"x": 1}]}},
        "operations": [
            {
                "name": "a",
                "type": "code_map",
                "code": "def transform(row):\n    return {**row, 'a': 2}",
            },
            {
                "name": "b",
                "type": "code_map",
                "code": "def transform(row):\n    return {**row, 'b': 3}",
            },
        ],
        "pipeline": {
            "steps": [
                {"name": "first", "input": "raw", "operations": ["a"]},
                {"name": "last", "input": "first", "operations": ["b"]},
            ],
            "output": {"type": "file", "path": "/tmp/am-unused-output.json"},
        },
    }


def expand(
    driver: Any, node: Any, strategy: str, targets: list[str], payload: dict
) -> Any:
    """Drive native generation and application, not a preconstructed candidate."""
    module = "change_model_cost" if strategy == "change model cost" else strategy
    with (
        patch(
            "docetl.moar.MOARSearch.litellm.completion",
            return_value=reply({"directive": strategy, "operators": targets}),
        ),
        patch(
            f"docetl.reasoning_optimizer.directives.{module}.completion",
            return_value=reply(payload),
        ),
    ):
        children = driver.expand(
            node, "cost" if strategy == "change model cost" else "acc"
        )
    assert children
    return children[0]


def chunk_proposal(strategy: str, field: str = "text") -> dict:
    """Provide chunking directive responses without constructing the candidate."""
    common = {
        "chunk_size": 2,
        "split_key": field,
        "reduce_prompt": "Combine {% for input in inputs %}{{ input.summary }}{% endfor %}",
    }
    if strategy == "doc_chunking":
        return {**common, "sub_prompt": "Read {{ input." + field + "_chunk_rendered }}"}
    return {
        **common,
        "reduce_prompt": "Read {% for input in inputs %}{{ input."
        + field
        + "_chunk }}{% endfor %}",
        "topk_config": {
            "method": "fts",
            "k": 1,
            "keys": [field + "_chunk"],
            "query": "alpha",
        },
    }


def deployment(
    base: str = "http://127.0.0.1:9123/v1", price: float = 0.0
) -> list[dict]:
    """Bind a simulated embedding service to an explicit test credential."""
    return [
        {
            "model_name": "vectors",
            "litellm_params": {
                "model": "openai/team/encoder",
                "api_base": base,
                "api_key": "os.environ/AM_TEST_VECTOR_KEY",
                "max_retries": 0,
            },
            "model_info": {"input_cost_per_token": price, "output_cost_per_token": 0.0},
        }
    ]


def p2_proposal(strategy: str, op: dict) -> dict:
    """Supply P2 directive responses through the native generation interface."""
    if strategy == "clarify_instructions":
        return {"clarified_prompt": "Read carefully. " + op["prompt"]}
    if strategy in {"doc_compression", "doc_summarization"}:
        return {
            "name": "prepare",
            "document_key": "text",
            "model": "openai/canned-model",
            "prompt": "Keep all facts"
            if strategy == "doc_compression"
            else "Read {{ input.text }}",
        }
    if strategy == "take_head_tail":
        return {
            "name": "prepare",
            "document_key": "text",
            "head_words": 1,
            "tail_words": 0,
        }
    if strategy == "isolating_subtasks":
        return {
            "subtasks": [
                {
                    "name": "part",
                    "prompt": "Read {{ input.text }}",
                    "output_keys": list(op["output"]["schema"]),
                }
            ],
            "aggregation_prompt": "Use {{ input.subtask_1_output }}",
        }
    if strategy == "cascade_filtering":
        return {
            "code_pre_filters": [],
            "llm_pre_filters": [
                {
                    "name": "prefilter",
                    "prompt": "Keep {{ input.text }}?",
                    "reasoning": "Check relevance",
                }
            ],
            "analysis_summary": "Retain relevant rows",
        }
    raise AssertionError(strategy)


def agent_response(payload: dict) -> Callable[..., Any]:
    """Answer the native agent decision followed by its requested proposal."""
    def answer(**kwargs: Any) -> Any:
        if kwargs["response_format"].__name__ == "AgentDecision":
            return reply({"action": "output_schema", "reasoning": "Ready"})
        return reply(payload)

    return answer


def _topics_record(n: int, detail: str) -> dict:
    return dict(
        name=f"topic-{n}",
        description=f"reference-{n}",
        type="project",
        body=f"detail-{detail}",
    )


def topics_candidate(n: int, detail: str, suffix: str = "") -> dict:
    """Build one extracted topic row for the shared maintenance scenario."""
    return {
        **_topics_record(n, detail),
        "description": f"reference-{n}{suffix}",
        "message": "source",
        "role": "user",
        "timestamp": "2026-01-01",
        "session_id": "s",
    }


def topics_summary(raw: str) -> dict:
    """Preserve observable topic details in a simulated summary response."""
    prompt = json.loads(raw)["messages"][-1]["content"]
    (n,) = set(re.findall(r"topic-(\d)", prompt))
    return {
        **_topics_record(int(n), ""),
        "body": " ".join(re.findall(r"detail-[\w-]+", prompt)),
    }


def legacy_topics_spec() -> MemorySpec:
    """Declare the legacy API explicitly for existing join-map rewrite tests."""
    aggregate = ClaudeMemory.topics.expr.inputs[0]
    group = aggregate.inputs[0].inputs[0]
    topics = Relation(group.inputs[0]).sem_groupby(
        membership=None, input_cols=group.params["input_cols"],
        instruction=group.params["instruction"],
    ).sem_agg(
        input_cols=aggregate.params["input_cols"],
        output_cols={column.name: column.description for column in aggregate.params["output_cols"]},
        instruction=aggregate.params["instruction"],
    ).select(["name", "description", "type", "body"])
    return MemorySpec(ClaudeMemory.log, {"topics": MemoryView("topics", topics.expr)}, {})


def topics_case() -> tuple:
    """Return the legacy join-map update query, its tables and simulated answers."""
    from agent_memory.planner.differential_policy import PolicyDifferentiator

    plan = PolicyDifferentiator().differentiate(legacy_topics_spec())
    q = next(
        n.maintenance_query for n in plan.nodes.values() if n.query.op == "sem_agg"
    )
    assert q is not None and q.op == "let"
    old = [_topics_record(1, "old1"), _topics_record(2, "old2")]
    fresh = [
        topics_candidate(1, "a"),
        topics_candidate(1, "b", "-alt"),
        topics_candidate(3, "c"),
        topics_candidate(3, "d", "-alt"),
        topics_candidate(3, "e"),
    ]
    answers = {
        "keep_row": lambda s: s.count("topic-3") == 2,
        "is_match": lambda s: len(set(re.findall(r"topic-(\d)", s))) == 1,
        **{c: lambda s, c=c: topics_summary(s)[c] for c in old[0]},
    }
    return q, old, fresh, answers
