"""Compile once with offline native search, then use ordinary memory execution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pandas as pd
import pytest

import agent_memory as am
from adapter_support import build_docetl_adapter, canned_model
from agent_memory.adapters import DocetlAdapter, LotusAdapter
from agent_memory.adapters.docetl.compiled import (
    MOAR,
    CompilationQuery,
    CompiledDocetlAdapter,
    compilation_queries,
)
from agent_memory.adapters.docetl.moar_evaluation import EvaluationSample, SampleEvaluation
from agent_memory.adapters.lotus.context import LotusExecutionConfig
from agent_memory.compilation import compile_policy
from agent_memory.planner.rules import DifferentialRules
from agent_memory.policy.logical import QueryExpr
from agent_memory.runtime.queries import bind_materialized_columns, query_output_columns
from agent_memory.storage import Schema, StatementSet, StorageDeployment, TableDescriptor
from moar_test_support import offline, reply  # noqa: F401 - reuse offline fixture
from adapter_support import topk_backend as topk_backend  # noqa: F401 - offline ranking fixture

AdaptedDSLRunner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner


class MapMemory(am.Memory):
    """One semantic operation with no maintenance rewrite."""

    log = am.Log({"key": "Group key", "value": "Value"})
    mapped = log.sem_map(
        input_cols=["value"], instruction="Map {value}", output_cols=["summary"]
    )


class FilterMapMemory(am.Memory):
    """A public filter/map composition with duplicate input occurrences."""

    log = am.Log({"text": "text"})
    mapped = log.sem_filter(instruction="Keep {text}?").sem_map(
        input_cols=["text"], instruction="Summarize {text}", output_cols=["summary"]
    )


def test_prepared_filter_map_append_restore_and_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_memory.runtime.executor import PolicyExecutor

    logical = FilterMapMemory.differentiate_policy()
    with canned_model("KEEP", map_answers={"summary": "kept"}) as endpoint:
        direct = PolicyExecutor(logical, adapter=build_docetl_adapter(endpoint.base_url))
        adapter = build_docetl_adapter(endpoint.base_url)
        plans = {
            task.query: adapter.export_pipeline(task.query)
            for task in compilation_queries(logical)
        }
        compiled = CompiledDocetlAdapter(logical, adapter, plans, [])
        monkeypatch.setattr(adapter, "execute", Mock(side_effect=AssertionError("prepared query must not fall back")))
        prepared = PolicyExecutor(logical, adapter=compiled)
        for texts, calls in [(["KEEP a", "no", "KEEP a"], 5), (["no"], 1), (["KEEP b"], 2)]:
            batch = pd.DataFrame({"text": texts}, index=[7] * len(texts))
            start = len(endpoint.requests)
            direct.apply_delta(batch)
            expected_requests = endpoint.requests[start:]
            prepared.apply_delta(batch)
            assert len(expected_requests) == calls
            assert endpoint.requests[start + calls:] == expected_requests
            expected, actual = direct.snapshot_state(), prepared.snapshot_state()
            for node_id, frame in expected["node_state"].items():
                pd.testing.assert_frame_equal(frame, actual["node_state"][node_id])
            for node_id, cache in expected["semantic_output_cache"].items():
                observed = actual["semantic_output_cache"][node_id]
                assert list(cache) == list(observed)
                for occurrence, frame in cache.items():
                    pd.testing.assert_frame_equal(frame, observed[occurrence])
            prepared = PolicyExecutor(logical, adapter=compiled)
            prepared.restore_state(pickle.loads(pickle.dumps(actual)))
        assert prepared.read_view("mapped")["text"].tolist() == ["KEEP a", "KEEP a", "KEEP b"]
        endpoint.refuse()
        with pytest.raises((ValueError, RuntimeError)):
            prepared.apply_delta(pd.DataFrame({"text": ["KEEP bad"]}))
        assert prepared.source_row_count == 5
        pd.testing.assert_frame_equal(prepared.read_view("mapped"), direct.read_view("mapped"))


class MinimumMemory(am.Memory):
    """Replacing a minimum must retract its previously mapped output."""

    log = am.Log({"key": "Group key", "value": "Value"})
    mapped = log.group_by("key").min(column="value", output_col="value").sem_map(
        input_cols=["value"], instruction="Map {value}", output_cols=["summary"]
    )


def _map_task(policy: type[am.Memory]) -> CompilationQuery:
    return next(t for t in compilation_queries(policy.differentiate_policy())
                if t.query.op == "sem_map")


def _options(tmp_path: Path, evaluation: Any) -> MOAR:
    return MOAR(
        planning_model="offline-planner",
        models=["openai/canned-model", "openai/canned-alternative"],
        evaluation=evaluation,
        output_dir=tmp_path / "compile",
        max_iterations=1,
        initialize_models=False,
        strategies=["change_model_cost"],
        goal="cost",
    )


@pytest.mark.parametrize("backend", ["docetl", "lotus"])
def test_no_optimization_returns_original_adapter_without_configuring(backend: str) -> None:
    config = LotusExecutionConfig(
        lm_enable_cache=True, lm_model_kwargs={"temperature": 0.2},
        sem_map_model_kwargs={"max_tokens": 64},
    )
    adapter = (LotusAdapter(model="openai/canned-model", config=config)
               if backend == "lotus" else DocetlAdapter(model="openai/canned-model"))
    before = deepcopy(adapter.config)
    with (
        patch("agent_memory.adapters.docetl.compiled.AdaptedSearch",
              side_effect=AssertionError("no optimizer requested")) as search,
        patch("agent_memory.adapters.lotus.context.LotusExecutionContext.configure",
              side_effect=AssertionError("compile must not initialize LOTUS")) as configure,
        patch("docetl.runner.DSLRunner",
              side_effect=AssertionError("compile must not initialize DocETL")) as runner,
    ):
        assert am.compile(MapMemory, adapter=adapter) is adapter
        assert am.compile(MapMemory, adapter=adapter, optimization=None) is adapter
    assert adapter.config == before
    if backend == "lotus":
        assert adapter.config is config
    search.assert_not_called()
    configure.assert_not_called()
    runner.assert_not_called()


def test_moar_rejects_lotus_explicitly_before_evaluation(tmp_path: Path) -> None:
    adapter = LotusAdapter(model="openai/canned-model")
    evaluation = Mock(side_effect=AssertionError("unsupported backend must not evaluate"))
    with patch("agent_memory.adapters.docetl.compiled.AdaptedSearch",
               side_effect=AssertionError("unsupported backend must not search")) as search:
        with pytest.raises(TypeError, match="MOAR compilation requires a DocetlAdapter"):
            am.compile(MapMemory, adapter=adapter, optimization=_options(tmp_path, evaluation))
    evaluation.assert_not_called()
    search.assert_not_called()
    assert not (tmp_path / "compile").exists()


@pytest.mark.parametrize("stored", [False, True])
def test_compile_and_memory_share_explicit_rules_and_columns(stored: bool) -> None:
    class Summary(am.Memory):
        log = am.Log({"message": "Text"})
        summary = log.sem_agg(input_cols=["message"], instruction="Summarize")

    storage = None
    if stored:
        target = (TableDescriptor.for_connector("recording")
                  .schema(Schema.new_builder().column("message", "STRING").build()).build())
        storage = StorageDeployment(
            connector=Mock(), namespace="compile-rules",
            statements=StatementSet().add_insert(target, Summary.summary),
        )
    default = Summary.differentiate_policy()
    rules = DifferentialRules(sem_agg_rule="agg-fallback")
    adapter = LotusAdapter()
    with patch("agent_memory.compilation.compile_policy", wraps=compile_policy) as compile_logical:
        assert am.compile(Summary, adapter=adapter, storage=storage, rules=rules) is adapter
        memory = Summary(adapter=adapter, storage=storage, rules=rules)
    assert compile_logical.call_count == 2
    assert all(call.kwargs["rules"] is rules for call in compile_logical.call_args_list)
    logical = compile_policy(Summary, storage, rules=rules)
    assert memory._runtime.policy.fingerprint == logical.fingerprint
    assert logical.fingerprint != default.fingerprint
    assert Summary.differentiate_policy() is default
    assert bool(logical.sink_outputs) is stored
    assert query_output_columns(Summary.summary.expr, logical) == ["message"]
    leaf = QueryExpr("materialized_view", params={"name": "summary"})
    assert bind_materialized_columns(leaf, logical).params["columns"] == ("message",)
    assert memory._runtime._query_output_columns(leaf) == ["message"]
    # A prepared backend still rejects construction with a different rule plan.
    prepared = CompiledDocetlAdapter(logical, DocetlAdapter(), {}, [])
    with pytest.raises(ValueError, match="policy"):
        Summary(adapter=prepared, storage=storage)
    Summary(adapter=prepared, storage=storage, rules=rules)


def test_query_binding_uses_compiled_inferred_columns() -> None:
    class Summary(am.Memory):
        log = am.Log({"message": "Text"})
        summary = log.sem_agg(instruction="Summarize")

    rules = DifferentialRules(sem_agg_rule="agg-fallback")
    logical = compile_policy(Summary, rules=rules)
    leaf = QueryExpr("materialized_view", params={"name": "summary"})
    assert query_output_columns(Summary.summary.expr, logical) == ["message"]
    assert bind_materialized_columns(leaf, logical).params["columns"] == ("message",)
    memory = Summary(adapter=LotusAdapter(), rules=rules)
    assert memory._runtime._query_output_columns(leaf) == ["message"]


@pytest.mark.parametrize("policy", [MapMemory, MinimumMemory])
@pytest.mark.parametrize("bound", [False, True])
def test_native_search_selected_model_is_reused_by_add_and_restore(
    tmp_path: Path, policy: type[am.Memory], bound: bool,
) -> None:
    task = _map_task(policy)
    scored: list[float] = []

    def score(sample: EvaluationSample, rows: list[dict[str, Any]]) -> dict[str, float]:
        assert len(rows) == 1 and rows[0]["value"] == 5
        value = float(rows[0]["summary"] == sample.evidence["answer"])
        scored.append(value)
        return {"exact": value}

    def answer(raw: str) -> str:
        return "selected" if json.loads(raw)["model"] == "canned-alternative" else "baseline"

    with canned_model(map_answers={"summary": answer}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        if bound:
            adapter = DocetlAdapter(model=adapter.model, config=replace(adapter.config, model_deployments=[{
                "model_name": "openai/canned-alternative",
                "litellm_params": {"model": "openai/canned-alternative", "api_base": endpoint.base_url,
                                   "api_key": "os.environ/OPENAI_API_KEY"},
                "model_info": {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0,
                               "max_input_tokens": 32768, "max_output_tokens": 1024},
            }]))
        original_config = deepcopy(adapter.config)
        original_policy = policy.differentiate_policy().fingerprint
        exported = adapter.export_pipeline(task.query)
        target, = (op["name"] for op in exported["operations"] if op["type"] == "map")
        samples = [EvaluationSample(
            "one-row", {name: [{"key": "a", "value": 5}] for name in exported["datasets"]},
            {"answer": "selected"},
        )]
        original_samples = deepcopy(samples)
        evaluation = SampleEvaluation(samples, score, "exact")
        options = _options(tmp_path, lambda t: evaluation if t.query == task.query else None)
        original_options = deepcopy(options.search_options)
        choose = Mock(return_value=reply({"directive": "change model cost", "operators": [target]}))
        with (
            patch("docetl.moar.MOARSearch.litellm", SimpleNamespace(completion=choose)),
            patch("docetl.reasoning_optimizer.directives.change_model_cost.completion",
                  return_value=reply({"model": "openai/canned-alternative"})) as propose,
        ):
            compiled = am.compile(policy, adapter=adapter, optimization=options)
            assert isinstance(compiled, CompiledDocetlAdapter)
            assert scored == [0.0, 1.0]
            choose.assert_called_once()
            propose.assert_called_once()
            assert [r["model"] for r in endpoint.requests] == ["canned-model", "canned-alternative"]
            assert sum(r["status"] == "prepared" for r in compiled.compilation_report) == 1
            assert adapter.config == original_config
            assert policy.differentiate_policy().fingerprint == original_policy
            assert samples == original_samples and evaluation.samples == tuple(original_samples)
            assert options.search_options == original_options

            choose.side_effect = propose.side_effect = AssertionError("runtime must not propose plans")
            split = len(endpoint.requests)
            memory = policy(adapter=compiled)
            memory.add({"key": "a", "value": 5})
            memory.add({"key": "a", "value": 3})
            values = [5, 3] if policy is MapMemory else [3]
            assert memory._runtime._state["mapped"].to_dict("records") == [
                {"key": "a", "value": value, "summary": "selected"} for value in values
            ]
            snapshot = pickle.loads(pickle.dumps(memory._runtime.snapshot_state()))
            before_restore = len(endpoint.requests)
            restored_adapter = CompiledDocetlAdapter(
                policy.differentiate_policy(), build_docetl_adapter(endpoint.base_url, config=original_config),
                compiled._plans, compiled.compilation_report,
            )
            assert restored_adapter is not compiled
            assert restored_adapter.maintenance_execution_fingerprint == compiled.maintenance_execution_fingerprint
            restored = policy(adapter=restored_adapter)
            restored._runtime.restore_state(snapshot)
            pd.testing.assert_frame_equal(restored._runtime._state["mapped"], memory._runtime._state["mapped"])

            changed_plans = {query: deepcopy(plan) for query, plan in compiled._plans.items()}
            next(op for op in changed_plans[task.query]["operations"]
                 if op["name"] == target)["model"] = "openai/canned-model"
            incompatible = CompiledDocetlAdapter(
                policy.differentiate_policy(), build_docetl_adapter(endpoint.base_url), changed_plans, [],
            )
            assert incompatible.maintenance_execution_fingerprint != compiled.maintenance_execution_fingerprint
            with pytest.raises(ValueError, match="adapter execution fingerprint does not match"):
                policy(adapter=incompatible)._runtime.restore_state(snapshot)
            assert len(endpoint.requests) == before_restore
            restored.add({"key": "a", "value": 1})
            values = [5, 3, 1] if policy is MapMemory else [1]
            assert restored._runtime._state["mapped"].to_dict("records") == [
                {"key": "a", "value": value, "summary": "selected"} for value in values
            ]
            assert [r["model"] for r in endpoint.requests[split:]] == ["canned-alternative"] * 3
            choose.assert_called_once()
            propose.assert_called_once()
            assert scored == [0.0, 1.0]


@pytest.mark.parametrize("policy,expected_kinds", [
    (am.ClaudeMemory, {"initial", "retrieval"}),
    (am.Mem0Memory, {"initial", "maintenance", "retrieval", "window_update"}),
    (am.ZepMemory, {"initial", "maintenance", "retrieval", "window_update"}),
])
def test_builtin_query_inventory_reaches_evaluation_without_search(
    tmp_path: Path, policy: type[am.Memory], expected_kinds: set[str],
) -> None:
    logical = policy.differentiate_policy()
    seen: list[CompilationQuery] = []

    def skip(task: CompilationQuery) -> None:
        seen.append(task)

    with patch("agent_memory.adapters.docetl.compiled.AdaptedSearch",
               side_effect=AssertionError("unselected query must not search")) as search:
        compiled = am.compile(policy, adapter=DocetlAdapter(model="openai/canned-model"),
                              optimization=_options(tmp_path, skip))
    search.assert_not_called()
    assert {t.kind for t in seen} == expected_kinds
    assert len({t.query for t in seen}) == len(seen)
    queries = {t.query for t in seen}
    for node in logical.nodes.values():
        if node.execution_kind == "source":
            continue
        initial = bind_materialized_columns(node.query, logical)
        if node.execution_kind in {
            "process_window", "over_window", "semantic_over_window",
            "algebraic_state", "semantic_binary_state",
        }:
            assert initial not in queries
        else:
            assert initial in queries
        if node.maintenance_query is not None:
            assert bind_materialized_columns(node.maintenance_query, logical) in queries
    assert compiled.compilation_report == [
        {"node_id": t.node_id, "kind": t.kind, "status": "not_selected"} for t in seen
    ]
    assert not (tmp_path / "compile").exists()


def test_process_window_inventory_includes_body() -> None:
    class WindowMemory(am.Memory):
        log = am.Log({"value": "Value"})
        mapped = log.count_window(size=2).process_window(
            lambda window: window.sem_map(
                input_cols=["value"], instruction="Map {value}", output_cols=["summary"]
            )
        )

    logical = WindowMemory.differentiate_policy()
    parent = logical.nodes[logical.view_outputs["mapped"]]
    body, = compilation_queries(logical)
    assert body.kind == "window_body"
    assert body.node_id == parent.node_id
    assert body.query == parent.query.inputs[1]
    assert body.query.op == "sem_map"


def test_query_inventory_matches_actual_window_and_aggregate_calls() -> None:
    class DispatchMemory(am.Memory):
        log = am.Log({"value": "Value"})
        blocks = log.count_window(size=2, slide=2).process_window(
            lambda window: window.assign(y=1)
        )
        history = log.over(rows=(-1, -1)).array_agg(
            columns=["value"], output_col="previous"
        )
        total = log.count(output_col="count")

    logical = DispatchMemory.differentiate_policy()
    tasks = compilation_queries(logical)
    adapter = Mock(wraps=DocetlAdapter(model="openai/canned-model"))
    memory = DispatchMemory(adapter=adapter)
    with patch("docetl.runner.DSLRunner", side_effect=AssertionError("no model needed")):
        for value in (1, 2, 3, 4):
            memory.add({"value": value})

    actual = {
        bind_materialized_columns(call.args[0], logical)
        for call in adapter.execute.call_args_list
    }
    assert {task.query for task in tasks} == actual
    assert {(task.kind, task.query.op) for task in tasks} == {
        ("window_body", "assign"),
        ("window_update", "array_agg"),
        ("maintenance", "aggregate_state_update"),
        ("initial", "aggregate_finalize"),
    }
    assert memory._runtime._state["blocks"]["value"].tolist() == [1, 2, 3, 4]
    assert memory._runtime._state["total"]["count"].tolist() == [4]


def test_no_selected_plans_restores_direct_adapter_snapshot(tmp_path: Path) -> None:
    class PlainMemory(am.Memory):
        log = am.Log({"value": "Value"})
        rows = log.assign(y=1)

    adapter = DocetlAdapter(model="openai/canned-model")
    with (
        patch("agent_memory.adapters.docetl.compiled.AdaptedSearch",
              side_effect=AssertionError("unselected queries must not search")),
        patch("docetl.runner.DSLRunner", side_effect=AssertionError("no model needed")),
    ):
        original = PlainMemory(adapter=adapter)
        original.add({"value": 1})
        snapshot = pickle.loads(pickle.dumps(original._runtime.snapshot_state()))
        compiled = am.compile(
            PlainMemory, adapter=adapter,
            optimization=_options(tmp_path, lambda task: None),
        )
        assert compiled._plans == {}
        assert compiled.maintenance_execution_fingerprint == adapter.maintenance_execution_fingerprint
        restored = PlainMemory(adapter=compiled)
        restored._runtime.restore_state(snapshot)
        pd.testing.assert_frame_equal(restored._runtime._state["rows"], original._runtime._state["rows"])
        restored.add({"value": 2})
        assert restored._runtime._state["rows"].to_dict("records") == [
            {"value": 1, "y": 1}, {"value": 2, "y": 1},
        ]
        direct = PlainMemory(adapter=adapter)
        direct._runtime.restore_state(restored._runtime.snapshot_state())
        pd.testing.assert_frame_equal(direct._runtime._state["rows"], restored._runtime._state["rows"])
    assert not (tmp_path / "compile").exists()


@pytest.mark.parametrize("empty", [False, True])
def test_compiled_frame_preserves_metadata_and_exact_values(empty: bool) -> None:
    task = _map_task(MapMemory)
    source = pd.DataFrame({
        "key": pd.array([10**25, 10**25 + 1], dtype=object),
        "value": pd.array([2**53 + 1, pd.NA], dtype="Int64"),
    }, index=pd.Index([7, 7], name="occurrence"))
    source.attrs = {"lineage": {"batch": "original"}}
    if empty:
        source = source.iloc[:0].copy()
    original = source.copy(deep=True)
    with canned_model(map_answers={"summary": "mapped"}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        config = adapter.export_pipeline(task.query)
        inputs = {name: source for name in config["datasets"]}
        expected = adapter.execute(task.query, inputs)
        compiled = CompiledDocetlAdapter(MapMemory.differentiate_policy(), adapter,
                                         {task.query: config}, [])
        # Mutating the caller's exported plan must not change the captured plan.
        next(op for op in config["operations"] if op["type"] == "map")["model"] = "invalid/model"
        with patch.object(adapter, "execute", side_effect=AssertionError("selected plan fell back")):
            actual = compiled.execute(task.query, inputs)
        pd.testing.assert_frame_equal(actual, expected)
        pd.testing.assert_frame_equal(actual[["key", "value"]], original)
        assert actual.attrs == original.attrs
        pd.testing.assert_frame_equal(source, original)
        assert source.attrs == original.attrs
        assert len(endpoint.requests) == (0 if empty else 4)


def test_failed_baseline_evaluation_does_not_return_unoptimized_adapter(tmp_path: Path) -> None:
    task = _map_task(MapMemory)

    def reject(sample: EvaluationSample, rows: list[dict[str, Any]]) -> dict[str, float]:
        raise ValueError("invalid evaluation evidence")

    with canned_model(map_answers={"summary": "baseline"}) as endpoint:
        adapter = build_docetl_adapter(endpoint.base_url)
        original = deepcopy(adapter.config)
        config = adapter.export_pipeline(task.query)
        evaluation = SampleEvaluation([EvaluationSample(
            "bad-score", {name: [{"key": "a", "value": 5}] for name in config["datasets"]}, {},
        )], reject, "exact")
        with (
            patch.object(adapter, "execute", side_effect=AssertionError("must not fall back")) as fallback,
            patch("docetl.moar.MOARSearch.litellm.completion",
                  side_effect=AssertionError("failed baseline must not propose")) as proposal,
        ):
            with pytest.raises(RuntimeError, match="baseline evaluation failed"):
                am.compile(MapMemory, adapter=adapter,
                           optimization=_options(tmp_path, lambda t: evaluation if t.query == task.query else None))
        fallback.assert_not_called()
        proposal.assert_not_called()
        assert adapter.config == original
        assert len(endpoint.requests) == 1


def test_selected_execution_failure_propagates_without_fallback() -> None:
    task = _map_task(MapMemory)
    adapter = DocetlAdapter(model="openai/canned-model")
    config = adapter.export_pipeline(task.query)
    compiled = CompiledDocetlAdapter(MapMemory.differentiate_policy(), adapter,
                                     {task.query: config}, [])
    inputs = {name: pd.DataFrame([{"key": "a", "value": 5}]) for name in config["datasets"]}
    with (
        patch.object(AdaptedDSLRunner, "run", side_effect=RuntimeError("selected plan failed")) as run,
        patch.object(adapter, "execute", side_effect=AssertionError("must not fall back")) as fallback,
    ):
        with pytest.raises(RuntimeError, match="selected plan failed"):
            compiled.execute(task.query, inputs)
    run.assert_called_once()
    fallback.assert_not_called()


def test_native_retrieval_search_binds_sample_and_runtime_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, topk_backend: tuple,  # noqa: F811
) -> None:
    from docetl.operations.utils.llm import LLMResult
    from litellm import EmbeddingResponse, ModelResponse

    adapter, provider = topk_backend
    task, = (t for t in compilation_queries(am.ClaudeMemory.differentiate_policy())
             if t.kind == "retrieval")
    config = adapter.export_pipeline(task.query)
    target, = (op["name"] for op in config["operations"] if op["type"] == "am_topk")
    rows = [
        {"name": name, "description": "desc", "type": "user", "body": f"private-{i}"}
        for i, name in enumerate("abcdef")
    ]
    expected = [rows[i] for i in (2, 3, 0, 1, 4)]
    training = ("compile-only-alpha", "compile-only-beta")
    scored: list[str] = []
    requests: list[tuple[str, list]] = []

    def embedding(*, model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        result = provider.gen_embedding(model=model, input=input, **kwargs)
        response = EmbeddingResponse(
            model=model, data=result["data"], usage={"prompt_tokens": 10, "total_tokens": 10},
        )
        response._completion_cost = 0.125
        return response

    def capture(api: Any, model: str, op: str, messages: list, schema: dict, **kwargs: Any) -> LLMResult:
        requests.append((model, deepcopy(messages)))
        provider.messages.append(messages[0]["content"])
        response = ModelResponse(
            model=model,
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            choices=[{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "offline-ranking", "type": "function", "function": {
                    "name": "send_output", "arguments": json.dumps({"top_picks": provider.picks}),
                }}],
            }}],
        )
        response._completion_cost = 0.5
        api._track_token_usage(model, response)
        return LLMResult(response=response, total_cost=0.5, validated=True)

    monkeypatch.setattr("docetl.operations.utils.api.embedding", embedding)
    monkeypatch.setattr(type(adapter._context.handle.api), "call_llm", capture)

    def score(sample: EvaluationSample, actual: list[dict[str, Any]]) -> dict[str, float]:
        assert actual == expected
        question = sample.parameters["query"]
        assert question in provider.messages[-1]
        scored.append(question)
        return {"exact": 1.0}

    evaluation = SampleEvaluation([
        EvaluationSample(text, {"topics": rows}, {}, parameters={"query": text})
        for text in training
    ], score, "exact")
    options = MOAR(
        planning_model="offline-planner",
        models=[adapter.model, "openai/canned-alternative"],
        evaluation=lambda t: evaluation if t.query == task.query else None,
        select=lambda search: search.completed_candidates[-1][0],
        output_dir=tmp_path / "retrieval-compile", max_iterations=1,
        embedding_models=["text-embedding-3-small"],
        initialize_models=False, strategies=["change_model_cost"], goal="cost",
    )
    with (
        patch("docetl.moar.MOARSearch.litellm.completion",
              return_value=reply({"directive": "change model cost", "operators": [target]})) as choose,
        patch("docetl.reasoning_optimizer.directives.change_model_cost.completion",
              return_value=reply({"model": "openai/canned-alternative"})) as propose,
    ):
        compiled = am.compile(am.ClaudeMemory, adapter=adapter, optimization=options)
        assert scored == list(training) * 2
        assert {model for model, _ in requests} == {adapter.model, "openai/canned-alternative"}
        audits = list((tmp_path / "retrieval-compile").rglob("*.cost.json"))
        assert audits
        for path in audits:
            audit = json.loads(path.read_text())
            assert audit["execution_succeeded"] and audit["cost_complete"]
            assert audit["error"] is None
            assert audit["known_cost_usd"] == pytest.approx(audit["reported_total_usd"])
            assert audit["calls"] and all(call["usage"]["prompt_tokens"] > 0 for call in audit["calls"])
        choose.assert_called_once()
        propose.assert_called_once()
        choose.side_effect = propose.side_effect = AssertionError("query must not propose plans")
        memory = am.ClaudeMemory(adapter=compiled)
        memory._runtime._state = {"topics": pd.DataFrame(rows)}
        with (
            patch("agent_memory.adapters.docetl.compiled.AdaptedSearch",
                  side_effect=AssertionError("query must not start search")) as search,
            patch.object(compiled._adapter, "execute",
                         side_effect=AssertionError("query must use the compiled plan")) as fallback,
        ):
            for text in ("runtime-only-gamma", "runtime-only-delta"):
                provider.cache.clear()
                provider.embeddings.clear()
                split = len(requests)
                assert memory.query(text).to_dict("records") == expected
                current = requests[split:]
                assert current and {model for model, _ in current} == {"openai/canned-alternative"}
                assert all(text in json.dumps(messages) for _, messages in current)
                assert all(question not in json.dumps(current) for question in training)
                assert [text] in provider.embeddings
            search.assert_not_called()
            fallback.assert_not_called()
        choose.assert_called_once()
        propose.assert_called_once()
        assert scored == list(training) * 2
