"""Run native MOAR search over checked, exported AM dependency graphs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy, deepcopy
from contextlib import nullcontext
import math
import json
import yaml
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from docetl.moar.MOARSearch import MOARSearch
from docetl.moar.Node import Node
from docetl.moar.search_utils import write_pipeline_yaml
from docetl.reasoning_optimizer.directives import (
    ChangeModelCostDirective,
    ChainingDirective,
    GleaningDirective,
    HierarchicalReduceDirective,
    ReduceChainingDirective,
    ReduceGleaningDirective,
    ClarifyInstructionsDirective,
    DocCompressionDirective,
    DocSummarizationDirective,
    IsolatingSubtasksDirective,
    TakeHeadTailDirective,
    CascadeFilteringDirective,
    OperatorFusionDirective,
    MapReduceFusionDirective,
    DocumentChunkingDirective,
    DocumentChunkingTopKDirective,
    ChunkHeaderSummaryDirective,
    DeterministicDocCompressionDirective,
    SwapWithCodeDirective,
)

from .moar import AdaptedCandidate
from am_docetl_runner.providers import planning_route
from .moar_calls import planning_calls, validate_parameters
from .moar_graph import CandidateGraph
from .moar_directives import (
    ACTIVE_EXPANSION,
    Expansion,
    adapted_directive,
    adapted_gleaning,
    target_input,
    configured_directive,
    needs_sample,
    trace_candidate,
    ModelSelection,
    execution_models,
)
from .pricing import register_prices
from .relational import _json_default
from .moar_evaluation import SampleEvaluation
from .moar_resources import check_selection
from .moar_scopes import body_at, graphs, local_targets, operation_index, scoped_node, target_name
from .moar_rewrites import (
    ArbitraryGraphRewrite, CategorizedMap, GraphProposal, MapResolveReduce,
    graph_samples, resolve_fields,
)

if TYPE_CHECKING:
    from .moar_budget import RequestBudget


# Only strategies with a checked graph boundary and no single-file sample dependency.
P1_STRATEGIES = {
    "change_model_cost": (
        ModelSelection,
        {"map", "filter", "reduce", "resolve", "equijoin", "topk", "extract", "parallel_map"},
    ),
    "gleaning": (GleaningDirective, {"map", "filter"}),
    "reduce_gleaning": (ReduceGleaningDirective, {"reduce"}),
    "chaining": (ChainingDirective, {"map"}),
    "reduce_chaining": (ReduceChainingDirective, {"reduce"}),
    "hierarchical_reduce": (HierarchicalReduceDirective, {"reduce"}),
}

P2_STRATEGIES = {
    "clarify_instructions": (ClarifyInstructionsDirective, {"map", "filter", "reduce"}),
    "doc_compression": (DocCompressionDirective, {"map", "filter", "reduce"}),
    "doc_summarization": (DocSummarizationDirective, {"map", "filter", "reduce"}),
    "isolating_subtasks": (IsolatingSubtasksDirective, {"map"}),
    "take_head_tail": (TakeHeadTailDirective, {"map", "filter", "reduce"}),
    "cascade_filtering": (CascadeFilteringDirective, {"filter"}),
    "operator_fusion": (OperatorFusionDirective, {"map", "filter"}),
    "map_reduce_fusion": (MapReduceFusionDirective, {"map"}),
}
P3_STRATEGIES = {
    "deterministic_doc_compression": (DeterministicDocCompressionDirective, {"map", "filter", "reduce"}),
    "swap_with_code": (SwapWithCodeDirective, {"reduce"}),
    "doc_chunking": (DocumentChunkingDirective, {"map"}),
    "doc_chunking_topk": (DocumentChunkingTopKDirective, {"map", "filter"}),
    "chunk_header_summary": (ChunkHeaderSummaryDirective, {"split"}),
    "map_to_map_resolve_reduce": (MapResolveReduce, {"map"}),
    "map_resolve_to_map_with_categories": (CategorizedMap, {"map"}),
    "arbitrary_rewrite": (ArbitraryGraphRewrite, set()),
}
STRATEGIES = P1_STRATEGIES | P2_STRATEGIES | P3_STRATEGIES
_PAIRS = {"operator_fusion", "map_reduce_fusion", "chunk_header_summary",
          "map_to_map_resolve_reduce", "map_resolve_to_map_with_categories"}


class _NoSearchWork(RuntimeError):
    """Another worker consumed the remaining action before selection acquired the lock."""


class AdaptedSearch(MOARSearch):
    """Reuse MOAR selection and proposals, with explicit candidate graph boundaries.

    Dataset bindings belong to the supplied pipeline. ``sample`` is context for
    the planning model, not an instruction to replace the first dataset. The
    evaluator receives each candidate's complete result file. Construction does
    not execute a model; ``search`` evaluates the baseline and then candidates.
    """

    def __init__(
        self,
        path: str,
        *,
        models: Sequence[str],
        planning_model: str,
        sample: list | dict,
        evaluate: Callable[[str], dict[str, float]] | None = None,
        metric: str,
        output_dir: str,
        strategies: Sequence[str] = tuple(P1_STRATEGIES),
        max_iterations: int = 20,
        max_concurrent_agents: int = 1,
        max_threads: int | None = None,
        goal: str = "auto",
        prefilter_model: str | None = None,
        evaluation: SampleEvaluation | None = None,
        budget: RequestBudget | None = None,
        planning_kwargs: dict[str, Any] | None = None,
        embedding_models: Sequence[str] = (),
        initialize_models: bool = True,
        model_deployments: list[dict] | None = None,
    ) -> None:
        if not strategies or len(set(strategies)) != len(strategies):
            raise ValueError("expected distinct, nonempty strategies")
        unknown = set(strategies) - STRATEGIES.keys()
        if unknown:
            raise ValueError(f"strategies not yet connected: {sorted(unknown)}")
        if goal not in {"auto", "acc", "cost"}:
            raise ValueError("goal must be auto, acc or cost")
        if any(
            type(n) is not int or n < 1 for n in (max_iterations, max_concurrent_agents)
        ):
            raise ValueError("search limits must be positive integers")
        if not metric or any(not isinstance(m, str) or not m for m in models):
            raise ValueError("expected a metric name and nonempty model names")
        if set(strategies) & {"change_model_cost", "gleaning", "reduce_gleaning"} and not models:
            raise ValueError("model selection and gleaning require allowed models")
        if "cascade_filtering" in strategies and (
            not prefilter_model or prefilter_model not in models
        ):
            raise ValueError(
                "cascade_filtering requires prefilter_model from allowed models"
            )
        self.prefilter_model = prefilter_model
        if any(not isinstance(m, str) or not m for m in embedding_models):
            raise ValueError("embedding_models must contain nonempty model names")
        self.embedding_models = tuple(dict.fromkeys(embedding_models))
        with open(path) as stream:
            deployments = yaml.safe_load(stream).get("embedding_model_list", [])
        if deployments:
            from am_docetl_runner.embeddings import EmbeddingResources

            resources = EmbeddingResources(deployments)
            if self.embedding_models and set(self.embedding_models) != set(resources.models):
                raise ValueError("embedding choices differ from pipeline deployments")
            self.embedding_models = resources.models
            if budget is not None and (
                budget.embedding_resources is None
                or budget.embedding_resources.deployments != resources.deployments
            ):
                raise ValueError("embedding execution and budget must use the same deployments")
        if evaluation is not None and evaluation.metric != metric:
            raise ValueError("sample evaluator metric differs from search metric")
        self.evaluation = evaluation
        self.budget = budget
        self.planning_kwargs = deepcopy(planning_kwargs or {})
        self.planning_resources = None
        if model_deployments:
            from am_docetl_runner.completions import CompletionResources

            self.planning_resources = CompletionResources(model_deployments)
            if budget is not None and (
                budget.completion_resources is None
                or budget.completion_resources.deployments != self.planning_resources.deployments
            ):
                raise ValueError("planning execution and budget must use the same deployments")
        bound_planner = self.planning_resources is not None and planning_model in self.planning_resources.models
        validate_parameters(self.planning_resources.model(planning_model) if self.planning_resources is not None and bound_planner else planning_model,
                            self.planning_kwargs)
        if evaluate is None and evaluation is None:
            raise ValueError("search requires an evaluator")
        self._evaluate_file = evaluate
        self._capture_inputs = bool(set(strategies) & (P2_STRATEGIES.keys() | P3_STRATEGIES.keys()))
        self.goal = goal
        self.failures: list[dict[str, str]] = []
        self.completed_candidates: list[tuple[AdaptedCandidate, float]] = []
        self.execution_cost = 0.0
        self.execution_cost_complete = True
        self.proposal_cost = 0.0
        self._attempts = 0
        self._active_iterations = 0
        self._started = False
        self.initialize_models = initialize_models
        self._output_dir = Path(output_dir)
        self.available_models = list(dict.fromkeys(models))
        actions = [
            ArbitraryGraphRewrite() if name == "arbitrary_rewrite" else
            adapted_directive(STRATEGIES[name][0], self.embedding_models)
            if name in P2_STRATEGIES or name in P3_STRATEGIES
            else adapted_gleaning(STRATEGIES[name][0], self.available_models)
            if name in {"gleaning", "reduce_gleaning"}
            else STRATEGIES[name][0]()
            for name in strategies
        ]
        actions = {configured_directive(action) for action in actions}
        self._kinds = {
            STRATEGIES[name][0]().name: STRATEGIES[name][1] for name in strategies
        }
        register_prices()
        self._output_dir.mkdir(parents=True, exist_ok=True)
        # Defer native trials until search, inside the caller's budget context.
        super().__init__(
            path,
            actions,
            json.loads(json.dumps(sample, default=_json_default)),
            "AM",
            self.available_models,
            self._score_file,
            model=planning_model if bound_planner else planning_route(planning_model),
            output_dir=output_dir,
            custom_metric_key=metric,
            max_iterations=max_iterations,
            max_threads=max_threads,
            max_concurrent_agents=max_concurrent_agents,
            candidate_factory=self._candidate,
            initialize_models=False,
        )
        if not self.root.result_path:
            raise ValueError("search requires a pipeline output path")
        self.available_models = list(dict.fromkeys(models))
        for action in self.available_actions:
            if isinstance(action, ChangeModelCostDirective):
                action.allowed_model_list = self.available_models

    def _score_file(self, path: str) -> dict[str, float]:
        if self._evaluate_file is None:
            raise RuntimeError("multi-sample evaluation cannot score one result file")
        return self._evaluate_file(path)

    def _candidate(self, *args: Any, **kwargs: Any) -> AdaptedCandidate:
        kwargs.setdefault("console", self.console)
        node = AdaptedCandidate(*args, **kwargs)
        graph = CandidateGraph(node.parsed_yaml)
        graph.executable()
        node.parsed_yaml = graph.optimizer_config
        node.op_dict = {name: op for name, (_, op) in operation_index(node.parsed_yaml).items()}
        node.capture_inputs = self._capture_inputs
        node.embedding_models = self.embedding_models
        node.operation_inputs = {}
        node.sample_operation_inputs = {}
        return node

    def _pairs(self, node: Node, directive: str) -> list[tuple[str, str]]:
        return [
            (target_name(scope, a), target_name(scope, b))
            for scope, _ in graphs(node.parsed_yaml)
            for a, b in self._local_pairs(scoped_node(node, scope), directive)
        ]

    def _local_pairs(self, node: Node, directive: str) -> list[tuple[str, str]]:
        pairs = CandidateGraph(node.parsed_yaml).linear_pairs(
            include_shared=directive == "map_to_map_resolve_reduce"
        )
        if directive in {"map_to_map_resolve_reduce", "map_resolve_to_map_with_categories"}:
            second = "reduce" if directive == "map_to_map_resolve_reduce" else "resolve"
            return [(a, b) for a, b in pairs
                    if (node.op_dict[a]["type"], node.op_dict[b]["type"]) == ("map", second)
                    and (second == "resolve" or resolve_fields(node.parsed_yaml, a, b))]
        if directive == "chunk_header_summary":
            return [(a, b) for a, b in pairs if (node.op_dict[a]["type"], node.op_dict[b]["type"]) == ("split", "gather")]
        if directive == "map_reduce_fusion":
            return [
                (a, b)
                for a, b in pairs
                if (node.op_dict[a]["type"], node.op_dict[b]["type"])
                == ("map", "reduce")
            ]
        return [
            (a, b)
            for a, b in pairs
            if node.op_dict[a]["type"] in {"map", "filter"}
            and node.op_dict[b]["type"] in {"map", "filter"}
        ]

    def _check_targets(self, node: Node, directive: str, targets: list[str]) -> None:
        if not targets or any(t not in node.op_dict for t in targets):
            raise ValueError("unknown rewrite target")
        local, scope, names = local_targets(node, targets)
        if scope:
            return self._check_targets(local, directive, names)
        if directive == "arbitrary_rewrite":
            return  # Native search names an anchor; this directive edits the whole graph.
        if directive in {"doc_compression", "doc_summarization", "take_head_tail", "deterministic_doc_compression"}:
            if len(set(targets)) != len(targets) or not all(
                self._applicable(node.op_dict[target], directive, node.parsed_yaml.get("default_model")) for target in targets
            ):
                raise ValueError("directive is not applicable to these targets")
            return
        if directive in _PAIRS:
            if tuple(targets) not in self._pairs(node, directive):
                raise ValueError("strategy requires an eligible adjacent target pair")
        elif len(targets) != 1 or not self._applicable(
            node.op_dict[targets[0]], directive, node.parsed_yaml.get("default_model")
        ):
            raise ValueError("directive is not applicable to this target")

    def _expansion_prompt(
        self, node: Node, action_options: list, goal: str
    ) -> tuple[str, str]:
        context = ACTIVE_EXPANSION.get()
        if context is not None:
            context.trace["options"] = list(action_options)
        prompt, condensed = super()._expansion_prompt(node, action_options, goal)
        nested = {name: op for name, op in node.op_dict.items()
                  if name not in {op["name"] for op in node.parsed_yaml["operations"]}}
        if nested:
            note = "\nNested query-body targets (rewrite the body, evaluate the full query): " + json.dumps(nested)
            prompt += note
            condensed += note
        pairs = {d: self._pairs(node, d) for _, d in action_options if d in _PAIRS}
        if pairs:
            note = f"\nFor two-target strategies choose exactly one ordered target pair from: {pairs}"
            prompt += note
            condensed += note
        return prompt, condensed

    def _applicable(self, op: dict, directive: str, default_model: str | None) -> bool:
        if directive == "arbitrary_rewrite":
            return True
        if op["type"] not in self._kinds.get(directive, set()):
            return False
        if isinstance(self.directive_name_to_obj.get(directive), ChangeModelCostDirective):
            if op["type"] == "topk" and op.get("method") != "llm_compare":
                return False
            current = execution_models(op, default_model)
            return any(current != {model} for model in self.available_models)
        if directive in {"gleaning", "reduce_gleaning"}:
            return not (op.get("agent") or op.get("gleaning"))
        return True

    def _build_action_options(
        self, node: Node, optimize_goal: str
    ) -> list[tuple[str, str]]:
        options = super()._build_action_options(node, optimize_goal)
        defaults = {
            target_name(scope, op["name"]): body.get("default_model")
            for scope, body in graphs(node.parsed_yaml)
            for op in body["operations"]
        }
        options = [
            (name, action)
            for name, action in options
            if self._applicable(
                node.op_dict[name], action,
                defaults[name],
            )
        ]
        available = []
        excluded = []
        for name, action in options:
            if action in P2_STRATEGIES or action in P3_STRATEGIES:
                if needs_sample(action):
                    try:
                        rows = graph_samples(node) if action == "arbitrary_rewrite" else target_input(node, name)
                        if not isinstance(rows, list) or not rows:
                            raise ValueError("strategy requires nonempty single-input samples")
                    except ValueError as exc:
                        excluded.append({"operator": name, "strategy": action,
                                         "reason": str(exc), "category": "sample_unavailable"})
                        continue
                if action in _PAIRS and not any(
                    a == name
                    and self.directive_name_to_obj[action]
                    not in node.used_actions.get(b, set())
                    for a, b in self._pairs(node, action)
                ):
                    excluded.append({"operator": name, "strategy": action,
                                     "reason": "no unused compatible adjacent pair",
                                     "category": "query_inapplicable"})
                    continue
            available.append((name, action))
        context = ACTIVE_EXPANSION.get()
        if context is not None:
            context.trace["excluded_options"] = excluded
            context.trace["embedding_models"] = list(self.embedding_models)
            if not self.embedding_models:
                context.trace["unavailable_resources"] = ["embedding models not configured"]
        options = available
        if not options:
            raise RuntimeError(
                "no supported, applicable unused actions for this candidate"
            )
        return options

    def is_fully_explored(self, node: Node) -> bool:
        if node is self.root and not self.initialize_models:
            # The upstream root is a virtual parent of eager model trials. Our
            # evaluated baseline instead needs the same widening rule as a plan.
            width = max(2, 1 + math.floor(math.sqrt(float(node.visits))))
            return len(node.children) >= width and all(
                child.visits > 0 for child in node.children
            )
        return super().is_fully_explored(node)

    def is_first_layer_node(self, node: Node) -> bool:
        return super().is_first_layer_node(node) if self.initialize_models else False

    def _can_expand(self, node: Node) -> bool:
        if node is self.root and self.initialize_models and self.available_models:
            return False  # Native initialization uses a virtual root above trials.
        if node.cost < 0:
            return False
        goals = ("acc", "cost") if self.goal == "auto" else (self.goal,)
        for goal in goals:
            try:
                self._build_action_options(node, goal)
            except RuntimeError:
                continue
            return True
        return False

    def _has_work(self, node: Node) -> bool:
        return self._can_expand(node) or any(self._has_work(c) for c in node.children)

    def select(self, node: Node) -> Node:
        """Skip exhausted branches, retaining native widening and UCB selection."""
        current = node
        while True:
            children = [c for c in current.children if self._has_work(c)]
            if self._can_expand(current) and (
                not children or not self.is_fully_explored(current)
            ):
                return current
            if not children:
                raise _NoSearchWork("no expandable candidates remain")
            # Native best_child has no eligibility argument. Give it a shallow
            # view, not a mutated tree; selection already holds tree_lock.
            eligible = copy(current)
            eligible.children = children
            current = eligible.best_child()

    def get_optimize_goal(self, node: Node) -> str:
        if self.goal != "auto":
            return self.goal
        goal = super().get_optimize_goal(node)
        try:
            if self._build_action_options(node, goal):
                return goal
        except RuntimeError:
            pass  # The other native objective may still have unused actions.
        return "cost" if goal == "acc" else "acc"

    @trace_candidate
    def instantiate_node(
        self,
        node: Node,
        new_ops_list: list[dict],
        directive_name: str,
        target_op_list: list[str],
        optimize_goal: str,
        message_condensed: list,
        custom_id: Any = None,
        is_multi_instance: bool = False,
    ) -> AdaptedCandidate:
        """Reconnect a native proposal without flattening or reloading its inputs."""
        self._check_targets(node, directive_name, target_op_list)
        graph = CandidateGraph(node.parsed_yaml)
        config = (new_ops_list.apply_to(graph) if isinstance(new_ops_list, GraphProposal)
                  else graph.replace(target_op_list, new_ops_list))
        proposed = operation_index(config)
        changed_names = [name for name, (_, op) in proposed.items() if op != node.op_dict.get(name)]
        allowed = set(self.available_models) | {node.parsed_yaml.get("default_model")}
        for scope, op in operation_index(node.parsed_yaml).values():
            allowed.update(execution_models(op, body_at(node.parsed_yaml, scope).get("default_model")))
        for name in changed_names:
            scope, op = proposed[name]
            check_selection(op, self.embedding_models)
            if op["type"] not in {
                "map", "filter", "reduce", "resolve", "equijoin", "topk", "parallel_map", "extract"
            }:
                continue
            for model in execution_models(op, body_at(config, scope).get("default_model")):
                if model not in allowed:
                    raise ValueError(
                        f"candidate operator {op['name']!r} model {model!r} "
                        "is outside the configured choices"
                    )
                validate_parameters(cast(str, model), op.get("litellm_completion_kwargs", {}),
                    model_deployments=body_at(config, scope).get(
                        "model_deployments", config.get("model_deployments", [])))
            for cfg in [op, *op.get("prompts", [])]:
                if "gleaning" in cfg:
                    reviewer = cfg["gleaning"].get("model")
                    previous = node.op_dict.get(name, {}).get("gleaning")
                    if reviewer not in self.available_models and cfg["gleaning"] != previous:
                        raise ValueError(
                            f"candidate operator {op['name']!r} gleaning.model {reviewer!r} "
                            "is outside the configured choices"
                        )
        stem = self._output_dir / f"candidate_{Node.get_next_id()}"
        config["pipeline"]["output"]["path"] = str(stem.with_suffix(".json"))
        write_pipeline_yaml(config, str(stem.with_suffix(".yaml")))
        child = self._candidate(
            str(stem.with_suffix(".yaml")),
            parent=node,
            message_history=deepcopy(message_condensed),
        )
        action = self.directive_name_to_obj[directive_name]
        # Upstream initializes this unannotated attribute to None, then stores a Directive.
        child.latest_action = action  # pyright: ignore[reportAttributeAccessIssue]
        child.memo = node.memo.copy()
        # Attempted actions are local to a candidate. Copying the parent's set
        # would forbid rewrites merely tried on a sibling, not applied here.
        for name in changed_names:
            child.mark_action_used(name, action)
        child.add_memo_entry(directive_name, target_op_list[0])
        node.add_child(child)
        return child

    def expand(self, node: Node, optimize_goal: str) -> list[Node]:
        before = self.total_search_cost
        trace = {"candidate": str(node.yaml_file_path), "goal": optimize_goal,
                 "options": [], "attempts": [], "candidates": []}
        token = ACTIVE_EXPANSION.set(
            Expansion(
                node,
                self._output_dir / "samples" / Path(node.yaml_file_path).stem,
                self.prefilter_model,
                self._check_targets,
                trace,
            )
        )
        try:
            with (
                self.budget.candidate(str(node.yaml_file_path)) if self.budget else nullcontext(),
                self.budget.stage("proposal") if self.budget else nullcontext(),
                planning_calls(self.planning_kwargs, self.planning_resources),
            ):
                children = super().expand(node, optimize_goal)
                trace["candidates"] = [str(child.yaml_file_path) for child in children]
                return children
        except Exception as exc:
            trace["error"] = str(exc)
            self.failures.append(
                {
                    "stage": "proposal",
                    "candidate": str(node.yaml_file_path),
                    "error": str(exc),
                }
            )
            raise
        finally:
            ACTIVE_EXPANSION.reset(token)
            # Native search holds tree_lock throughout expansion. These are
            # upstream-reported charges, not a unified retry/judge budget.
            self.proposal_cost += self.total_search_cost - before
            with self.tree_lock, (self._output_dir / "expansions.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(trace, ensure_ascii=False) + "\n")

    def simulate(self, node: Node) -> tuple[float, float]:
        with self.budget.candidate(str(node.yaml_file_path)) if self.budget else nullcontext():
            return self._simulate(node)

    def _simulate(self, node: Node) -> tuple[float, float]:
        try:
            if self.evaluation is not None:
                if not isinstance(node, AdaptedCandidate):
                    raise TypeError("sample evaluation requires an adapted candidate")
                cost, score = self.evaluation.evaluate(node, self.max_threads, budget=self.budget)
                # Native MOAR adds the returned mean cost, not all sample runs.
                with self.tree_lock:
                    self.total_search_cost += node.execution_spend - cost
            else:
                with self.budget.stage("execution") if self.budget else nullcontext():
                    cost = node.execute_plan(max_threads=self.max_threads)
                with self.budget.stage("judge") if self.budget else nullcontext():
                    metrics = self.evaluate_func(node.result_path)
                score = metrics[self.primary_metric_key]
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
            ):
                raise ValueError("evaluator must return a finite numeric score")
            if isinstance(node, AdaptedCandidate):
                self.completed_candidates.append((node, score))
            return cost, score
        except Exception as exc:
            self.failures.append(
                {
                    "stage": "evaluation",
                    "candidate": str(node.yaml_file_path),
                    "error": str(exc),
                }
            )
            node.cost = -1.0
            node.sample_result = []
            if isinstance(node, AdaptedCandidate):
                node.operation_inputs = {}
                node.sample_operation_inputs = {}
                # Native search adds max(returned_cost, 0), so failed attempts
                # must charge their actual spend here, separately from cost=-1.
                with self.tree_lock:
                    self.total_search_cost += node.execution_spend
            return -1.0, float("-inf")
        finally:
            if isinstance(node, AdaptedCandidate):
                with self.tree_lock:
                    self.execution_cost += node.execution_spend
                    self.execution_cost_complete &= node.execution_cost_complete

    def search_iteration(self) -> bool:
        if self.budget is not None and self.budget.stopped:
            return False
        with self.tree_lock:
            if self._attempts >= self.max_iterations or not self._has_work(self.root):
                return False
            self._attempts += 1
            self._active_iterations += 1
        try:
            return super().search_iteration()
        except _NoSearchWork:
            with self.tree_lock:
                self._attempts -= 1
            return False
        finally:
            with self.tree_lock:
                self._active_iterations -= 1

    def should_continue(self) -> bool:
        # Native iteration_count counts successful expansions only. Failed
        # proposals must also consume the caller's iteration allowance.
        with self.tree_lock:
            return (
                not (self.budget is not None and self.budget.stopped)
                and self._attempts < self.max_iterations
                and super().should_continue()
                and (self._active_iterations > 0 or self._has_work(self.root))
            )

    def search(self) -> list:
        """Evaluate the baseline, then reuse MOAR's MCTS loop and Pareto frontier."""
        if self._started:
            raise RuntimeError("this search has already run")
        self._started = True
        cost, score = self.simulate(self.root)
        if cost < 0:
            raise RuntimeError("baseline evaluation failed; see failures")
        self.total_search_cost += cost
        if self.initialize_models and self.available_models:
            self.initialize_model_trials()
            # Native initialization adds model-specific directives. Bind their
            # execution fields through the same adapter as ordinary selection.
            for action in list(self.available_actions):
                if isinstance(action, ChangeModelCostDirective) and not isinstance(action, ModelSelection):
                    adapted = configured_directive(ModelSelection(**action.model_dump()))
                    self.available_actions.remove(action)
                    self.available_actions.add(adapted)
                    self.directive_name_to_obj[adapted.name] = adapted
                    self._kinds[adapted.name] = P1_STRATEGIES["change_model_cost"][1]
            return super().search()
        self.add_to_frontier(self.root, score)
        return super().search()
