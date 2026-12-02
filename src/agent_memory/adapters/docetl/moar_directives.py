"""Bind native directives to current candidate inputs and explicit graph boundaries."""

import ast
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from functools import wraps
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from typing import Any, cast

from jinja2 import Environment, meta, nodes
from am_docetl_runner.graph import ordered_steps
from am_docetl_runner.outputs import inherit_mode
from am_docetl_runner.models import execution_model_fields, execution_models as execution_models
from pydantic import Field, JsonValue, create_model, field_validator
from docetl.reasoning_optimizer.directives.base import (
    Directive,
    MAX_DIRECTIVE_INSTANTIATION_ATTEMPTS,
)
from docetl.reasoning_optimizer.directives.cascade_filtering import (
    CascadeFilteringDirective,
)
from docetl.reasoning_optimizer.directives.change_model_cost import ChangeModelCostDirective
from docetl.reasoning_optimizer.directives.agent_utils import AgenticDirectiveRunner
from docetl.reasoning_optimizer.instantiate_schemas import (
    CascadeFilteringInstantiateSchema,
    GleaningInstantiateSchema,
    LLMPreFilter,
    DeterministicDocCompressionInstantiateSchema,
)

from .moar_resources import chunk_schema
from .moar_scopes import local_targets, replace_body
from .relational import _json_default


class ModelSelection(ChangeModelCostDirective):
    """Keep native model proposals; bind the chosen model to actual call sites."""

    def _current_models(self, original_op: dict, global_default_model: str | None) -> set[str | None]:
        return execution_models(original_op, global_default_model)

    def apply(self, global_default_model: str, ops_list: list[dict],
              target_op: str, rewrite: Any) -> list[dict]:
        result = deepcopy(ops_list)
        op = next(op for op in result if op["name"] == target_op)
        for owner, key in execution_model_fields(op):
            owner[key] = rewrite.model
        return result


class _CodeCompressionSchema(DeterministicDocCompressionInstantiateSchema):
    """Check Python syntax here; native execution validates the callable and results."""

    @field_validator("code")
    @classmethod
    def check_code_has_function(cls, v: str) -> str:
        compile(v, "<compression>", "exec")
        return v

    def validate_code_returns_target_keys(self, target_ops_configs: list[dict]) -> None:
        # Output keys cannot be proven from substrings in arbitrary Python.
        # Native Map merges partial updates; execution checks the published fields.
        if not any(_input_fields(op.get("prompt", "")) for op in target_ops_configs):
            raise ValueError("compression targets have no input fields")


def needs_sample(strategy: str) -> bool:
    """Native fusion uses operator configurations, not example records."""
    return strategy not in {"operator_fusion", "map_reduce_fusion", "map_to_map_resolve_reduce", "deterministic_doc_compression"}


def adapted_gleaning(native: type, models: Sequence[str]) -> Any:
    """Bind the native self-check proposal to this search's explicit model choices."""
    choices = list(dict.fromkeys(models))
    if not choices:
        raise ValueError("gleaning requires allowed models")

    def check_model(value: str) -> str:
        if value not in choices:
            raise ValueError(f"gleaning.model {value!r} is outside configured choices {choices!r}")
        return value

    schema = create_model(
        "AllowedGleaningSchema",
        __base__=GleaningInstantiateSchema,
        __validators__={"check_model": field_validator("model")(check_model)},
        model=(str, Field(..., description="Choose the self-check model from this search's allowed models.",
                          json_schema_extra={"enum": cast(JsonValue, choices)})),
    )
    module = import_module(native.__module__)

    class BoundGleaning(native):  # pyright: ignore[reportGeneralTypeIssues]
        def llm_instantiate(
            self, original_op: dict, agent_llm: str, message_history: list | None = None,
        ) -> tuple:
            # DocETL 0.3.0 hardcodes its schema here. Keep native instantiate/apply,
            # prompt construction and retry count, replacing only this boundary.
            history = message_history if message_history is not None else []
            history.append({"role": "user", "content": (
                self.to_string_for_instantiate(original_op)
                + f"\nThe self-check model is required. Allowed models: {json.dumps(choices)}."
            )})
            cost = 0.0
            last_error = None
            for _ in range(MAX_DIRECTIVE_INSTANTIATION_ATTEMPTS):
                response = module.completion(
                    model=agent_llm, messages=history, response_format=schema,
                )
                cost += response._hidden_params.get("response_cost", 0)
                content = response.choices[0].message.content
                try:
                    rewrite = schema.model_validate_json(content)
                except ValueError as exc:
                    last_error = exc
                    history.append({"role": "user", "content": f"Validation error: {exc}\nPlease try again."})
                    continue
                history.append({"role": "assistant", "content": content})
                return rewrite, history, cost
            raise ValueError(f"Failed to instantiate {self.name}: {last_error}") from last_error

    return BoundGleaning(
        instantiate_schema_type=schema,
        example=json.dumps({"validation_prompt": "Check completeness and factual accuracy.",
                            "num_rounds": 1, "model": choices[0]}),
    )


@dataclass
class Expansion:
    """Per-expansion state; never installed in DocETL's global registry."""

    node: Any
    directory: Path
    prefilter_model: str | None
    check_targets: Any
    trace: dict = field(default_factory=dict)


ACTIVE_EXPANSION: ContextVar[Expansion | None] = ContextVar(
    "am_expansion", default=None
)


@contextmanager
def _trace_attempt(stage: str, directive: str, targets: list[str]) -> Iterator[None]:
    context = ACTIVE_EXPANSION.get()
    attempt: dict[str, Any] = {"stage": stage, "directive": directive, "targets": list(targets)}
    if context is not None:
        context.trace.setdefault("attempts", []).append(attempt)
    try:
        yield
    except Exception as exc:
        attempt.update(status="rejected", error=str(exc))
        raise
    else:
        attempt["status"] = "accepted"


def trace_candidate(call: Any) -> Any:
    """Observe candidate validation without changing native expansion behavior."""
    @wraps(call)
    def wrapped(self: Any, node: Any, ops: list, directive: str, targets: list, *args: Any, **kwargs: Any) -> Any:
        with _trace_attempt("candidate", directive, targets):
            return call(self, node, ops, directive, targets, *args, **kwargs)
    return wrapped


def configured_directive(action: Any) -> Any:
    """Inherit caller options after native generation, before candidate validation.

    The connected rewrite schemas do not propose completion kwargs. Their newly
    constructed defaults are templates, not user choices. Model-selection and
    self-check directives already retain the original operation's options.
    """
    native = action.instantiate

    @wraps(native)
    def instantiate_local(*args: Any, **kwargs: Any) -> tuple:
        targets = kwargs["target_ops"]
        with _trace_attempt("generation", action.name, targets):
            operations, history, cost = native(*args, **kwargs)
            if operations is None or action.name in {"change model cost", "gleaning", "reduce_gleaning", "arbitrary_rewrite"}:
                return operations, history, cost
            old = {op["name"]: op for op in kwargs["operators"]}
            first = old[targets[0]]
            for op in operations:
                if op == old.get(op["name"]) or op["type"] not in {"map", "filter", "reduce", "resolve", "parallel_map", "extract"}:
                    continue
                source = old.get(op["name"], first)
                if action.name in {"operator_fusion", "map_reduce_fusion"}:
                    # Both native fusion templates choose the first target's model.
                    source = first
                params = source.get("litellm_completion_kwargs", {})
                if action.name == "chunk_header_summary":
                    params = first["am_chunk_call"]["kwargs"]
                op["litellm_completion_kwargs"] = deepcopy(params)
                output_source = old[targets[-1]] if action.name in {"operator_fusion", "map_reduce_fusion"} else source
                mode = output_source.get("output", {}).get("mode")
                if mode is not None:
                    inherit_mode(op, mode)
            return operations, history, cost

    @wraps(native)
    def instantiate(*args: Any, **kwargs: Any) -> tuple:
        context = ACTIVE_EXPANSION.get()
        if context is None:
            return instantiate_local(*args, **kwargs)
        local, scope, targets = local_targets(context.node, kwargs["target_ops"])
        if not scope:
            return instantiate_local(*args, **kwargs)
        from .moar_graph import CandidateGraph
        from .moar_rewrites import GraphProposal

        token = ACTIVE_EXPANSION.set(Expansion(local, context.directory, context.prefilter_model,
                                               context.check_targets, context.trace))
        try:
            ops, history, cost = instantiate_local(
                *args, **{**kwargs, "operators": local.parsed_yaml["operations"],
                           "target_ops": targets,
                           "global_default_model": local.parsed_yaml.get("default_model")}
            )
            if ops is None:
                return ops, history, cost
            graph = CandidateGraph(local.parsed_yaml)
            changed = ops.apply_to(graph) if isinstance(ops, GraphProposal) else graph.replace(targets, ops)
            outer = replace_body(context.node.parsed_yaml, scope, changed)
            steps = outer["pipeline"]["steps"]
            return GraphProposal(outer["operations"], steps, {steps[-1]["name"]: steps[-1]["name"]}), history, cost
        finally:
            ACTIVE_EXPANSION.reset(token)

    # Instance-local: retain the native class identity used by MOAR strategy groups.
    object.__setattr__(action, "instantiate", instantiate)
    return action


def target_input(node: Any, name: str) -> list | dict:
    """Read an exact occurrence from this candidate's successful evaluation."""
    local, scope, targets = local_targets(node, [name])
    if scope:
        return target_input(local, targets[0])
    occurrences = [
        f"{step['name']}/{name}"
        for step in node.parsed_yaml["pipeline"]["steps"]
        if name in step["operations"]
    ]
    samples = getattr(node, "sample_operation_inputs", None)
    if samples:
        for sample_name, records in samples.items():
            if len(occurrences) == 1 and records.get(occurrences[0]):
                node.selected_input_sample = sample_name
                return deepcopy(records[occurrences[0]])
        raise ValueError(f"no nonempty current candidate input for {name}")
    records = getattr(node, "operation_inputs", {})
    if len(occurrences) != 1 or occurrences[0] not in records:
        raise ValueError(f"missing current candidate input for {name}")
    return deepcopy(records[occurrences[0]])


def _row_names(tree: nodes.Template) -> set[str]:
    names = {"input"}
    for loop in tree.find_all(nodes.For):
        if (
            isinstance(loop.iter, nodes.Name)
            and loop.iter.name == "inputs"
            and isinstance(loop.target, nodes.Name)
        ):
            names.add(loop.target.name)
    return names


def _input_fields(prompt: str) -> set[str]:
    tree = Environment().parse(prompt)
    aliases = _row_names(tree)
    keys = set()
    for access in tree.find_all((nodes.Getattr, nodes.Getitem)):
        if not isinstance(access.node, nodes.Name) or access.node.name not in aliases:
            continue
        if isinstance(access, nodes.Getattr):
            keys.add(access.attr)
        elif isinstance(access.arg, nodes.Const) and isinstance(access.arg.value, str):
            keys.add(access.arg.value)
    return keys


def replace_prompt_field(prompt: str, field: str, replacement: str) -> str:
    """Change field access tokens, not prose, string literals, or the task instruction."""
    env = Environment()
    tree = env.parse(prompt)
    aliases = _row_names(tree)
    tokens = list(env.lex(prompt))
    significant = [i for i, (_, kind, _) in enumerate(tokens) if kind != "whitespace"]
    changed = False
    for pos, index in enumerate(significant):
        _, kind, value = tokens[index]
        if kind != "name" or value not in aliases:
            continue
        following = significant[pos + 1 : pos + 4]
        if len(following) >= 2:
            op, key = following[:2]
            if tokens[op][2] == "." and tokens[key][1:] == ("name", field):
                tokens[op] = (tokens[op][0], "operator", "[")
                tokens[key] = (tokens[key][0], "string", repr(replacement) + "]")
                changed = True
            elif (
                len(following) == 3
                and tokens[op][2] == "["
                and tokens[key][1] == "string"
                and tokens[following[2]][2] == "]"
            ):
                if ast.literal_eval(tokens[key][2]) == field:
                    tokens[key] = (tokens[key][0], "string", repr(replacement))
                    changed = True
    if not changed:
        raise ValueError(f"target has no explicit template access to {field!r}")
    return "".join(value for _, _, value in tokens)


def _fresh_field(ops: list[dict], rows: list[dict], stem: str) -> str:
    used = {key for row in rows for key in row}
    for op in ops:
        used.update(op.get("output", {}).get("schema", {}))
    field = stem
    while field in used:
        field += "_"
    return field


def _prepare_preprocessor(
    name: str,
    operations: list[dict],
    original: list[dict],
    targets: list[str],
    rewrite: Any,
    rows: list[dict],
) -> list[dict]:
    old = {op["name"]: op for op in original}
    added = [op for op in operations if op["name"] not in old]
    if len(added) != 1:
        raise ValueError(
            "preprocessing proposal must declare its generated operation"
        )
    before = added[0]
    field = rewrite.document_key
    if not rows or any(
        field not in row or not isinstance(row[field], str) for row in rows
    ):
        raise ValueError(
            "preprocessing needs a present string field in every input row"
        )
    # Only the prompt reads the prepared copy; native grouping still uses the
    # original field, including when this document field is also a group key.
    if name == "doc_compression":
        suffix = "_am_extracted"
        while any(field + suffix in row for row in rows):
            suffix += "_"
        output = field + suffix
        before.update(
            extraction_key_suffix=suffix,
            skip_on_error=False,
            extraction_method="line_number",
            prompt="{{ " + repr(before["prompt"]) + " }}",
        )
    else:
        output = _fresh_field(operations, rows, f"__am_prepared_{before['name']}")
        if name == "doc_summarization":
            before["output"]["schema"] = {output: "string"}
        else:
            # Native validated parameters, never arbitrary Python execution.
            before.clear()
            before.update(
                name=rewrite.name,
                type="am_transform",
                action="head_tail",
                field=field,
                output_field=output,
                head_words=rewrite.head_words,
                tail_words=rewrite.tail_words,
            )
    for target in operations:
        if target["name"] in targets:
            target["prompt"] = replace_prompt_field(target["prompt"], field, output)
    return operations


def _preprocessing_graph(
    config: dict, operations: list[dict], targets: list[str],
) -> list[dict]:
    """Place a native preprocessor on its selected branches, sharing equal inputs."""
    from .moar_rewrites import GraphProposal

    old = {op["name"]: op for op in config["operations"]}
    (preprocessor,) = [op for op in operations if op["name"] not in old]
    definitions = {op["name"]: deepcopy(op) for op in operations if op["name"] in old}
    used = set(definitions) | set(config["datasets"]) | {
        step["name"] for step in config["pipeline"]["steps"]
    }

    def fresh(stem: str) -> str:
        while stem in used:
            stem += "_"
        used.add(stem)
        return stem

    steps, prepared = [], {}
    prepared_results: set[str] = set()
    for step in ordered_steps(config):
        inputs: dict[str, Any] = {k: deepcopy(step[k]) for k in ("input", "inputs") if k in step}
        for index, name in enumerate(step["operations"]):
            source = inputs.get("input")
            if source is None and set(inputs.get("inputs", {})) == {"source"}:
                source = inputs["inputs"]["source"]
            if name in targets and source not in prepared_results:
                if source is None:
                    raise ValueError("native preprocessing requires a single input")
                if source not in prepared:
                    operation = deepcopy(preprocessor)
                    operation["name"] = fresh(preprocessor["name"])
                    result = fresh(f"{step['name']}_prepared")
                    definitions[operation["name"]] = operation
                    steps.append({"name": result, "input": source,
                                  "operations": [operation["name"]]})
                    prepared[source] = result
                    prepared_results.add(result)
                source = prepared[source]
                inputs = {"input": source}
            result = step["name"] if index == len(step["operations"]) - 1 else fresh(f"{step['name']}_{index}")
            steps.append({"name": result, **inputs, "operations": [name]})
            if source in prepared_results and definitions[name]["type"] in {"map", "filter", "parallel_map", "extract"}:
                prepared_results.add(result)
            inputs = {"input": result}
    final = config["pipeline"]["steps"][-1]["name"]
    selected = next(step for step in steps if step["name"] == final)
    steps = [step for step in steps if step is not selected] + [selected]
    return GraphProposal(list(definitions.values()), steps, {final: final})


class _DirectiveAdapter:
    def _extract_input_keys(self, prompt: str) -> list[str]:
        # Native cascade validation only recognizes dot access; AM deliberately
        # uses bracket access so business names cannot resolve to dict methods.
        return sorted(_input_fields(prompt))

    def instantiate(self, *args: Any, **kwargs: Any) -> tuple:
        context = ACTIVE_EXPANSION.get()
        if context is None:
            raise RuntimeError("native P2 directive needs an active candidate")
        targets = kwargs["target_ops"]
        context.check_targets(context.node, cast(Directive, self).name, targets)
        if needs_sample(cast(Directive, self).name):
            rows = target_input(context.node, targets[0])
            if not isinstance(rows, list) or not rows:
                raise ValueError("this strategy requires nonempty single-input samples")
            path = context.directory / f"{sha256(targets[0].encode()).hexdigest()}.inputs.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rows, ensure_ascii=False, default=_json_default), encoding="utf-8")
            if getattr(context.node, "sample_operation_inputs", None):
                path.with_suffix(".source.json").write_text(
                    json.dumps({"sample": context.node.selected_input_sample,
                                "operator": targets[0]}), encoding="utf-8"
                )
            kwargs["input_file_path"] = str(path)
        if cast(Directive, self).name == "chunk_header_summary":
            # Upstream requires list adjacency; verify graph adjacency first,
            # then present this same pair consecutively without changing the graph.
            ops = list(kwargs["operators"])
            gather = next(op for op in ops if op["name"] == targets[1])
            ops.remove(gather)
            i = next(i for i, op in enumerate(ops) if op["name"] == targets[0])
            ops.insert(i + 1, gather)
            kwargs["operators"] = ops
        return cast(tuple, cast(Directive, super()).instantiate(*args, **kwargs))

    def apply(self, *args: Any, **kwargs: Any) -> list:
        context = ACTIVE_EXPANSION.get()
        if context is None:
            raise RuntimeError("missing candidate context")
        original = context.node.parsed_yaml["operations"]
        # All supported native apply methods pass the validated rewrite last.
        rewrite = args[-1]
        operations = cast(Directive, super()).apply(*args, **kwargs)
        name = cast(Directive, self).name
        old = {op["name"]: op for op in original}
        if name in {"doc_chunking", "doc_chunking_topk", "chunk_header_summary"}:
            from .moar_chunking import prepare_chunking, prepare_headers

            targets = list(_TARGETS.get())
            rows = target_input(context.node, targets[0])
            if not isinstance(rows, list):
                raise ValueError("chunk directives require single-input rows")
            if name == "chunk_header_summary":
                prepare_headers(operations, targets, rows)
            else:
                replacement = [op for op in operations if op["name"] not in old or op["name"] in targets]
                prepare_chunking(replacement, old[targets[0]], rows)
        if name == "clarify_instructions":
            env = Environment()
            for target in _TARGETS.get():
                before = old[target]["prompt"]
                after = next(op["prompt"] for op in operations if op["name"] == target)
                if not _input_fields(before) <= _input_fields(
                    after
                ) or not meta.find_undeclared_variables(
                    env.parse(before)
                ) <= meta.find_undeclared_variables(env.parse(after)):
                    raise ValueError("clarified prompt drops an input variable")
        if name in {"doc_compression", "doc_summarization", "take_head_tail"}:
            # These native directives insert before a target without changing it.
            targets = list(_TARGETS.get())
            rows = target_input(context.node, targets[0])
            if not isinstance(rows, list):
                raise ValueError("preprocessing requires single-input rows")
            operations = _prepare_preprocessor(
                name, operations, original, targets, rewrite, rows
            )
        if name == "deterministic_doc_compression":
            targets = list(_TARGETS.get())
            (before,) = [op for op in operations if op["name"] not in old]
            rows = target_input(context.node, targets[0])
            if not isinstance(rows, list):
                raise ValueError("native preprocessing requires a single input")
            fields = set().union(*(_input_fields(old[n]["prompt"]) for n in targets))
            mapping = {}
            for field in sorted(fields):
                prepared = _fresh_field(operations, rows, f"__am_prepared_{field}")
                while prepared in mapping.values():
                    prepared += "_"
                mapping[field] = prepared
            before["am_preprocessed_fields"] = mapping
            for target in operations:
                if target["name"] in targets:
                    for field in _input_fields(target["prompt"]):
                        target["prompt"] = replace_prompt_field(target["prompt"], field, mapping[field])
        if name == "cascade_filtering":
            if not rewrite.llm_pre_filters and not rewrite.code_pre_filters:
                raise ValueError("candidate contains no pre-filter")
            if rewrite.llm_pre_filters and not context.prefilter_model:
                raise ValueError("cascade_filtering requires prefilter_model")
            rows = target_input(context.node, _TARGETS.get()[0])
            if not isinstance(rows, list):
                raise ValueError("cascade requires single-input rows")
            for op in operations:
                if op["name"] not in old and op["type"] == "filter":
                    op["model"] = context.prefilter_model
                    field = _fresh_field(operations, rows, "__am_prefilter_keep")
                    op["output"]["schema"] = {field: "boolean"}
                    op["prompt"] += (
                        "\nOutput format: return the boolean decision in the field "
                        f"{field!r}. Use this schema field rather than any illustrative "
                        "answer label above; True keeps the record and False rejects it."
                    )
        if name == "operator_fusion":
            for i, op in enumerate(operations):
                if op["name"] not in old and op["type"] == "code_filter":
                    filter_op = next(
                        old[n] for n in _TARGETS.get() if old[n]["type"] == "filter"
                    )
                    (field,) = filter_op["output"]["schema"]
                    operations[i] = {
                        "name": op["name"],
                        "type": "am_transform",
                        "action": "boolean_filter",
                        "field": field,
                    }
        for op in operations:
            if op["name"] in old and op == old[op["name"]]:
                continue
            if op["type"] == "parallel_map":
                schema = op.get("output", {}).get("schema", {})
                covered = [
                    key for p in op.get("prompts", []) for key in p["output_keys"]
                ]
                if set(covered) != set(schema) or len(covered) != len(set(covered)):
                    raise ValueError(
                        "parallel subtask fields do not match the output schema"
                    )
                for prompt in op["prompts"]:
                    prompt.setdefault(
                        "model",
                        op.get("model", context.node.parsed_yaml["default_model"]),
                    )
        if name in {"doc_compression", "doc_summarization", "take_head_tail", "deterministic_doc_compression"}:
            return _preprocessing_graph(
                context.node.parsed_yaml, operations, list(_TARGETS.get())
            )
        return operations


_TARGETS: ContextVar[tuple[str, ...]] = ContextVar("am_directive_targets", default=())


class _CascadeSchema(CascadeFilteringInstantiateSchema):
    """Accept both native and AM field access without weakening field validation."""

    @field_validator("llm_pre_filters")
    @classmethod
    def validate_llm_prompts(cls, v: list[LLMPreFilter]) -> list[LLMPreFilter]:
        for item in v:
            tree = Environment().parse(item.prompt)
            if not _input_fields(item.prompt) or meta.find_undeclared_variables(
                tree
            ) - {"input"}:
                raise ValueError("pre-filter must reference input fields only")
        return v


class _CascadeAdapter(_DirectiveAdapter):
    def llm_instantiate(
        self,
        target_ops_configs: list[dict],
        input_file_path: str,
        agent_llm: str,
        message_history: list | None = None,
        pipeline_code: dict | None = None,
    ) -> tuple:
        # Native 0.3.0 hardcodes both its schema and a dot-only validation callback.
        # Keep its agent loop and apply, replacing only this validation boundary.
        rows = json.loads(Path(input_file_path).read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            raise ValueError("cascade requires nonempty input samples")
        expected = _input_fields(target_ops_configs[0].get("prompt", ""))

        def validate(rewrite: _CascadeSchema) -> None:
            for item in rewrite.llm_pre_filters:
                fields = _input_fields(item.prompt)
                if fields - expected or any(fields - row.keys() for row in rows):
                    raise ValueError(
                        "pre-filter references fields outside the target input"
                    )

        runner = AgenticDirectiveRunner(
            input_data=rows,
            agent_llm=agent_llm,
            validation_func=validate,
        )
        prompt = cast(Any, self).to_string_for_instantiate(
            target_ops_configs, pipeline_code
        )
        prompt += (
            "\nIntegration details: native code and LLM pre-filters are supported. "
            "Both input.field and input['field'] are valid. Use bracket access for names "
            "such as 'items' or names containing spaces. The executor supplies the "
            "decision field and pre-filter model; do not hardcode either in the prompt."
        )
        schema, history, cost = runner.run_agentic_loop(
            system_prompt="Design high-recall semantic pre-filters while preserving the target task.",
            initial_user_message=prompt,
            response_schema=cast(Any, _CascadeSchema),
        )
        combined = message_history if message_history is not None else []
        combined.extend(history)
        return schema, combined, cost


class _ChunkAdapter(_DirectiveAdapter):
    def llm_instantiate(
        self, operators: list[dict], input_file_path: str, original_op: dict,
        agent_llm: str, message_history: list | None = None,
    ) -> tuple:
        # Native 0.3.0 hardcodes the schema in this boundary. Reuse its prompt,
        # validations, retry limit and apply; bind only the available resources.
        action = cast(Any, self)
        schema = chunk_schema(action.name, action._embedding_models)
        module = import_module(action._native_module)
        history = message_history if message_history is not None else []
        history.append({"role": "user", "content": action.to_string_for_instantiate(original_op) +
                        f"\nAvailable embedding models: {json.dumps(action._embedding_models)}. "
                        "Use only methods and models allowed by the response schema. "
                        "For embedding sampling, set method_kwargs.embedding_model explicitly. "
                        "No configured embedding models means use non-embedding methods only."})
        cost = 0.0
        last_error = None
        for _ in range(MAX_DIRECTIVE_INSTANTIATION_ATTEMPTS):
            response = module.completion(model=agent_llm, messages=history, response_format=schema)
            cost += response._hidden_params.get("response_cost", 0)
            content = response.choices[0].message.content
            try:
                rewrite = schema.model_validate_json(content)
                if action.name == "doc_chunking":
                    cast(Any, rewrite).validate_stratify_key_in_pipeline(operators)
                cast(Any, rewrite).validate_split_key_exists_in_input(input_file_path)
            except ValueError as exc:
                last_error = exc
                history.append({"role": "user", "content": f"Validation error: {exc}\nPlease try again."})
                continue
            history.append({"role": "assistant", "content": content})
            return rewrite, history, cost
        raise ValueError(f"Failed to instantiate {action.name}: {last_error}") from last_error


def adapted_directive(native: type, embedding_models: Sequence[str] = ()) -> Any:
    """Keep native schema, proposal generation and apply; bind only local boundaries."""

    mixin = (
        _CascadeAdapter if native is CascadeFilteringDirective else
        _ChunkAdapter if native().name in {"doc_chunking", "doc_chunking_topk"} else _DirectiveAdapter
    )

    # Runtime inheritance keeps the installed native directive's behavior.
    class BoundDirective(mixin, native):  # pyright: ignore[reportGeneralTypeIssues]
        def instantiate(self, *args: Any, **kwargs: Any) -> tuple:
            token = _TARGETS.set(tuple(kwargs["target_ops"]))
            try:
                return super().instantiate(*args, **kwargs)
            finally:
                _TARGETS.reset(token)

    result = BoundDirective()
    if result.name == "deterministic_doc_compression":
        result.instantiate_schema_type = _CodeCompressionSchema
    object.__setattr__(result, "_embedding_models", tuple(embedding_models))
    object.__setattr__(result, "_native_module", native.__module__)
    return result
