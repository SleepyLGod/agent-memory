# Agent Memory

Agent Memory expresses persistent agent memory as semantic views over incoming
messages. Declare extraction, grouping, consolidation, and retrieval with a
DataFrame-style API; the framework compiles a maintenance plan and updates the
views as new messages arrive.

The repository includes Claude-style topic memory, Mem0-style fact memory, and
Zep-style graph memory, plus shared benchmark runners for LOCOMO, LongMemEval,
and MemoryAgentBench.

![Conceptual architecture of the incremental semantic view maintenance system](docs/assets/architecture/architecture.svg)

## Install

Use Python 3.12 or later and [uv](https://docs.astral.sh/uv/). From this checkout:

```bash
bash tools/ci/build_docetl_wheel.sh
uv sync --frozen
```

For benchmarks, install the dependencies for the selected memory:

```bash
# Claude and Zep benchmark environment
uv sync --frozen --extra benchmarks --extra zep

# Separate Mem0 benchmark environment
UV_PROJECT_ENVIRONMENT=.venv-mem0 uv sync --frozen --extra benchmarks --extra mem0
```

Zep requires a running Neo4j instance. Mem0 uses local Qdrant storage.
See the [experiment guide](tools/evaluation/README.md) for setup.

## Configure credentials

Copy [.env.example](.env.example) to a local `.env` and set
`DEEPSEEK_API_KEY`. Keep credentials out of version control. Commands can load
this file explicitly with `uv run --env-file .env`.
Only Zep benchmarks require the Neo4j variables in that file.

## Use a memory

The following example performs real model calls when run:

```python
import agent_memory as am
from agent_memory.adapters.lotus import LotusAdapter

memory = am.ClaudeMemory(
    adapter=LotusAdapter(model="deepseek/deepseek-flash")
)
memory.add(am.Message(
    content="Remember that the API tests require a local Redis instance.",
    role="user",
    timestamp="2026-01-01T09:00:00Z",
))
context = memory.query("What do I need before running the API tests?")
print(context)
```

`add()` maintains the declared views. `query()` retrieves context from them;
it does not generate an answer. Applications can pass that context to their
own answerer.

The built-in Claude policy directly uses `membership="multiple"`. Its declaration
is in `memories/claude/policy.py`, with unchanged instructions in `prompts.py`.
Maintenance rules remain a separate choice; multiple membership does not select
composable or stateful maintenance automatically.

Inspect the built-in Claude policy and its compiled plan **without model calls**:

```bash
uv run python examples/claude/interface_smoke.py
```

To define your own memory, start with the
[Operator API](docs/design/operator-api.md) and
[grouped aggregation guide](docs/design/groupby_agg.md).

## Prepare a backend with optional optimization

`am.compile()` prepares the backend before normal `add()` calls. With no offline
optimization, it returns the original adapter and keeps its existing settings:

```python
import agent_memory as am
from agent_memory.adapters import DocetlAdapter

# baseline_model is supplied by your application.
adapter = DocetlAdapter(model=baseline_model)
backend = am.compile(am.ClaudeMemory, adapter=adapter, optimization=None)
memory = am.ClaudeMemory(adapter=backend)
```

When supplying maintenance `rules`, pass the same rules and storage deployment
to both `am.compile(..., rules=rules, storage=storage)` and
`Memory(..., rules=rules, storage=storage)`. Both use the same logical compiler;
preparation without MOAR does not call the maintenance-planning Agent.

The independent grouping API defaults to `membership="single"`; legacy pairwise
grouping requires explicit `membership=None` or `"exclusive"`. The removed
`labels` / `label_col` arguments have no compatibility path. Independent grouping
and composable/stateful maintenance execute through LOTUS or DocETL. DocETL
exports their explicit model operations and deterministic preparation/publication
steps using the same maintenance logic. Agent planning still uses the existing
LOTUS planning interface; the resulting plan can execute with either backend.
MOAR compilation enumerates the queries these rules actually execute, including
full recomputation and composable/stateful updates. Evaluation samples may bind
DataFrames (preserving row identities and types), record lists, or scalar inputs;
selected plans use the same binding for normal updates. Evaluators remain caller-provided.

For explicit generation services, set `DocetlExecutionConfig(model_deployments=...)`
with LiteLLM deployment records (`model_name`, `litellm_params`, `model_info`).
Pass the same records to `MOAR` and `RequestBudget` when using them. Each bound
model uses its configured endpoint and environment credential reference, including
review calls and frozen plans. Other models keep their existing API route. A
bound service failure does not switch to an official API or another model.
This optional feature requires the named-graph runner; an empty configuration
does not add a runner requirement. See the [resource contract](docs/design/docetl-search-boundaries.md).

To enable DocETL MOAR search, first install the optional runner:

```bash
uv sync --frozen --extra named-graph
```

Then supply your planning model, candidate models, evaluation and request budget:

```python
from agent_memory.adapters.docetl.compiled import MOAR

backend = am.compile(
    am.ClaudeMemory,
    adapter=adapter,
    optimization=MOAR(
        planning_model=planning_model,
        models=candidate_models,
        evaluation=evaluation_for_query,
        budget=budget,
        goal="cost",
    ),
)
memory = am.ClaudeMemory(adapter=backend)
# Use memory.add(...) and memory.query(...) normally.
```

The configuration names above are application-provided values, not bundled model
or dataset defaults. `evaluation_for_query(task)` receives a `CompilationQuery`
with its query, node ID and execution kind. Return a `SampleEvaluation` containing
that query's named-input samples and scoring callable, or `None` to explicitly
leave it unoptimized. `budget` is a caller-configured `RequestBudget`, shared
across the compilation's searches. See the
[evaluation tools](tools/evaluation/moar_dataset/README.md) for sample preparation.

**Enabling MOAR can make paid model calls during `compile()`.** Selected plans
remain in memory. Normal `add()` executes those plans without searching again;
explicitly unoptimized queries retain the original adapter path. A selected
plan's execution failure is reported, not retried through the original plan.
For policies using storage, pass the same `storage=storage` to both `am.compile()`
and the memory constructor. Reuse the prepared backend when restoring a snapshot;
existing compatibility checks still apply.

LOTUS also accepts `am.compile(..., optimization=None)` and retains its
`LotusExecutionConfig`, including enabled operator optimizations. MOAR compilation
currently requires DocETL; combining it with LOTUS reports an error.

## Run a benchmark

All three runners use the same workflow: prepare a bundle, choose a system,
run it, then inspect metrics. For a small LOCOMO integration run:

```bash
uv run --extra benchmarks --extra zep python tools/evaluation/locomo.py prepare \
  --smoke --bundle-dir .memory-test/bundles/locomo-smoke

uv run --env-file .env --extra benchmarks --extra zep \
  python tools/evaluation/locomo.py run \
  --bundle-dir .memory-test/bundles/locomo-smoke \
  --memory-model deepseek/deepseek-flash \
  --answer-model deepseek/deepseek-flash \
  --judge-model deepseek/deepseek-flash \
  --system claude-memory --output-dir .memory-test/runs/locomo-claude
```

Preparation may download data. Running invokes paid APIs.
Supported system selectors are `claude-memory`, `zep-memory`,
`mem0-memory`, and `mem0-enhanced`. Use a separate output directory per
condition and the corresponding dependency/storage setup.

The [experiment guide](tools/evaluation/README.md) covers all benchmarks,
system selection, checkpoints, scoring, and native-system comparisons.
Use the guide's dataset selectors to run complete benchmark samples.

## Documentation

| Guide | Contents |
| --- | --- |
| [Operator API](docs/design/operator-api.md) | Memory definitions, relational and semantic operators, windows, retrieval |
| [Architecture](docs/architecture.md) | Compilation, execution, storage, and retrieval |
| [Configuration](docs/configuration.md) | Models, execution controls, caching, storage, and recovery |
| [Experiments](tools/evaluation/README.md) | Dataset preparation, shared runners, metrics, and comparison |
<!-- | [Grouped aggregation](docs/design/groupby_agg.md) | Group keys, semantic outputs, deterministic aggregates, maintenance | -->

## Development checks

```bash
uv run python -m pytest
uv run ruff check src tests tools
uv run pyright
```

Live integration tests require explicit credentials and opt-in settings;
ordinary API and planner checks do not require a model endpoint.
