# Dataset samples for offline MOAR evaluation

These helpers reuse `BenchmarkBundle` / `read_bundle`, `EvaluationSample`, and
`SampleEvaluation`. They do not introduce a policy registry, change runtime
execution, or select a dataset-specific policy. Importing, preparing, loading,
and binding samples never calls a model. Executing a candidate or explicitly
running a normal `memory.add()` can call the caller's configured model.

`configs/claude_v2.json` retains the versioned task criteria and evidence references.
Replace its `/path/to/` input paths in a separate run configuration; the repository
does not carry the conversation data, captured inputs or machine-specific paths.

## Interfaces

```python
prepare_sample(
    bundle, *, conversation, name, inputs, checks, parameters=None
) -> EvaluationSample
load_sample(path) -> EvaluationSample
load_samples(
    manifest, *, query, dataset=None, split=None
) -> tuple[list[EvaluationSample], dict]
capture_inputs(adapter)  # context manager yielding list[CapturedExecution]
make_evaluator(bindings, *, report)  # CompilationQuery -> SampleEvaluation | None
```

`bundle` is an existing `BenchmarkBundle` or a bundle directory read with
`read_bundle`. Reuse the existing LOCOMO, LongMemEval, or MemoryAgentBench dataset
loaders and their normalized bundles rather than adding another raw-data parser.
`conversation` is the bundle's `case_id`. `inputs` is an explicit mapping from the
exported query's dataset names to captured tables, record lists or JSON scalars;
the helper does not guess maintenance state from conversation messages.

`prepare_sample` attaches that case's normalized events and questions under
`source_events` and `qa_references`, plus the supplied `checks`. It records dataset
and conversation provenance, source revision and checksum in evidence. QA references are full normalized
question objects, including `question_id`, `sample_id`, `question`, `gold_answer`,
and `evidence_event_ids`. The caller must scope the bundle case to the evidence
available at that update; this helper does not infer a temporal cutoff.

Task-specific preparation/scoring validates checks such as
`{id, criterion, source_event_ids, required: true/false}`. Generic loading accepts
**any evidence mapping**, including `{"expected_count": 2}`. No check schema, QA
labels, or source-reference requirement is imposed on unrelated evaluators.

Claude samples record the actual query and distinguish row-wise extraction,
membership/state maintenance and Topics outputs in `source_notes`. Checks specify the
required meaning, not target wording: source support alone does not make a fact
mandatory, and QA cannot add requirements to the query. Maintenance follows the
selected query's contract; old Topics maintenance is not another extraction
pass over the old table.
Judge reasons must identify lost meaning, not differences in headings or prose.
`quality` remains the supplied-check pass fraction; `eligible` separately records
the existing factual/attribution/preservation gates. Neither field alone means
the whole task passed. Changed criteria and diagnostic answers belong in a new
artifact revision; historical scores are not recalculated in place.

## JSON Samples and Collection

A ready sample file has this shape; `parameters` defaults to `{}` when omitted:

```json
{
  "name": "case-1-update",
  "inputs": {"rows": [{"id": 1, "text": "Input for this query"}]},
  "evidence": {"expected_count": 1},
  "parameters": {}
}
```

The collection manifest separates source provenance and selection from query
inputs and scoring. Paths resolve relative to the manifest, not the working
directory. A pending record need not have a file yet:

```json
{
  "samples": [
    {
      "path": "samples/case-1.json",
      "status": "ready",
      "query": "summary-update",
      "split": "train",
      "dataset": "example-benchmark",
      "conversation": "case-1"
    },
    {
      "path": "samples/case-2.json",
      "status": "awaiting_capture",
      "query": "summary-update",
      "split": "train",
      "dataset": "example-benchmark",
      "conversation": "case-2"
    }
  ]
}
```

`load_samples` selects by query label and optional dataset/split. Its report
contains `ready`, `awaiting_capture`, `not_selected`, `ready_count`, and
`awaiting_capture_count`. Pending samples are **excluded, not evaluated**. A
provider with no ready samples raises after appending the report. Unselected
queries return `None`. Missing ready files, duplicate selected names, unknown
selected statuses, and conflicting provenance raise rather than invent results.

Loaded evidence receives `provenance: {dataset, conversation, query, split}`.
Existing conflicting provenance is rejected. Event IDs, temporal cutoffs and
cross-conversation evidence belong to the task-specific preparer or scorer:
some other query may legitimately combine multiple sources. The generic loader
does not reinterpret evidence. Evidence never becomes a pipeline dataset or
parameter.

## Callable Evaluation

Each binding value contains `manifest`, `query`, `score`, and `metric`, with
optional `dataset` and `split`. A key is either an exact `QueryExpr` or the pair
`(CompilationQuery.node_id, CompilationQuery.kind)`, not a policy name. Two keys
matching the same task are an error. Callers can choose different scorers for
different bindings; there is no scorer lookup registry.

```python
from tools.evaluation.moar_dataset import make_evaluator


def count_score(sample, rows):
    return {"quality": float(len(rows) == sample.evidence["expected_count"])}


def count_provider(manifest, task):
    report = []
    provider = make_evaluator({
        task.query: {
            "manifest": manifest,
            "query": "summary-update",
            "dataset": "example-benchmark",
            "split": "train",
            "score": count_score,
            "metric": "quality",
        }
    }, report=report)
    return provider, report
```

Pass the provider to existing `MOAR(evaluation=provider, ...)`. The callback is
`score(sample: EvaluationSample, rows: list[dict]) -> dict`; its numeric metric
and optional `eligible` flag use existing `SampleEvaluation` semantics. Calling
the provider loads samples but does not execute candidates or invoke the scorer.
The caller-owned report list is populated as selected compilation tasks are
requested; retain it alongside the existing execution/evaluation reports.

For Claude task scoring, use the separate task-owned module:

```python
from tools.evaluation.moar_dataset.claude import make_scorer
from tools.evaluation.moar_dataset import make_evaluator


def claude_provider(manifest, task, query_label, complete, model):
    report = []
    provider = make_evaluator({
        (task.node_id, task.kind): {
            "manifest": manifest,
            "query": query_label,
            "split": "search",
            "score": make_scorer(complete=complete, model=model),
            "metric": "quality",
        }
    }, report=report)
    return provider, report
```

The caller supplies `complete` and owns model access, request limits, and costs.
There is no default network client or retry policy in these generic tools.

## Capture During a Caller-Run Add

```python
from tools.evaluation.moar_dataset import capture_inputs


def observe_add(memory, adapter, event):
    with capture_inputs(adapter) as calls:
        memory.add(event)
    return calls
```

Pass the actual adapter instance used by `memory`. This explicitly executes the
caller's normal add, which may use a paid model; preparation never runs it for
you. Each `CapturedExecution` has `.query` and `.inputs`. Inputs are copied before
the call, including mutable objects in frame cells. Recursive `execute` calls
are not double-captured. Nested capture on the same instance is rejected, and
the original method is restored after success or failure. Captures record
execution attempts, not proof of success. Use a caller-owned synchronous adapter;
do not share an instrumented instance with concurrent callers.

Select the relevant call by its explicit query and map only its required named
inputs into `prepare_sample`. It returns the existing `EvaluationSample`, so
in-memory callers can construct `SampleEvaluation([sample], score, metric)`
directly. DataFrames become existing `FrameRecords`; timestamps, dtypes, indexes,
and frame metadata stay in memory. Already supplied `FrameRecords` are copied,
not rebuilt from their plain rows. JSON samples intentionally contain plain JSON
row lists: do not round-trip frame-sensitive captures through JSON and assume
their pandas metadata survives. No pickle or custom datatype codec is added.

## Offline Checks

With the project's named-graph dependencies installed, run:

```sh
PYTHON_DOTENV_DISABLED=1 HF_HUB_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True \
  python -m pytest -q tests/test_moar_dataset.py
```

The tests use fixtures and a localhost canned-model endpoint, never a paid
provider. They cover independent datasets/queries/scorers, explicit pending
exclusion, malformed generic inputs/references, capture restoration and copying,
and a complete exported pipeline evaluated by existing `SampleEvaluation`.
Task-specific Claude scoring and dataset selection have their own modules/tests.

## Claude v2 Preparation

`configs/claude_v2.json` is a task-specific selection, not a generic dataset
default. It specifies source paths, conversations/splits, contiguous event
blocks, QA references and human-reviewed checks. Copy it to an external run
configuration, set the input paths and select captures matching the current
query (see below). The pinned public LoCoMo source can be obtained with the
existing `ensure_locomo_dataset` helper. Preparation does not call a model:

```sh
python -m tools.evaluation.moar_dataset.claude_v2 \
  --config /path/outside/repo/run-config.json \
  --output /path/outside/repo/claude-v2
```

The versioned selection retains 13 raw-input extraction samples and references
to 3 legacy Topics Q-prime captures. Preserve that configuration as historical
evidence. For the current Claude declaration, use an external run configuration
with `historical: []` until matching new captures exist. Raw messages still
prepare extraction inputs; generated rows, memberships and state are marked
`awaiting_capture` for each actual semantic query, not invented from QA.

After Agent planning, pass its actual compilation tasks to the same preparer:

```python
from agent_memory.compilation import compile_policy
from agent_memory.adapters.docetl.compiled import compilation_queries
from tools.evaluation.moar_dataset.claude_v2 import prepare

tasks = compilation_queries(compile_policy(ClaudeMemory, rules=rules))
prepare(run_config, output_directory, queries=tasks)
```

Omitting `queries` uses Claude's declared default rules without invoking Agent.
Captured inputs must match the supplied query; an old join-map capture is not a
sample for a new membership query. Trusted local capture archives are checked
against their JSON inspection records; historical outputs are not copied as
targets. Frame-sensitive executions use `capture_inputs` and `prepare_sample`
in memory, not JSON round-tripping (see above).

The existing Claude scorer evaluates extraction/Topics rows, not memberships
or state. Bind the appropriate task scorer through `SampleEvaluation` for
those queries; this preparation change neither changes historical scores nor
adds a generic judge.

Conversation `conv-26` is development data, `conv-30` and `conv-41` are search
data, and `conv-42` is validation data. This is conversation-disjoint within v2,
not a claim that validation conversations have never been inspected. Multiple
blocks from one conversation are correlated. The complete pinned source is
archived with the samples; original inputs, QA contradictions and old scores
are preserved rather than rewritten.

V2 scoring reports atomic-check quality, required-fact recall and separate
unsupported-fact/attribution/old-memory gates. Required facts cannot pass on an
empty table; greetings can. Low quality remains a valid numeric score. Judge
uncertainty or malformed responses raise, with no automatic retry. Tests of
saved/mock judgments validate this contract, not real judge accuracy. Search
and a real-judge check require a separate explicit model/budget configuration.
