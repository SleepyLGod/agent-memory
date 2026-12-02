# DocETL search boundaries

## Dependency contracts and cache scope (2026-11-29)

AM does not patch LiteLLM or install proxy extras to satisfy SDK-only tests.
The locked dependency is still LiteLLM 1.104.2. Two native regressions are preserved
unchanged as external dependency diagnostics (`tests/test_litellm_dependency_contract.py`
in the 2026-11-29 delivery archive), separately from AM wheel acceptance:

| Contract | Observed failure | Owner |
| --- | --- | --- |
| A local SDK cache hit works without proxy-server dependencies | The second completion imports proxy authentication and fails on missing FastAPI | LiteLLM; upstream PR #52339 addresses import placement |
| Explicit embedding `max_retries=0` means one attempt | Native LiteLLM replaces zero with its default and sends three requests after simulated 503 responses | LiteLLM; upstream PR #51856 proposes a None-only default |

These tests import neither AM nor the adapted runner. Their original assertions
and failures are retained, not skipped or rewritten to accept broken behavior.
They no longer gate AM's installation tests; that is a responsibility change,
not a LiteLLM fix. An upstream fix proposal is not evidence that the installed
dependency is fixed.

AM's separate embedding test checks every attempt for the configured endpoint,
credential, model and input, and checks that the final error propagates. A retry
to that same service is not a model/service fallback. The separate planning-cache
accounting test retains its pre-existing isolated dependency hook; it proves AM's
outer-call ownership and accounting only, not native SDK cache compatibility.

Cache settings are unchanged:

- MOAR planning may opt into LiteLLM caching through caller parameters. This is
  the cache exercised by the native failure above, not a requirement of search.
- DocETL maintains its own operator-result cache. AM's `enable_cache` defaults to
  false. Direct and exported Map tests use the real DocETL disk cache with
  `litellm.cache=None`: two executions send two requests when disabled and one
  when enabled, with the same canned result. The cache contents are test-local.
- AM runtime state, snapshots and prepared-plan selection are separate from
  either model-answer cache. None of these execution paths was changed here.

Changing cache settings can affect repeated-request cost and latency. Reusing an
old answer versus generating a fresh stochastic answer can also affect observed
quality and search proposals. The offline canned-response check measures request
counts, not real latency or accuracy; it does not justify silently changing a
caller's settings. DocETL's cache does not replace MOAR planning-call caching.

Historical evidence before delivery cleanup: focused checks ran 80 cases:
78 passed and the two native regressions
failed. The complete wheel-test selection ran 757 cases: 755 passed, the same two
failed, and none skipped. It reused the prior clean wheel installation with the
updated tests, without source imports or PYTHONPATH; no package was rebuilt in
this test-only change. Ruff and shell syntax passed. Configured Pyright, using
that installed environment, had zero errors and one optional editdistance warning.

Native LiteLLM cache compatibility and strict zero-retry behavior remain
unfulfilled for these configurations. Leaving the optional SDK cache disabled
avoids the former path without disabling DocETL's own cache. Successful embedding
requests are unaffected by the latter, but failed requests can still take extra
attempts and time; AM must account for every actual request.
Official dependency-version compatibility is not yet verified as a solution.
The working tree and Git index were different during those historical checks;
staging verification is recorded below. Linux CI and real provider behavior
remain separate, unverified checks. Those checks made no paid calls or commits.

## Delivery cleanup

The full runtime CI matrix installs the optional `named-graph` extra. The separate
wheel acceptance still checks the default installation without that extra.
Build the locked DocETL wheel with `tools/ci/build_docetl_wheel.sh` before installing;
runtime never downloads patches or modifies installed dependencies.

The obsolete `ReduceModelSearch` is removed. Its complete Topics output, request
count, three changed-model requests and independently summed costs are checked
through `AdaptedSearch` in `test_docetl_exported_topics.py`. Historical Claude
experiment code and its dedicated tests are archived outside the repository;
generic dataset tools and versioned task scoring remain here. The Claude v2
example replaces only input paths, not evidence, criteria or historical scores.

Bounded fixes in this batch: positional label answers are attached to the original
runtime rows; nested window validation and action selection use that body's default model; search
candidates check data-dependent embedding defaults at the actual API call;
planning deployments preserve missing provider usage before SDK normalization.
An authorized native embedding default is allowed, no-embedding Resolve paths
are unaffected, and explicitly free services do not require fabricated usage.
None changes policy, runtime maintenance rules, search algorithms or retry policy.

Final offline acceptance on 2026-11-29: 732 installed-wheel tests passed, with
zero failures or skips; the default installation without the optional runner
also passed. The independent source directory contained no developer environment
or prebuilt dependency wheel. The official pinned commit was fetched and rebuilt;
the final build reused that same fetched source after a subsequent download
stalled. Both builds matched the existing lock hash
`73f1f699511cdf7b46838c593c8996cea82d2fbf303345f244a05bf143ca7504`.
AM and runner were rebuilt from the final sources, installed into a new environment,
and tested without source imports or `PYTHONPATH`.

Review caught an incomplete window action-option lookup; it now traverses the
existing subplans without repeating graph validation. Old test doubles were
updated to honor the real runner's `on_api` callback and provide candidate
operations; their cost and model-selection assertions were not relaxed. The
copied-API embedding cost checks also pass through the existing rebinding hook.
Ruff, shell syntax and diff checks passed. Configured Pyright has zero errors and
one existing optional `editdistance` warning; the changed production modules
outside `graph_rows.py` have no diagnostics. That module's four existing type
diagnostics were reproduced against the before-change source and are unchanged.
The review found no remaining actionable regression in this batch. Linux CI and
real providers were not run. This acceptance preceded the staging verification
below; the old staged version was not used to claim these results.

Before the organization cleanup below, staging verification used an explicit file list, excluding retired
prototypes, historical experiment scripts, generated wheels, local data and
personal configuration. All 54 changed production source files in the index are
byte-identical to the tested AM and runner wheels. Dependency declarations and
lock metadata agree on DocETL `0.3.0+am.2` and runner `0.1.2`. The only post-test
changes are this status documentation and one trailing blank line removed from
`test_docetl_output_modes.py`; that test's AST and assertions are unchanged.
Both dependency patches pass `git apply --check` against their pinned base.
Their single-space blank context lines are required patch syntax, not source
trailing whitespace to strip. The remaining staged files pass `git diff --check`.
Staging changes no runtime behavior; no commit, push or PR #18 merge was made.

Two manually assembled plan limitations remain outside this batch: changing one
use of a shared operation definition, and inheriting operation-level `timeout`
through rewrites. Exported queries use independent operation definitions and
retain timeout supplied in model call parameters; these are not claimed as fixed.

### Source and test organization

Candidate operations live in `candidate_operations.py`, not the historical
`strict_p2.py` batch name. Installed operation names and behavior are unchanged.
Planning routing and output setup import the runner's `providers` and `outputs`
directly; the forwarding-only `moar_deepseek.py` module is retired.
Runner `resources.py` owns the existing shared deployment bindings, while
`embeddings.py` and `completions.py` retain their execution paths.

Test scenarios use explicit memory constructors in `policy_test_support.py`;
ordinary and frozen lifecycles no longer invoke or modify another test module.
The shared Topics builder belongs to `moar_test_support.py`. Row-operation exports
are grouped together, assignment and limit join the relational export suite,
fusion and input recording are separated from the cross-directive suite, and
`native_execution` replaces the misleading `native_completion` test filename.
The wheel acceptance list follows those moves; task scoring and historical
experiment artifacts are unchanged.

Organization acceptance: all 732 installed-wheel cases passed without skips;
each test and parameter combination matches the pre-move collection. All 187
packaged Python files and copied acceptance sources match the working tree.
The default installation without the optional runner also passed. Relocated
production definitions are AST-identical, and shared lifecycle scenarios retain
their original assertions. Focused checks passed 239 cases; the additional real
Neo4j check was skipped because no service was configured, not counted as passed.
Ruff, shell syntax, diff checks and configured Pyright passed (the existing optional
`editdistance` warning remains). Extended checks reproduce the same two pre-existing
`am.QueryExpr` annotation diagnostics in the lifecycle test; no new type error was
introduced. No paid model, policy, scoring, runtime or dependency-version change
was made during this organization pass.

## Experiment goal

The archived Claude experiment's `--goal auto|acc|cost` passed the goal unchanged
to `AdaptedSearch` and recorded it in its manifest. The public search still accepts
these values and defaults to `auto`. The evaluator and final eligibility/quality selection are
unchanged; `cost` does not waive quality requirements.

## Explicit join ranking

New exports of `sem_join(k=...)` use the following graph:

```text
left + right -> Equijoin -> matches
left + right + matches -> join_rank_inputs -> Map -> answers
matches + answers -> restore_join_ranking
left + right + capped matches -> assemble_join
```

Only anchors with more than `k` matches enter the Map. Candidate preparation,
selection validation, retrying unanswered anchors, and result restoration are
shared with direct execution. The execution wrapper uses native DocETL Map;
the optimizer sees a normal Map. It does not receive permission to alter the
per-left cap or original row identities. Chaining attaches the selection check
to the final Map, not to each private intermediate Map.

The original matches and tables remain explicit shared inputs. Legacy exported
`cap_matches` steps remain executable. No search-selection or graph-runner
algorithm changes are needed for the new export. More visible semantic nodes
intentionally enlarge the available search targets; search trajectories need
not remain identical. Window-body targets use the nested scope described below.

## Native initialization and remaining search overrides

The initialization hooks introduced in `docetl==0.3.0+am.1`, and included in the
delivered `0.3.0+am.2` wheel, add an optional candidate factory and a deferred
`initialize_model_trials()` entry point. Native callers retain eager
initialization; AM constructs without calls, then evaluates its baseline and runs
native trials inside `search()`. Trials change only `default_model`, as upstream
does; explicit per-operation models are not overwritten. Use
`initialize_models=False` (CLI `--no-initialize-models`) for baseline-only startup.

Native first-layer handling, model trials, UCB, backpropagation, Pareto selection
and thread scheduling are retained. The existing exhausted-branch handling and
failed-proposal attempt counter remain adapter differences. Baseline-only mode
also retains its root widening override. This is not identical to unadapted MOAR.
The request budget propagates stage, partition and candidate attribution through
native synchronous thread pools; its reservation lock still owns shared limits.

## Chunk replacements

The P3 adapter connects the native `doc_chunking`, `doc_chunking_topk` and
`chunk_header_summary` directives. Native proposal generation and computation
remain in DocETL. At a Map or Filter boundary the candidate graph becomes:

```text
original input -> assign local identity -> native chunk subgraph -> answers
                        |                                           |
                        +---------- restore declared outputs <------+
```

The saved source is an explicit shared input, not a hidden table or file. Reduce
groups by native document ID plus local row identity; restoration requires one
valid final answer per original row and restores original order/values. A Filter
applies its checked boolean decision only after this completeness check. Ranking
Maps retain their original candidate-ID and per-left `k` checks at restoration.

Native Split is wrapped only to retain empty strings as empty chunks. Native
Sample (`first`, `uniform`, `outliers`, `top_embedding`, `top_fts`) and TopK
(`fts`, `embedding`) reuse native stratification and caller sampling settings; their
selected chunks are restored to document order before downstream processing.
If sampling loses an entire source row, the candidate fails rather than inventing
an answer or changing the sample count. FTS does not use the LLM ranking parser.

Header generation targets graph-adjacent Split/Gather pairs. ParallelMap's native
header and summary outputs are connected to Gather; summaries serve as peripheral
context. Gather without peripheral context is not currently a supported header
target. Generated output fields must not overwrite inputs. New semantic nodes
remain visible for subsequent model or prompt changes.

These offline contracts do not establish real quality or cost benefits.
Window bodies reuse the same candidate adapters through nested target scopes.

## Resolve and whole-graph proposals

`map_to_map_resolve_reduce` and `map_resolve_to_map_with_categories` reuse the
native directives. The adapter distinguishes semantic Map outputs from internal
group identities: Resolve normalizes the former, retains member multiplicity,
and runs independently within adapter-owned partitions. The downstream Reduce
keeps its actual keys. Insertion targets a real Map-to-Reduce edge and does not
require the Map output to be private: other consumers retain the original result.
Replacing Map/Resolve with a category Map still requires a private intermediate,
because that native proposal does not describe a second preserved Map output.

Blocking expressions execute through native Resolve, unchanged. There is no new
expression language, evaluator, sandbox, or upstream patch. This retains the
upstream trust model for generated Python expressions; it is not isolated code
execution. The execution wrapper checks comparison booleans, complete members,
declared field types and original row order. It also aligns the operation model
with Resolve's role-specific model fallback. Empty input and a single member
already carrying the declared fields need no call; the latter avoids a reproduced
division-by-zero in DocETL 0.3.0's comparison statistics.

`arbitrary_rewrite` reuses `AgenticDirectiveRunner` and native JSON search/replace
edits. Its local response schema adds optional `steps` and `outputs`, in the
existing graph format. Configuration-only edits retain wiring; structural edits
must supply both. The adapter passes these to `CandidateGraph.replace_subgraph`,
not a new graph executor. Samples contain named operator inputs from the current
evaluated candidate, separated by update. Shared producers remain single-use,
and renamed/new semantic nodes remain eligible for later rewrites.

This does not make every arbitrary proposal executable. Declared outputs,
explicit dependencies and actual identity restoration remain checked. A proposed
change in computation is not rejected merely for differing from the old internal
graph: the evaluator judges the result. Window-body rewrites use this same boundary.
These contracts are not semantic equivalence proofs: quality is evaluated on
the complete output. This batch does not change native search selection.

Verification on 2026-11-26: the final locked wheel installation passed 566 tests
with zero skips/failures, including 21 new Resolve/whole-graph cases. The final
focused rewrite/search run passed 73 tests. A reproduced adaptation regression
marked unchanged strict wrappers as rewritten; change detection now compares
native configurations on both sides, preserving untouched nodes' future actions.
Ruff, changed-module Pyright and diff checks passed; configured Pyright has no
errors and retains the existing optional `editdistance` warning. All model
responses were simulated. No paid calls, upper-layer changes, commits or pushes.

## Selection resources and accounting

Pipeline `embedding_model_list` supplies LiteLLM deployment records to execution,
proposal generation and candidate validation. `AdaptedSearch(embedding_models=...)`
remains supported for the existing official-provider path; when deployments are
present, explicit choices must agree with their aliases. An empty list leaves
non-embedding methods available; it does not generate a paid capability probe.
The two native chunk generators hardcode their response schemas, so their local
generation boundary binds a derived schema while retaining native prompts,
validation, retry limits and application. Sample's native `custom` mode does not
support stratification and is not a chunk option. Configuration-only fusion does
not require a nonempty input sample. Other strategies still read the evaluated
candidate's own input without recomputing it.

The experiment accepts `--embedding-deployments` as a JSON LiteLLM deployment
list and saves the same bindings in the pipeline and manifest. The legacy
`--embedding-models`/`--embedding-endpoints` options remain mutually exclusive
with deployments. Each deployment supplies `model_name`, `litellm_params.model`,
`api_base`, `api_key: os.environ/ENV_NAME` and `model_info.input_cost_per_token`.
The current protocol is OpenAI-compatible embeddings: official, local HTTP and
server HTTPS destinations use the same DocETL API and LiteLLM Router. Other
provider wire protocols are not claimed. Bindings resolve credentials only at
runtime; missing credentials never fall back to the official key. There are no
automatic model fallbacks, service probes, downloads or redirects. The request
ledger accepts only the exact configured endpoint and wire model, not an arbitrary
host using the same model name. Changing a deployment changes the native cache
namespace; shared API copies retain their own per-call audit hook.

Embedding reservations have no generated-output allowance; actual provider usage
settles them using existing prices. Selection wrappers reuse the call audit to
count every actual call, including native cross-group reranking and cache hits,
instead of trusting a last-pass-only returned cost. The official endpoint can use
LiteLLM's catalog price; a self-hosted service requires an explicit input-token
price, including zero if no API fee is charged. Zero is never inferred from a
missing catalog entry. Records retain the configured API price; zero API charges
do not mean zero computational cost. A zero-priced response may omit usage and is
recorded with unknown usage, not fabricated token counts. Otherwise missing usage
or prices remain an accounting failure. GPU rental, power and utilization costs
are separate from this API-charge ledger; this batch does not invent a compute
cost estimator. No retrieval or sampling algorithm is reimplemented.

`samples_per_group=False` retains native total-sample semantics; it is not
silently changed to per-document sampling. A Map replacement still must return
one valid answer per source row. Losing all chunks for one row fails that
candidate, rather than inventing an answer. Resource and sample exclusions are
recorded in the existing expansion trace, separately from execution failure.

## Explicit subgraph replacement

`CandidateGraph.replace_subgraph(targets, operations, steps, outputs)` accepts
existing step names, replacement definitions in the existing pipeline format,
and an explicit old-result to new-result mapping. Every result used outside the
target, including the final query result, must have a mapping. Shared intermediate
results can survive; missing ones fail before execution. No production node is
recomputed to manufacture a missing output.

The native flat-list `replace` entry point remains a translator for unambiguous
linear rewrites. Chunk replacement builds its explicit source/answer restoration
fragment and uses the same subgraph replacement entry point. A flat proposal
that loses a shared result still lacks the information needed for automatic
wiring; the new interface does not invent that correspondence.

Boundary checks compare declared outputs rather than sorted operation names,
flattened branch order or the old graph's private grouping/selection shape.
Actual execution and restoration continue to check row identity and answer
validity. Physical TopK counts and blocking choices are not frozen by this check;
the query's final restoration still enforces its declared result contract.
Private fields consumed inside a reduction are not required as public outputs.
These checks are not a proof of semantic equivalence: the evaluator still judges
the complete result. Existing name, reference, cycle and port validation is reused.

Runtime resource bindings use only user-configured destinations. Embedding calls
send the text being vectorized; planning calls send the optimization request.
Offline verification uses simulated services, not real server access or accounts.

## Window bodies, call configuration and planning resources

Window execution, observation and optimization have separate responsibilities.
The existing window operator creates child runners through its parent. Children
inherit the candidate's API audit callback and input-capture setting; successful
inputs are published under the body/window/step/operator location. Failed runs
retain incurred costs but publish no partial input records. Native execution still
accumulates costs once. Window membership and AM cursors are unchanged.

`moar_scopes` indexes static body locations without unrolling windows. A native
directive receives the selected body and that candidate's actual window inputs;
the existing graph replacement is applied locally and put back into the outer
plan. The complete outer result is evaluated. This is target addressing, not a
second optimizer. Offline coverage includes prompt rewrite followed by model
selection, overlapping windows, Reduce audit and failure accounting; it does not
prove every strategy/body combination or real-model benefit.

Known-source rewrites reuse the existing configuration inheritance. Fusion keeps
the model and call parameters selected by the native strategy, while its output
mode comes from the terminal target. Explicit candidate output modes remain
explicit. Arbitrary rewrites without a source can use valid native defaults;
missing old settings alone is not an execution error.

`DocetlExecutionConfig(model_deployments=...)` and
`AdaptedSearch(model_deployments=...)` accept the same LiteLLM deployment records
for execution and planning. They reuse deployment parsing, environment credential
resolution and prices with embedding resources. Supply these same declarations
to `RequestBudget` and any external judge. Native planning and directive calls
use the existing scoped Router; native answers and gleaning use an instance-level
binding for their actual model. Direct execution, exported plans, frozen plans
and child runners retain the binding. Unbound models keep their existing route
and explicit native fallback configuration; a bound service failure has no
alternate route. Configured resource identities namespace native answer caches,
without changing keys for unconfigured calls or exposing credential values.

Current deployment support is synchronous OpenAI-compatible chat completions,
not an arbitrary provider protocol adapter. Endpoints must accept the requested
parameters and answer protocol; the adapter does not silently remove parameters.
Explicit zero API rates are supported, but do not represent free compute or a
zero-cost subscription. Token usage and request counts remain separate evidence.

Resolve explicit and automatic embedding blocking use the configured embedding
resource and native algorithm. Arbitrary rewrite generation receives available
resource aliases; its generated Resolve config has an offline generation-through-
execution regression. The native Map/Resolve strategy's code-blocking schema is
unchanged; this does not add embedding fields to that separate generation schema.

Verification on 2026-11-26: the final isolated wheel suite passed 599 tests with
zero skips. The first run found an unnecessary full-graph dependency in ordinary
input selection; plain targets now keep their original path and nested targets
alone resolve a body scope. The final suite was rebuilt after that fix. Ruff,
configured Pyright and focused new-module type checks passed; configured Pyright
retains the optional editdistance warning. Expanded checks still report four
existing graph_rows diagnostics and one experiment Node.eligible diagnostic.
No real model or server calls were made.

## Native generated code and preprocessing

`deterministic_doc_compression`, `swap_with_code`, Cascade code filters and
arbitrary-rewrite code nodes reuse native CodeMap/CodeReduce/CodeFilter. These are
trusted Python, not an isolated execution service. The adapter copies shared row
arguments, validates declared published fields and protects recovery identities;
it does not require a fixed code template or infer dictionary keys from text.
CodeFilter must return a boolean. Native Map pass-through and Reduce group-key
restoration happen before output validation.

Preprocessing can target multiple branches. Equal producer inputs share a
preprocessor; unselected consumers retain their original input. Private fields
feed selected prompts without changing original group keys. Model selection sets
ParallelMap subtask models and Resolve role models, and includes Extract.
Extract uses native line-number and regex methods and native limits. The local
dependency patch supplies the missing retrieval-context variable in regex prompts.

Window observation and target addressing, planning deployment routing and automatic
Resolve resource verification are covered by the later batch described above.
Arbitrary rewrites preserve explicit options; a newly introduced node without a
replacement source can use valid native defaults. There is no universal obligation
to copy old options. Real services and every strategy/body combination remain
unverified; registration alone is not execution evidence.

## Candidate call options and action evidence

Connected native rewrite schemas do not propose completion kwargs. A common,
instance-local directive wrapper therefore carries caller options into generated
semantic operations before existing provider validation. Unchanged operations
retain their config; split operations inherit their target's options. Both native
fusion templates select the first target's model, so their generated calls use
that target's options, not the template's `temperature=0`. Chunk header calls
inherit the originating chunk target's saved model/options. Model selection and
self-check directives already preserve source options and are not normalized.
Explicit incompatible options still fail; they are not silently dropped. No
provider-specific defaults, router changes or search-selection changes are added.

TopK model selection applies to `llm_compare`, not FTS or embedding retrieval:
changing the LLM `model` cannot change either retrieval method. This only removes
an ineffective action, not the real LLM ranking targets.

Each expansion writes `expansions.jsonl`: parent candidate, goal, the actual
offered options, attempted directive/targets, generation and candidate-acceptance
outcomes, and returned child paths. Recording observes native expansion and does
not regenerate options or proposals. A generation failure records the exception
that reaches this boundary; if upstream masks its original cause, the trace does
not claim to recover it. Acceptance here is not evaluation success or quality.
Earlier experimental archives remain unchanged and lack these new snapshots.

### Verification (2026-11-25)

- 29 new chunking tests passed, including native directive generation, both
  output modes, per-document selection and continued candidate rewrites.
- The follow-up call-option/action audit passed 170 focused tests, including
  native fusion with empty and explicit Luna options, split/fusion and
  chunk/header inheritance, FTS action eligibility and expansion failure records.
- The final independent wheel acceptance passed 499 tests with no skips.
  Existing Claude, Mem0 and Zep offline policy regressions also passed; Mem0
  was rerun after installing its locked optional Qdrant client dependency.
- Ruff, configured Pyright and checks of the new chunk modules plus modified
  search/directive/graph modules passed. Configured Pyright retains the optional
  `editdistance` warning. Checking `graph_rows.py` separately still reports four
  pre-existing diagnostics: two upstream method-signature mismatches, a pandas
  Series/DataFrame narrowing issue and a list/dict annotation mismatch.
- The separate paid cost search used the preceding wheel, not these P3 changes.
  It consumed 412 requests and USD 1.040767415. Its frozen candidate did not pass
  validation eligibility, so no deployable improvement was established.
  The run did not save complete per-round offered-action snapshots; its
  registered strategy list and selected-action history are not substitutes.
  New expansions save those snapshots; the historical archive is unchanged.
  The follow-up audit made no paid calls and does not establish a real benefit
  from the corrected fusion call options.

### Resource integration verification (2026-11-26)

- 284 focused offline tests passed, including 12 new resource/accounting cases.
- Fresh, locked wheel installation passed 511 tests with no skips and without
  source-path imports. Default installation was also checked without the runner.
- Native proposals and operators used simulated model/vector responses. Checks
  cover complete restored rows, cross-group sampling, repeated embedding costs,
  cached results, budget failures and configuration-only fusion without samples.
- Ruff and changed-module Pyright passed; configured Pyright has no errors and
  retains its existing optional `editdistance` warning. Diff whitespace passed.
- No paid requests, model downloads or changes to upper layers/search selection.
  Official embedding HTTP accounting was intercepted offline; account access,
  self-hosted endpoint authorization and local model execution remain unverified.

### Subgraph replacement verification (2026-11-26)

- The final locked wheel installation passed 526 tests with no skips, including
  15 new subgraph cases. No source directory or PYTHONPATH was used for execution.
- Focused graph, P2 and chunk regressions passed 133 tests before the final
  chunk-builder cleanup; the final wheel covers that cleanup as well.
- Shared and named inputs, repeated rows, passthrough outputs, missing shared
  results, invalid dependencies, group keys and deterministic assembly were
  checked against explicit expectations. Filter replacements ending in Map
  executed correctly; native chunk/header/model-change regressions also passed.
- Ruff, changed-module Pyright and diff whitespace checks passed. Configured
  Pyright has no errors, with its existing optional editdistance warning.
- In the subgraph batch, resource routing/accounting code was unchanged. The
  self-hosted binding patch was not applied; its test draft was moved to Trash rather
  than left as failing or skipped coverage. Official API behavior is retained.
- No paid calls, upper-layer or search-tree changes, commits or pushes.

### Runtime resource binding verification (2026-11-26)

- Following explicit user authorization, 19 new offline cases cover official,
  simulated local and simulated server routes, per-resource credentials, cache
  isolation, copied API audits, native chunk proposals, zero API charges, unknown
  usage, missing prices and exhausted budgets. Native SDK validation rejects
  missing usage for priced services before LiteLLM can replace it with zeros.
- The final locked wheel installation passed 545 tests, with no skips or source
  imports. Experiment configuration regressions separately passed 31 tests.
- An intermediate placement of binding initialization inside the output-format
  helper broke seven existing tests. Binding now occurs during runner setup,
  separately from format adaptation; the final wheel includes those regressions.
- Ruff, changed-module Pyright and diff checks passed. Configured Pyright has
  no errors and retains the existing optional `editdistance` warning.
- Real account access, server deployment and retrieval quality remain untested.
  No paid requests, model downloads, upper-layer/graph/search-tree changes,
  commits or pushes. Zero configured API charges are not a compute-cost estimate.
