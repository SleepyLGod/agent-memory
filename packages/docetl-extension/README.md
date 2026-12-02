# DocETL adapter extension

This local wheel extends DocETL 0.3.0 with an optional candidate factory and
`initialize_model_trials()`. Native defaults still run initialization during
construction; AM defers it until `search()` runs under its caller's budget.
The initialization loop, UCB, backpropagation and Pareto implementation are
unchanged. No installed `site-packages` files are patched.

Model-specific actions created by initialization are also entered in the existing
action statistics. This fixes the upstream missing-key error on a later expansion
without changing action selection or resetting previously recorded statistics.

Model-choice validation exposes `_current_models()` so AM can reuse its actual
operator model fields without copying the native generation or retry loop.
The native default still reads `model`; unifying mixed roles is not a no-op.
Generation errors propagate to the existing search handler instead of applying
an undefined or stale rewrite after a failed proposal.

The compression directive also uses its existing `instantiate_schema_type`
attribute instead of referring directly to the schema class. This lets AM
validate template inputs with the existing Jinja parser and validate generated
Python results at execution, rather than guessing dictionary keys from strings.
The native default schema and execution behavior are unchanged.

The regex Extract prompt now receives the `retrieval_context` variable already
computed by the native operation; previously its strict template rendering failed.

The shared native `MapOpConfig.validate_prompt_contains_input_key()` validator
parses the Jinja AST and accepts `Getattr` or `Getitem` access on `input`, including
bracket-quoted keys containing colons, dots, or spaces. Filters and control-flow
references are accepted; plain text, comments, raw blocks, string literals, and
bare `input` do not count as input-key access. Invalid Jinja raises a validation
error. This is a common schema fix, not a policy-specific bypass; other native
validators are unchanged.

The shared output-schema converter also accepts JSON Schema field definitions,
without changing the existing string shorthand. Native output validation uses
the existing `jsonschema` dependency for these definitions, retaining nested
types, nullability and constraints. This carries Agent-declared maintenance
state without stringifying it or narrowing the Agent API. No provider or
search algorithm is changed.
For JSON Schema fields the native parser leaves missing answers missing, rather
than inserting the legacy `"Not found"` text. Native validation can therefore
reject an omitted string-valued state as well as an omitted object or array.
String-shorthand parsing keeps its existing behavior.

The native gleaning loop reports a missing tool answer explicitly after recording
its usage and cost; it does not interpret text as a tool answer or retry it.
Its tool definition keeps `additionalProperties: false` inside `parameters`,
not on the function definition. This removes a misplaced duplicate field without
relaxing the answer schema or changing the review loop.
The runner uses its existing capability registration for the actual review model
as well as the main model. The verified Terra tool-choice capability keeps the
native `tool_choice="required"` parameter intact without changing LiteLLM.

The native `isolating_subtasks` directive uses the declared subtask `output_keys`
when no aggregation prompt is supplied. With aggregation it retains the original
intermediate fields and final Map. Both paths use the native ParallelMap schema
and execution; missing required output fields remain invalid.

Base upstream commit: `953d0b3fe89794a7c745556480490ddb52435b65`.
Base `docetl/moar/MOARSearch.py` SHA-256:
`52ab3e0130e6c4bfaac25f223bb68f6b1090775715df8a391ec17392e320fb5f`.
The API wrapper also has an optional instance-level `completion_overrides` map.
Normal answers, gleaning and log-probability calls select by their actual model.
Unbound models retain the native completion and explicit fallback routing. AM's
existing resource implementation installs only configured bindings; the native
prompt, parsing, review loop and accounting order are unchanged.

Local distribution version: `0.3.0+am.6`.

`docetl-0.3.0-am.6.patch` is the complete cumulative patch. Apply it directly to
the pinned upstream base; no earlier patch or wheel is required. Superseded
artifacts are not required to build this version.
The companion runner is versioned `0.1.6` to require this dependency. Generation
bindings are inherited by child runners, and configured resource identities
namespace answer-cache keys. Unconfigured cache keys and graph execution are unchanged.

From the AM repository root, build the dependency before installing or testing:

```sh
bash tools/ci/build_docetl_wheel.sh
uv sync --frozen --dev --extra named-graph
bash tools/ci/test_named_graph_wheel.sh
```

The shared build script fetches the pinned official upstream commit, applies the
cumulative patch in a temporary directory, and uses an isolated Python 3.12 build
environment with fixed build-tool versions. It verifies the wheel against
`uv.lock` before placing it at the configured dependency path. An existing wheel
must have the same hash; a mismatch fails without replacing it or changing the lock.
CI calls this same script before installation; wheel acceptance also calls it
when run on its own. There is no runtime download or installed-package patching.

To use an existing upstream Git checkout, supply its path explicitly:

```sh
UV_OFFLINE=1 bash tools/ci/build_docetl_wheel.sh /path/to/docetl-checkout
```

Offline builds require the pinned commit in that checkout, Python 3.12, and the
fixed build dependencies in the uv cache. Missing inputs fail rather than falling
back to another upstream version. Build directories are printed for inspection.

Wheel SHA-256:
`81ada13a529ee9304c574153854ae7f6e7bb614bf272d1c5a736b18b57f34bda`.
Offline regression coverage is in
`tests/test_docetl_moar_chunking.py`, including native generation and execution
for bracket-quoted chunk fields using canned model responses. Typed state and
full maintenance execution are covered in `tests/test_docetl_maintenance.py`.
`tests/test_docetl_output_modes.py` captures the actual Responses request for
Luna with Terra gleaning and checks completion, refinement, missing tool answers
and their costs. Its Chat Completions regression also checks that the native
review tool keeps `additionalProperties` only inside `parameters`.
`tests/test_docetl_moar_directives.py` generates and executes
subtasks with and without aggregation; missing final fields still fail. These
checks use simulated responses, not paid model calls.

On 2026-12-02, clean wheel acceptance rebuilt this dependency from the pinned
upstream source and passed all 1,133 tests without skips. It also checked default
installation without the optional runner. Model-bound completion regressions
cover direct/exported execution, native review, resource-specific cache keys,
and compiled-plan execution and restoration. No live model calls were made.

The generated wheel remains ignored in `wheels/` and locked by this repository. Installing AM outside this workspace
requires supplying this wheel along with the AM and runner wheels; it is not
published to an index.
