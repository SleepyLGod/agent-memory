# DocETL initialization hooks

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

Base upstream commit: `953d0b3fe89794a7c745556480490ddb52435b65`.
Base `docetl/moar/MOARSearch.py` SHA-256:
`52ab3e0130e6c4bfaac25f223bb68f6b1090775715df8a391ec17392e320fb5f`.
Local distribution version: `0.3.0+am.2`.

`docetl-0.3.0-am.2.patch` is the complete cumulative patch. Apply it directly to
the pinned upstream base; no earlier patch or wheel is required. The superseded
`am.1` artifacts are archived outside this repository and are not part of delivery.
The companion runner is versioned `0.1.2` solely to pin this DocETL distribution;
this dependency metadata update does not change runner execution code.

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
`73f1f699511cdf7b46838c593c8996cea82d2fbf303345f244a05bf143ca7504`.
Reapplying the cumulative patch to a second clean base and rebuilding produced
the same wheel bytes. Offline regression coverage is in
`tests/test_docetl_moar_chunking.py`, including native generation and execution
for bracket-quoted chunk fields using canned model responses.

The generated wheel remains ignored in `wheels/` and locked by this repository. Installing AM outside this workspace
requires supplying this wheel along with the AM and runner wheels; it is not
published to an index.
