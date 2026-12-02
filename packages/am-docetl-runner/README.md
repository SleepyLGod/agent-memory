# Running exported AM graphs

From the agent-memory repository, install the optional runner with the locked
environment:

```sh
bash tools/ci/build_docetl_wheel.sh
uv sync --locked --extra named-graph
```

Bind the exported graph's input datasets before running it. For a saved YAML
with its datasets already bound:

```python
from am_docetl_runner import AdaptedDSLRunner

runner = AdaptedDSLRunner.from_yaml("pipeline.yaml")
rows, seconds = runner.run()
```

For a bound configuration dictionary, use `AdaptedDSLRunner(config)` instead.
The graph carries the adapter's thread limit; older graphs default to one thread.
Pass `max_threads=N` to override it at execution time. Export validates completion
parameters through the configured provider; credentials, endpoints and answer
protocol overrides are not candidate generation parameters. Supply provider credentials
through the runtime environment, not completion parameters in an exported graph.
Each run reads its own datasets and computes shared steps once. The runner
uses the local DocETL `0.3.0+am.6` wheel for operation execution and cost accounting. It does not
replace `docetl.runner.DSLRunner` or change AM's default adapter.

Optional `model_deployments` use the existing LiteLLM deployment format to bind
generation models to explicit services. Main and review calls resolve separately;
child runners inherit the same bindings. Credentials remain environment references.
Resource identities separate answer-cache entries; unconfigured routes and cache
keys are unchanged. Bindings do not introduce fallback models or change prompts.

For installation outside the checkout, include the versioned dependency wheel,
build both local wheels and export
the third-party pins:

```sh
bash tools/ci/build_docetl_wheel.sh
uv build --all-packages --wheel --out-dir dist
cp packages/docetl-extension/wheels/docetl-0.3.0+am.6-py3-none-any.whl dist/
uv export --locked --no-dev --no-emit-workspace --no-emit-package docetl --extra named-graph -o dist/constraints.txt
```

Install those wheels in the target environment with
`uv pip install --constraint dist/constraints.txt dist/agent_memory-0.0.1-py3-none-any.whl dist/am_docetl_runner-0.1.6-py3-none-any.whl dist/docetl-0.3.0+am.6-py3-none-any.whl`.
The dependency patch and its base commit are documented in
`packages/docetl-extension/README.md`; the local version is not published remotely.
