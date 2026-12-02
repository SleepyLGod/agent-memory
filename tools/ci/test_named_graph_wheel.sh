#!/usr/bin/env bash
# Run from the repository root. Only wheels and test fixtures enter the target environment.
set -euo pipefail
unset PYTHONPATH VIRTUAL_ENV
bash tools/ci/build_docetl_wheel.sh
work=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/am-graph-ci.XXXXXXXX")
echo "Named graph wheel acceptance: $work"
uv build --all-packages --wheel --out-dir "$work/dist"
config_py=$(uv python find 3.12)
docetl_wheel=$("$config_py" -c 'import tomllib
with open("pyproject.toml", "rb") as source:
    print(tomllib.load(source)["tool"]["uv"]["sources"]["docetl"]["path"])')
cp "$docetl_wheel" "$work/dist/"
docetl_artifact="dist/$(basename "$docetl_wheel")"
runner_version=$("$config_py" -c 'import tomllib
with open("packages/am-docetl-runner/pyproject.toml", "rb") as source:
    print(tomllib.load(source)["project"]["version"])')
runner_artifact="dist/am_docetl_runner-${runner_version}-py3-none-any.whl"
uv export --locked --extra named-graph --extra mem0 --no-emit-workspace --no-emit-package docetl --format requirements-txt \
    --output-file "$work/constraints.txt" --quiet
cp tests/{adapter_support,test_docetl_graph_settings,test_docetl_topk,test_docetl_pricing,test_docetl_moar_deepseek,test_docetl_moar_graph,test_docetl_moar_search,test_docetl_moar_directives,test_docetl_moar_fusion}.py tests/test_docetl_exported_*.py "$work/"
cp tests/{moar_test_support,policy_test_support}.py "$work/"
cp tests/{test_docetl_moar_evaluation,test_docetl_moar_budget,test_claude_topics_scoring,test_docetl_output_modes}.py "$work/"
cp tests/test_docetl_moar_chunking.py "$work/"
cp tests/test_docetl_maintenance.py "$work/"
cp tests/test_docetl_moar_resources.py "$work/"
cp tests/test_docetl_embedding_bindings.py "$work/"
cp tests/test_docetl_subgraph_replacement.py "$work/"
cp tests/test_docetl_moar_rewrites.py "$work/"
cp tests/test_docetl_moar_native_execution.py "$work/"
cp tests/test_compilation*.py "$work/"
cp tests/{test_docetl_claude_policy,test_docetl_mem0_policy,test_docetl_zep_facts}.py "$work/"
mkdir -p "$work/tests"
cp tests/{test_independent_grouping,test_stateful_maintenance,test_composable,test_sem_agg_batching}.py "$work/tests/"
mkdir -p "$work/tools/evaluation/moar_dataset/configs"
cp tools/evaluation/moar_dataset/*.py tools/evaluation/moar_dataset/README.md \
    "$work/tools/evaluation/moar_dataset/"
cp tools/evaluation/moar_dataset/configs/*.json "$work/tools/evaluation/moar_dataset/configs/"
cp tests/test_moar_dataset.py tests/test_claude_dataset*.py "$work/tests/"
cd "$work"
uv venv --no-project --python 3.12 venv
py="$work/venv/bin/python"
am=(dist/agent_memory-*.whl)
uv pip install --python "$py" --constraint constraints.txt "${am[0]}" "$docetl_artifact" pytest
export PYTHON_DOTENV_DISABLED=1 PYTHONNOUSERSITE=1 DOCETL_HOME_DIR="$work/docetl-home"
export HF_HUB_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True
"$py" -I -c 'from importlib.util import find_spec
from agent_memory import Log, Memory, compile
from agent_memory.adapters.docetl.adapter import DocetlAdapter
import pandas as pd
assert find_spec("am_docetl_runner") is None
class Plain(Memory):
    log = Log({"x": "integer"})
    view = log.assign(x=2)
adapter = DocetlAdapter()
assert compile(Plain, adapter=adapter) is adapter
q = Log({"x": "integer"}).assign(x=2).expr
assert DocetlAdapter().execute(q, {"log": pd.DataFrame({"x": [1]})}).iloc[0, 0] == 2'
# Mem0's local index uses fake vectors; no model weights are loaded.
uv pip install --python "$py" --constraint constraints.txt "${am[0]}[named-graph]" "$runner_artifact" qdrant-client
"$py" -I -c 'from am_docetl_runner import AdaptedDSLRunner'
"$py" -I -m pytest -q --junitxml=results.xml test_docetl_graph_settings.py \
    test_compilation.py test_compilation_queries.py test_compilation_policies.py test_compilation_maintenance.py \
    tests/test_independent_grouping.py tests/test_stateful_maintenance.py tests/test_composable.py \
    tests/test_moar_dataset.py tests/test_claude_dataset_scoring.py tests/test_claude_dataset_v2.py \
    test_docetl_topk.py \
    test_docetl_maintenance.py \
    test_docetl_pricing.py \
    test_docetl_moar_deepseek.py \
    test_docetl_output_modes.py \
    test_docetl_moar_graph.py \
    test_docetl_moar_search.py \
    test_docetl_moar_directives.py \
    test_docetl_moar_fusion.py \
    test_docetl_moar_native_execution.py \
    test_docetl_moar_chunking.py \
    test_docetl_moar_resources.py \
    test_docetl_embedding_bindings.py \
    test_docetl_subgraph_replacement.py \
    test_docetl_moar_rewrites.py \
    test_docetl_moar_evaluation.py \
    test_docetl_moar_budget.py \
    test_claude_topics_scoring.py \
    test_docetl_exported_relations.py \
    test_docetl_exported_sem_join.py \
    test_docetl_exported_multi_reduce.py \
    test_docetl_exported_count_windows.py \
    test_docetl_exported_windows.py \
    test_docetl_exported_rows.py \
    test_docetl_exported_inner_join.py::test_exported_inner_updates \
    test_docetl_exported_entity_merge.py::test_exported_entity_merge \
    test_docetl_exported_fact_merge.py::test_exported_fact_merge \
    test_docetl_exported_predicates.py::test_exported_predicate_contract \
    test_docetl_exported_topics.py
"$py" -I -c 'from xml.etree import ElementTree as ET
cases = ET.parse("results.xml").findall(".//testcase")
if not cases or any(case.find("skipped") is not None for case in cases):
    raise SystemExit("wheel acceptance must run all selected tests without skips")'
