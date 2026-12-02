"""Check the configuration boundary between direct execution and exported graphs."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from agent_memory import Log, ZepMemory
from agent_memory.adapters.docetl.adapter import DocetlAdapter
from agent_memory.adapters.docetl.context import DocetlExecutionConfig


def _adapter(**settings) -> DocetlAdapter:
    return DocetlAdapter(
        model="openai/canned-model", config=DocetlExecutionConfig(**settings)
    )


@pytest.mark.parametrize("enabled", [False, True], ids=["fresh", "cached"])
@pytest.mark.parametrize("exported", [False, True], ids=["direct", "pipeline"])
def test_docetl_cache_does_not_require_litellm_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool, exported: bool,
) -> None:
    """Respect the existing DocETL switch without enabling a second cache."""
    import litellm
    from diskcache import Cache
    from adapter_support import canned_model

    runner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner
    monkeypatch.setattr(litellm, "cache", None)
    frame = pd.DataFrame({"text": ["alpha"]})
    query = Log({"text": "text"}).sem_map(
        instruction="Label this record", output_cols=["tag"],
    ).expr
    with Cache(str(tmp_path / "docetl-cache")) as cache, canned_model(map_answers={"tag": "A"}) as server:
        monkeypatch.setattr("docetl.operations.utils.api.cache", cache)
        adapter = _adapter(lm_api_base=server.base_url, enable_cache=enabled)
        config = adapter.export_pipeline(query)
        config["datasets"]["log"]["path"] = frame.to_dict("records")
        results = []
        for _ in range(2):
            result = (runner(config).run()[0] if exported else
                      adapter.execute(query, {"log": frame}).to_dict("records"))
            results.append(result)
        assert results == [[{"text": "alpha", "tag": "A"}]] * 2
        assert len(server.requests) == (1 if enabled else 2)
        assert litellm.cache is None


def test_export_and_candidate_accept_the_same_provider_parameters() -> None:
    from agent_memory.adapters.docetl.moar_calls import validate_parameters

    model = "openai/gpt-6-astra"
    options = {"reasoning_effort": "high", "max_tokens": 8000, "seed": None}
    validate_parameters(model, options)
    adapter = DocetlAdapter(model=model, config=DocetlExecutionConfig(
        litellm_completion_kwargs=options,
    ))
    config = adapter.export_pipeline(Log({"text": "string"}).sem_map(
        instruction="Summarize {text}", output_cols=["summary"],
    ).expr)
    assert all(op["litellm_completion_kwargs"] == options for op in config["operations"])


@pytest.mark.parametrize(
    "key,value",
    [
        ("api_key", "fake-secret"),
        ("extra_headers", {"Authorization": "fake-secret"}),
        ("vendor_option", {"key": "fake-secret"}),
        ("temperature", "fake-secret"),
        ("max_tokens", True),
        ("seed", 1.5),
        ("top_p", float("nan")),
    ],
)
def test_unsafe_model_settings_are_rejected_only_at_export(
    key: str, value: object
) -> None:
    adapter = _adapter(litellm_completion_kwargs={key: value})
    query = Log({"x": "integer"}).assign(x=2).expr
    assert adapter.execute(query, {"log": pd.DataFrame({"x": [1]})}).iloc[0, 0] == 2
    with pytest.raises(ValueError, match=key) as err:
        adapter.export_pipeline(query)
    assert "fake-secret" not in str(err.value)


def test_export_keeps_safe_settings_including_explicit_ranking() -> None:
    opts = {"temperature": 0.25, "top_p": 1, "max_tokens": 64, "seed": 7}
    plan = ZepMemory.differentiate_policy()
    (node,) = (
        n
        for n in plan.nodes.values()
        if n.query.op == "agg"
        and any(
            getattr(a, "output_col", None) == "mentions"
            for a in n.query.params["aggregates"]
        )
    )
    cfg = _adapter(litellm_completion_kwargs=opts).export_pipeline(
        node.maintenance_query
    )
    assert all(op["litellm_completion_kwargs"] == opts for op in cfg["operations"])
    (ranking,) = (op for op in cfg["operations"] if op["type"] == "am_join_rank")
    assert ranking["litellm_completion_kwargs"] == opts
    assert "max_threads" not in ranking
    assert all("max_threads" not in op for op in cfg["operations"])


def test_yaml_thread_limit_and_override(tmp_path: Path) -> None:
    runner = pytest.importorskip("am_docetl_runner").AdaptedDSLRunner
    cfg = _adapter(max_threads=3).export_pipeline(Log({"x": "integer"}).expr)
    path = tmp_path / "limits.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert runner.from_yaml(path)._native.max_threads == 3
    assert runner.from_yaml(path, max_threads=2)._native.max_threads == 2
    del cfg["max_threads"]
    assert runner(cfg)._native.max_threads == 1
    for invalid in (0, -1, True, 1.5, "3"):
        with pytest.raises(ValueError, match="positive integer"):
            runner({**cfg, "max_threads": invalid})
        with pytest.raises(ValueError, match="positive integer"):
            runner(cfg, max_threads=invalid)
