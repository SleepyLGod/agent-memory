"""Native chunk proposals preserve per-input answers across complete graphs."""

from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("am_docetl_runner")

from am_docetl_runner import AdaptedDSLRunner
from adapter_support import build_docetl_adapter, canned_model
from moar_test_support import expand, chunk_proposal
from agent_memory.adapters.docetl.context import DocetlExecutionConfig
from moar_test_support import offline as offline
from moar_test_support import query, reply, setup_search


@pytest.mark.parametrize(
    "prompt",
    [
        "Read {{ input.text }}",
        "Read {{ input['text'] }}",
        'Read {{ input["previous_messages:later"] }}',
        'Read {{ input["text.with.dot"] }}',
        'Read {{ input["key with spaces"] }}',
        "Read {{ input.text | upper }}",
        "Read {{ input['text.with.dot'] | default('') }}",
        "Read {{ input.document['body'] }}",
        "{% if input.text %}Read it{% endif %}",
        "{% for item in input['items'] %}{{ item }}{% endfor %}",
    ],
)
def test_native_map_prompt_accepts_input_access(prompt: str) -> None:
    from docetl.reasoning_optimizer.instantiate_schemas import MapOpConfig

    config = MapOpConfig(name="read", prompt=prompt, output_keys=["summary"])
    assert config.prompt == prompt


@pytest.mark.parametrize(
    "prompt",
    [
        "Summarize the document",
        "Read input.text",
        "Read {{ input }}",
        "Read {{ other.text }}",
        "Read {{ other.input.text }}",
        "{# {{ input.text }} #}",
        "{% raw %}{{ input.text }}{% endraw %}",
        "{{ '{{ input.text }}' }}",
    ],
)
def test_native_map_prompt_rejects_missing_input_access(prompt: str) -> None:
    from docetl.reasoning_optimizer.instantiate_schemas import MapOpConfig
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="must contain at least one"):
        MapOpConfig(name="read", prompt=prompt, output_keys=["summary"])


def test_native_map_prompt_rejects_invalid_jinja() -> None:
    from docetl.reasoning_optimizer.instantiate_schemas import MapOpConfig
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="Invalid Jinja template"):
        MapOpConfig(
            name="read", prompt="{{ input.text }}{% if %}", output_keys=["summary"]
        )


@pytest.mark.parametrize("strategy", ["doc_chunking", "doc_chunking_topk"])
@pytest.mark.parametrize("field", ["previous_messages:later", "text.with.dot"])
def test_chunk_literal_column_names(
    tmp_path: Path, field: str, strategy: str
) -> None:
    from agent_memory import Log

    rows = [{field: "alpha beta gamma", "id": 2**53 + 1}] * 2 + [
        {field: "", "id": 2**53 + 2}
    ]
    saved = deepcopy(rows)
    q = Log({field: "text", "id": "identity"}).sem_map(
        input_cols=[field], instruction="Summarize the supplied text", output_cols=["summary"]
    ).expr
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path, build_docetl_adapter(endpoint.base_url), q, strategy, rows
        )
        assert driver.simulate(driver.root)[0] >= 0
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        payload = chunk_proposal(strategy, field)
        if strategy == "doc_chunking":
            payload["sub_prompt"] = (
                "Read {{ input[" + json.dumps(field + "_chunk_rendered") + "] }}"
            )
        else:
            payload["reduce_prompt"] = (
                "{% for input in inputs %}{{ input[" + json.dumps(field + "_chunk")
                + "] }}{% endfor %}"
            )
        child = expand(driver, driver.root, strategy, [target], payload)
        assert driver.simulate(child)[0] >= 0, driver.failures
        assert scored[-1] == [{**row, "summary": "ok"} for row in rows]
        assert rows == saved
        split = next(op for op in child.op_dict.values() if op["type"] == "split")
        assert split["split_key"] == field
        consumer = next(op for op in child.op_dict.values() if op["type"] in {"gather", "topk"})
        chunks = next(v for name, v in child.operation_inputs.items()
                      if name.endswith("/" + consumer["name"]))
        for position, row in enumerate(rows):
            parts = [r for r in chunks if r[split["am_chunk_key"]] == position]
            assert parts and "".join(r[field + "_chunk"] for r in parts) == row[field]


@pytest.mark.parametrize("mode", ["tools", "structured_output"])
@pytest.mark.parametrize(
    "strategy,kind",
    [
        ("doc_chunking", "map"),
        ("doc_chunking", "composed"),
        ("doc_chunking_topk", "map"),
        ("doc_chunking_topk", "filter"),
    ],
)
def test_native_chunk_search(
    tmp_path: Path, strategy: str, kind: str, mode: str
) -> None:
    rows = [{"g": "A", "text": "alpha beta gamma", "id": 2**53 + 1}] * 2 + [
        {"g": "B", "text": "", "id": 3}
    ]
    with canned_model(map_answers={"summary": "ok", "keep_row": True}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url, model="openai/gpt-4o-mini",
                                 config=DocetlExecutionConfig(
                                     lm_api_base=endpoint.base_url,
                                     litellm_completion_kwargs={"seed": 11})),
            query(kind),
            strategy,
            rows,
        )
        from am_docetl_runner.outputs import with_output_mode
        from docetl.moar.search_utils import write_pipeline_yaml

        cfg = with_output_mode(driver.root.parsed_yaml, mode)
        write_pipeline_yaml(cfg, driver.root.yaml_file_path)
        driver.root = driver._candidate(driver.root.yaml_file_path)
        target = next(
            n
            for n, op in driver.root.op_dict.items()
            if op["type"] == ("filter" if kind == "filter" else "map")
        )
        original = deepcopy(driver.root.parsed_yaml)
        with (
            patch(
                "docetl.moar.MOARSearch.litellm.completion",
                return_value=reply({"directive": strategy, "operators": [target]}),
            ),
            patch(
                f"docetl.reasoning_optimizer.directives.{strategy}.completion",
                return_value=reply(chunk_proposal(strategy)),
            ),
        ):
            driver.search()
        assert not driver.failures, driver.failures
        assert len(scored) >= 2
        assert driver.root.parsed_yaml == original
        child = driver.root.children[0]
        assert all(
            op["output"]["mode"] == mode
            for op in child.op_dict.values()
            if op["type"] in {"map", "reduce"}
        )
        assert all(op["litellm_completion_kwargs"] == {"seed": 11}
                   for op in child.op_dict.values() if op["type"] in {"map", "reduce"})
        assert json.loads(Path(child.result_path).read_text()) == scored[0]
        from agent_memory.adapters.docetl.moar_graph import CandidateGraph

        cfg = CandidateGraph(child.parsed_yaml).executable()
        for table in cfg["datasets"].values():
            table["path"] = []
        before = len(endpoint.requests)
        assert AdaptedDSLRunner(cfg).run()[0] == []
        assert len(endpoint.requests) == before


@pytest.mark.parametrize("sampling", ["first", "uniform", "fts"])
def test_per_document_selection_and_order(tmp_path: Path, sampling: str) -> None:
    strategy = "doc_chunking_topk" if sampling == "fts" else "doc_chunking"
    rows = [
        {"g": "G", "text": "alpha beta gamma delta", "id": 2**53 + i} for i in (1, 2)
    ]
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, _ = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("map"),
            strategy,
            rows,
        )
        assert driver.simulate(driver.root)[0] >= 0
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        payload = chunk_proposal(strategy)
        if sampling == "fts":
            payload["topk_config"]["k"] = 2
        else:
            payload["sampling_config"] = {
                "method": sampling,
                "samples": 2,
                "samples_per_group": True,
                "random_state": 5,
            }
        child = expand(driver, driver.root, strategy, [target], payload)
        assert driver.simulate(child)[0] >= 0, driver.failures
        reduction = next(n for n, op in child.op_dict.items() if op["type"] == "reduce")
        records = next(
            v
            for name, v in child.operation_inputs.items()
            if name.endswith("/" + reduction)
        )
        split = next(op for op in child.op_dict.values() if op["type"] == "split")
        parent, order = split["am_chunk_key"], split["name"] + "_chunk_num"
        assert [r[parent] for r in records] == [0, 0, 1, 1]
        assert [r[order] for r in records] == sorted(
            [r[order] for r in records[:2]]
        ) + sorted([r[order] for r in records[2:]])


def test_chunk_header_model_chain_uses_current_inputs(tmp_path: Path) -> None:
    strategies = ["doc_chunking", "chunk_header_summary", "change_model_cost"]
    rows = [{"g": "G", "text": "alpha beta gamma delta", "id": 2**53 + 1}] * 2
    answers = {
        "summary": "ok",
        "headers": lambda raw: (
            [{"header": "Section", "level": 2}]
            if "gamma" in json.loads(raw)["messages"][-1]["content"]
            else [{"header": "Heading", "level": 1}]
        ),
        "text_summary": "CONDENSED",
    }
    with canned_model(map_answers=answers) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url, config=DocetlExecutionConfig(
                lm_api_base=endpoint.base_url, litellm_completion_kwargs={"seed": 11})),
            query("composed"),
            strategies[0],
            rows,
            strategies=strategies,
        )
        assert driver.simulate(driver.root)[0] >= 0
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        chunked = expand(
            driver,
            driver.root,
            "doc_chunking",
            [target],
            chunk_proposal("doc_chunking"),
        )
        assert driver.simulate(chunked)[0] >= 0, driver.failures
        pair = driver._pairs(chunked, "chunk_header_summary")[0]
        assert (pair[0], "chunk_header_summary") in driver._build_action_options(
            chunked, "acc"
        )
        header = expand(
            driver,
            chunked,
            "chunk_header_summary",
            list(pair),
            {
                "header_extraction_prompt": "Find headers in {{ input.text_chunk }}",
                "summary_prompt": "Summarize {{ input.text_chunk }}",
            },
        )
        before = len(endpoint.requests)
        assert all(op["litellm_completion_kwargs"] == {"seed": 11}
                   for op in header.op_dict.values() if op["type"] in {"map", "reduce", "parallel_map"})
        assert driver.simulate(header)[0] >= 0, driver.failures
        sent = endpoint.requests[before:]
        assert any("CONDENSED" in json.dumps(request) for request in sent)
        assert any("Heading" in json.dumps(request) for request in sent)
        split = next(op for op in header.op_dict.values() if op["type"] == "split")
        chunk_rows = next(
            v
            for name, v in header.operation_inputs.items()
            if name.endswith("/" + pair[1])
        )
        assert len(chunk_rows) == 4  # shared concat does not rerun its producer
        for kind in ("map", "reduce"):
            target = next(n for n, op in header.op_dict.items() if op["type"] == kind)
            changed = expand(
                driver,
                header,
                "change model cost",
                [target],
                {"model": "openai/canned-alternative"},
            )
            assert driver.simulate(changed)[0] >= 0, driver.failures
            assert changed.op_dict[target]["model"] == "openai/canned-alternative"
        assert len(scored) == 5
        assert all(result == scored[0] for result in scored)
        assert split["am_chunk_key"] in chunk_rows[0]


@pytest.mark.parametrize("bad", [None, 7])
def test_frozen_chunk_input_rejects_non_strings(tmp_path: Path, bad: object) -> None:
    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, _, _ = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("map"),
            "doc_chunking",
            [{"g": "G", "text": "alpha beta", "id": 1}],
        )
        assert driver.simulate(driver.root)[0] >= 0
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        child = expand(
            driver,
            driver.root,
            "doc_chunking",
            [target],
            chunk_proposal("doc_chunking"),
        )
        from agent_memory.adapters.docetl.moar_graph import CandidateGraph

        cfg = CandidateGraph(child.parsed_yaml).executable()
        for table in cfg["datasets"].values():
            table["path"][0]["text"] = bad
        before = len(endpoint.requests)
        with pytest.raises(ValueError, match="string"):
            AdaptedDSLRunner(cfg).run()
        assert len(endpoint.requests) == before


@pytest.mark.parametrize(
    "failure", ["missing", "duplicate", "unknown", "type", "field"]
)
def test_chunk_restoration_rejects_invalid_answers(failure: str) -> None:
    from agent_memory.adapters.docetl.chunks import restore_chunks

    source = [
        {"row": 0, "text": "same", "id": 2**53 + 1},
        {"row": 1, "text": "same", "id": 2**53 + 2},
    ]
    answers = [{"row": 1, "summary": "second"}, {"row": 0, "summary": "first"}]
    config = {"key": "row", "outputs": {"summary": "string"}}
    assert [r["summary"] for r in restore_chunks(source, answers, config)] == [
        "first",
        "second",
    ]
    if failure == "missing":
        answers.pop()
    elif failure == "duplicate":
        answers[1]["row"] = 1
    elif failure == "unknown":
        answers[0]["row"] = 9
    elif failure == "type":
        answers[0]["summary"] = None
    else:
        del answers[0]["summary"]
    with pytest.raises((ValueError, RuntimeError, KeyError)):
        restore_chunks(source, answers, config)


@pytest.mark.parametrize(
    "problem",
    ["embedding", "unsupported_sample", "lost_document", "bad_answer", "collision"],
)
def test_chunk_failures_are_not_scored(tmp_path: Path, problem: str) -> None:
    bad_answer = [False]
    strategy = "doc_chunking_topk" if problem == "embedding" else "doc_chunking"
    rows = [{"g": "G", "text": "alpha beta gamma", "id": i} for i in (1, 2)]
    with canned_model(
        map_answers={"summary": lambda _: None if bad_answer[0] else "ok"}
    ) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("map"),
            strategy,
            rows,
        )
        assert driver.simulate(driver.root)[0] >= 0
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        payload = chunk_proposal(strategy)
        if problem == "embedding":
            payload["topk_config"].update(
                method="embedding", embedding_model="unconfigured"
            )
        if problem == "unsupported_sample":
            payload["sampling_config"] = {"method": "outliers", "samples": 1}
        if problem == "lost_document":
            payload["sampling_config"] = {
                "method": "first",
                "samples": 1,
                "samples_per_group": False,
            }
        if problem in {"embedding", "unsupported_sample"}:
            with pytest.raises(Exception, match="failed|FTS|sampling"):
                expand(driver, driver.root, strategy, [target], payload)
            assert len(scored) == 1
            return
        child = expand(driver, driver.root, strategy, [target], payload)
        bad_answer[0] = problem == "bad_answer"
        if problem == "collision":
            from agent_memory.adapters.docetl.moar_graph import CandidateGraph

            cfg = CandidateGraph(child.parsed_yaml).executable()
            pack = next(
                op for op in cfg["operations"] if op.get("action") == "chunk_inputs"
            )
            for table in cfg["datasets"].values():
                table["path"][0][pack["key"]] = "business"
            # Map's public input projection may hide this column; test at its
            # actual frozen boundary, where generated fields must be fresh.
            from agent_memory.adapters.docetl.chunks import chunk_inputs

            with pytest.raises(ValueError, match="collide"):
                chunk_inputs([{pack["field"]: "text", pack["key"]: "business"}], pack)
        else:
            assert driver.simulate(child)[0] < 0
            assert driver.failures
            assert len(scored) == 1


def test_chunk_map_then_aggregation_other_columns(tmp_path: Path) -> None:
    from agent_memory import Log

    q = (
        Log({"body": "text", "bucket": "group", "identity": "id"})
        .sem_map(
            input_cols=["body"],
            instruction="Read {body}",
            output_cols=["summary"],
        )
        .group_by("bucket")
        .sem_agg(input_cols=["summary"], instruction="Combine", output_cols=["final"])
        .expr
    )
    with canned_model(map_answers={"summary": "ok", "final": "joined"}) as endpoint:
        driver, _, scored = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            q,
            "doc_chunking",
            [{"body": "alpha beta gamma", "bucket": "A", "identity": 2**53 + 1}] * 2,
        )
        assert driver.simulate(driver.root)[0] >= 0
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        child = expand(
            driver,
            driver.root,
            "doc_chunking",
            [target],
            chunk_proposal("doc_chunking", "body"),
        )
        assert driver.simulate(child)[0] >= 0, driver.failures
        assert scored == [[{"bucket": "A", "final": "joined"}]] * 2


def test_chunk_target_after_named_input_prefix(tmp_path: Path) -> None:
    from agent_memory.adapters.docetl.moar_graph import CandidateGraph
    from docetl.moar.search_utils import write_pipeline_yaml

    with canned_model(map_answers={"summary": "ok"}) as endpoint:
        driver, cfg, _ = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("map"),
            "doc_chunking",
            [{"g": "A", "text": "alpha beta gamma", "id": 2**53 + 1}],
        )
        target = next(n for n, op in driver.root.op_dict.items() if op["type"] == "map")
        steps = cfg["pipeline"]["steps"]
        step = next(s for s in steps if target in s["operations"])
        prefix = next(s for s in steps if s["name"] == step["input"])
        step.pop("input")
        step["inputs"] = prefix["inputs"]
        step["operations"] = [*prefix["operations"], *step["operations"]]
        steps.remove(prefix)
        path = tmp_path / "coalesced.yaml"
        write_pipeline_yaml(cfg, str(path))
        driver.root = driver._candidate(str(path))
        assert driver.simulate(driver.root)[0] >= 0, driver.failures
        child = expand(
            driver,
            driver.root,
            "doc_chunking",
            [target],
            chunk_proposal("doc_chunking"),
        )
        assert driver.simulate(child)[0] >= 0, driver.failures
        CandidateGraph(child.parsed_yaml).executable()


def test_chunk_answer_retains_join_selection_contract() -> None:
    from agent_memory.adapters.docetl.chunks import restore_chunks
    from agent_memory.adapters.docetl.sem_join import (
        CANDIDATE_IDS_COLUMN,
        LEFT_ID_COLUMN,
        SELECTED_COLUMN,
    )

    source = [{"row": 0, LEFT_ID_COLUMN: 7, CANDIDATE_IDS_COLUMN: [2, 4]}]
    cfg = {"key": "row", "outputs": {SELECTED_COLUMN: "list[string]"}, "ranking_k": 1}
    assert (
        restore_chunks(source, [{"row": 0, SELECTED_COLUMN: []}], cfg)[0][
            SELECTED_COLUMN
        ]
        == []
    )
    with pytest.raises(ValueError, match="not a candidate"):
        restore_chunks(source, [{"row": 0, SELECTED_COLUMN: ["3"]}], cfg)


@pytest.mark.parametrize("verdict", [False, None])
def test_chunk_filter_false_is_not_invalid(
    tmp_path: Path, verdict: bool | None
) -> None:
    answer: list[bool | None] = [True]
    with canned_model(map_answers={"keep_row": lambda _: answer[0]}) as endpoint:
        driver, _, _ = setup_search(
            tmp_path,
            build_docetl_adapter(endpoint.base_url),
            query("filter"),
            "doc_chunking_topk",
            [{"g": "G", "text": "alpha beta", "id": 1}],
        )
        assert driver.simulate(driver.root)[0] >= 0
        target = next(
            n for n, op in driver.root.op_dict.items() if op["type"] == "filter"
        )
        child = expand(
            driver,
            driver.root,
            "doc_chunking_topk",
            [target],
            chunk_proposal("doc_chunking_topk"),
        )
        scored = []

        def score(path: str) -> dict:
            scored.append(json.loads(Path(path).read_text()))
            return {"exact": 0.25}

        driver._evaluate_file = score
        answer[0] = verdict
        cost, quality = driver.simulate(child)
        if verdict is False:
            assert cost >= 0 and quality == 0.25 and scored == [[]]
        else:
            assert cost < 0 and not scored
