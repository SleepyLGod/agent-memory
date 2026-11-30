"""Checked native candidate operations and deterministic row transforms."""

from contextvars import ContextVar
from copy import copy
from typing import Any

from docetl.operations.base import BaseOperation
from docetl.operations.extract import ExtractOperation
from docetl.operations.map import ParallelMapOperation
from docetl.operations.utils import lookup_field
from docetl.operations.utils.validation import validate_output_types


_LINE_COUNT: ContextVar[int | None] = ContextVar("extract_line_count", default=None)
_EXTRACT_SCHEMA = {"line_ranges": "list[{start_line: int, end_line: int}]"}


class _CheckedResponses:
    """Validate at native parsing, before native code can substitute an empty value."""

    def __init__(self, api: Any) -> None:
        self._api = api

    def __getattr__(self, name: str) -> Any:
        return getattr(self._api, name)

    def call_llm(self, *args: Any, **kwargs: Any) -> Any:
        if _LINE_COUNT.get() is not None:
            # DocETL 0.3.0 quotes these schema keys; its parser retains the quotes
            # as field names, although extraction consumes unquoted names.
            kwargs["output_schema"] = _EXTRACT_SCHEMA
        return self._api.call_llm(*args, **kwargs)

    def parse_llm_response(self, response: Any, schema: dict, **kwargs: Any) -> list:
        if _LINE_COUNT.get() is not None:
            schema = _EXTRACT_SCHEMA
        result = self._api.parse_llm_response(response, schema=schema, **kwargs)
        if not isinstance(result, list) or len(result) != 1:
            raise RuntimeError("expected one structured answer")
        answer = result[0]
        if not isinstance(answer, dict) or not schema.keys() <= answer.keys():
            raise RuntimeError("answer has missing required fields")
        valid, _ = validate_output_types(answer, schema)
        if not valid:
            raise RuntimeError("answer has invalid field types")
        count = _LINE_COUNT.get()
        if count is not None:
            for bounds in answer["line_ranges"]:
                if (
                    not {"start_line", "end_line"} <= bounds.keys()
                    or type(bounds["start_line"]) is not int
                    or type(bounds["end_line"]) is not int
                    or not 1 <= bounds["start_line"] <= bounds["end_line"] <= count
                ):
                    raise RuntimeError("invalid extraction line range")
        return result


class StrictParallelMap(ParallelMapOperation):
    """Use native parallel requests and row assembly, with strict response parsing."""

    def __init__(self, runner: Any, *args: Any, **kwargs: Any) -> None:
        local = copy(runner)
        local.api = _CheckedResponses(runner.api)
        super().__init__(local, *args, **kwargs)

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        if self.config.get("am_fresh_outputs") and any(
            self.config["output"]["schema"].keys() & row.keys() for row in input_data
        ):
            raise ValueError("generated parallel output collides with input columns")
        rows, cost = super().execute(input_data)
        if len(rows) != len(input_data):
            raise RuntimeError("parallel_map must answer every input row")
        return rows, cost


class StrictExtract(ExtractOperation):
    """Keep native extraction, rejecting invalid answers rather than hiding errors."""

    def __init__(self, runner: Any, config: dict, *args: Any, **kwargs: Any) -> None:
        local = copy(runner)
        local.api = _CheckedResponses(runner.api)
        super().__init__(local, {**config, "skip_on_error": False}, *args, **kwargs)

    def _execute_line_number_strategy(self, item: dict, doc_key: str) -> tuple:
        value = lookup_field(item, doc_key)
        if not isinstance(value, str):
            raise ValueError("extraction requires a string document")
        token = _LINE_COUNT.set(
            len(self._reformat_text_with_line_numbers(value).splitlines())
        )
        try:
            return super()._execute_line_number_strategy(item, doc_key)
        finally:
            _LINE_COUNT.reset(token)

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        rows, cost = super().execute(input_data)
        expected = len(input_data[:self.config.get("limit")])
        if len(rows) != expected:
            raise RuntimeError("extract must preserve every input row")
        return rows, cost


class CandidateTransform(BaseOperation):
    """Execute fixed head/tail and boolean transforms, never supplied Python code."""

    class schema(BaseOperation.schema):
        action: str
        field: str
        output_field: str | None = None
        head_words: int = 1
        tail_words: int = 0

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        cfg = self.config
        field = cfg["field"]
        if cfg["action"] == "boolean_filter":
            for row in input_data:
                if field not in row or type(row[field]) is not bool:
                    raise RuntimeError("filter decision must be an explicit boolean")
            return [
                {k: v for k, v in row.items() if k != field}
                for row in input_data
                if row[field]
            ], 0.0
        if cfg["action"] != "head_tail":
            raise ValueError("unknown candidate transform")
        head, tail = cfg["head_words"], cfg["tail_words"]
        if type(head) is not int or head <= 0 or type(tail) is not int or tail < 0:
            raise ValueError("head/tail lengths must be positive/nonnegative integers")
        rows = []
        for row in input_data:
            value = row[field]
            if not isinstance(value, str):
                raise ValueError("head/tail requires a string document")
            words = value.split()
            if len(words) > head + tail:
                value = " ".join(words[:head])
                if tail:
                    value += " ... " + " ".join(words[-tail:])
            rows.append({**row, cfg["output_field"]: value})
        return rows, 0.0
