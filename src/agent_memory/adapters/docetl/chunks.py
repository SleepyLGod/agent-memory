"""Native chunk operations with explicit source identity and result restoration."""

from copy import copy, deepcopy
from typing import Any, cast
from uuid import uuid4

import pandas as pd
from docetl.operations.sample import SampleOperation
from docetl.operations.split import SplitOperation
from docetl.operations.topk import TopKOperation
from docetl.operations.utils.validation import validate_output_types

from .records import require_one_record_per_row, source_positions
from .pricing import CostAudit
from .sem_join import CANDIDATE_IDS_COLUMN, LEFT_ID_COLUMN, SELECTED_COLUMN, _selection


def chunk_inputs(rows: list[dict], config: dict) -> list[dict]:
    """Retain original values while allocating one local identity per input."""
    reserved = set(config["reserved"])
    field = config["field"]
    for row in rows:
        if reserved & row.keys():
            raise ValueError("chunk fields collide with input columns")
        if field not in row or not isinstance(row[field], str):
            raise ValueError("chunking requires a present string field in every row")
    return [{**deepcopy(row), config["key"]: i} for i, row in enumerate(rows)]


def restore_chunks(source: list[dict], answers: list[dict], config: dict) -> list[dict]:
    """Validate complete answers before restoring source order and declared writes."""
    key = config["key"]
    frame = pd.DataFrame(index=range(len(source)))
    require_one_record_per_row(frame, answers, op="chunking", index_key=key)
    indexed = dict(
        zip(source_positions(frame, answers, index_key=key), answers, strict=True)
    )
    result = []
    for i, original in enumerate(source):
        answer = indexed[i]
        if not validate_output_types(answer, config["outputs"])[0]:
            raise ValueError("chunk answer has missing fields or invalid types")
        row = {k: deepcopy(v) for k, v in original.items() if k != key}
        row.update({k: answer[k] for k in config["outputs"]})
        if "ranking_k" in config:
            row[SELECTED_COLUMN] = [
                str(v)
                for v in _selection(
                    row,
                    original[CANDIDATE_IDS_COLUMN],
                    left_id=original[LEFT_ID_COLUMN],
                    k=config["ranking_k"],
                )
            ]
        result.append(row)
    return result


class CheckedSplit(SplitOperation):
    """Keep native token splitting, retaining an empty document as one empty chunk."""

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        key = self.config["am_chunk_key"]
        field = self.config["split_key"]
        for row in input_data:
            if not isinstance(row.get(field), str):
                raise ValueError("chunking requires string input")
        if not input_data:
            return [], 0.0
        # Split treats split_key as a Jinja path, whereas AM columns are literal
        # names. Isolate its input; keep its generated keys out of the query.
        native = copy(self)
        native.config = {**self.config, "split_key": "text"}
        chunks, cost = SplitOperation.execute(
            native, [{"text": row[field], "position": i} for i, row in enumerate(input_data)]
        )
        rows = [
            {
                **input_data[chunk["position"]],
                f"{field}_chunk": chunk["text_chunk"],
                f"{self.name}_id": chunk[f"{self.name}_id"],
                f"{self.name}_chunk_num": chunk[f"{self.name}_chunk_num"],
            }
            for chunk in chunks
        ]
        for item in input_data:
            if item[field] == "":
                rows.append(
                    {
                        **item,
                        f"{field}_chunk": "",
                        f"{self.name}_id": str(uuid4()),
                        f"{self.name}_chunk_num": 1,
                    }
                )
        rows.sort(key=lambda r: (r[key], r[f"{self.name}_chunk_num"]))
        return rows, cost


def _in_document_order(rows: list[dict], config: dict) -> list[dict]:
    parent, position = config["am_chunk_order"]
    return sorted(rows, key=lambda row: (row[parent], row[position]))


class _SelectionCost:
    """Count every native embedding call, including a second cross-group pass."""

    def __init__(self, runner: Any, *args: Any, **kwargs: Any) -> None:
        local = copy(runner)
        local.api = copy(runner.api)
        if hasattr(local.api, "_am_native_gen_embedding"):
            from am_docetl_runner.embeddings import rebind_embedding_api

            rebind_embedding_api(local.api)
        self._selection_cost = CostAudit(local.api)
        cast(Any, super()).__init__(local, *args, **kwargs)

    def execute(self, input_data: list[dict], is_build: bool = False) -> tuple[list[dict], float]:
        before = self._selection_cost.known_cost
        rows, _ = cast(Any, super()).execute(input_data, is_build=is_build)
        if not self._selection_cost.complete:
            raise ValueError("selection embedding cost is unavailable")
        return rows, self._selection_cost.known_cost - before


class ChunkSample(_SelectionCost, SampleOperation):
    """Use native selection, then restore document order for order-sensitive Reduce."""

    def execute(
        self, input_data: list[dict], is_build: bool = False
    ) -> tuple[list[dict], float]:
        rows, cost = super().execute(input_data, is_build=is_build)
        return _in_document_order(rows, self.config), cost


class ChunkTopK(_SelectionCost, TopKOperation):
    """Use native per-document selection, without the LLM ranking answer parser."""

    def execute(
        self, input_data: list[dict], is_build: bool = False
    ) -> tuple[list[dict], float]:
        rows, cost = super().execute(input_data, is_build=is_build)
        return _in_document_order(rows, self.config), cost
