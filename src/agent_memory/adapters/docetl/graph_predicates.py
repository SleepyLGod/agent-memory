"""DocETL entry points for AM's checked predicates in exported pipelines."""

from operator import itemgetter
from typing import Any

from .reserved import INDEX_KEY
from .sem_join import LEFT_ID_COLUMN, RIGHT_ID_COLUMN
from .strict import strict_equijoin, strict_filter


class GraphFilter(strict_filter(index_key=INDEX_KEY)):
    """Reject decision-field collisions before the native filter can overwrite data."""

    def execute(self, input_data: list[dict], is_build: bool = False) -> tuple[list[dict], float]:
        if any(self._filter_key in row for row in input_data):
            raise ValueError(f"filter decision field collides with input: {self._filter_key}")
        return super().execute(input_data, is_build=is_build)


class GraphEquijoin(
    strict_equijoin(left_id_key=LEFT_ID_COLUMN, right_id_key=RIGHT_ID_COLUMN)
):
    """Unpack the graph's named inputs; native Equijoin still executes the join."""

    def execute(
        self, inputs: dict[str, list[dict[str, Any]]]
    ) -> tuple[list[dict], float]:
        if not inputs["left"] or not inputs["right"]:
            return [], 0.0
        rows, cost = super().execute(inputs["left"], inputs["right"])
        # Normalize native completion order before (never after) per-left ranking.
        return sorted(rows, key=itemgetter(LEFT_ID_COLUMN, RIGHT_ID_COLUMN)), cost
