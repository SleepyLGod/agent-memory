"""Keep native Map execution, but reject incomplete candidate results."""

from docetl.operations.map import MapOperation


class StrictMap(MapOperation):
    """Require the native one-output-per-input Map contract before publishing."""

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        if self.config.get("limit") is not None:
            raise ValueError("checked Map does not support an input limit")
        rows, cost = super().execute(input_data)
        # Native Map can return fewer rows after validation fails, without
        # raising. A later Reduce can hide that loss inside an otherwise valid group.
        if len(rows) != len(input_data):
            raise RuntimeError(
                f"{self.config['name']} returned {len(rows)} of {len(input_data)} rows: "
                "a map needs exactly one valid output per input row"
            )
        return rows, cost
