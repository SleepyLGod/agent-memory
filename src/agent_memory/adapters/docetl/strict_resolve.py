"""Native Resolve, with complete member recovery at the adapter boundary."""

from copy import deepcopy
from typing import Any

from docetl.operations.resolve import ResolveOperation
from docetl.operations.utils.validation import validate_output_types


class StrictResolve(ResolveOperation):
    """Keep native blocking and resolution; publish one aligned result per member."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Native Resolve uses role-specific models, then default_model, not config.model.
        self.default_model = self.config.get("model", self.default_model)

    def compare_pair(self, *args: Any, **kwargs: Any) -> tuple[bool, float, str]:
        answer, cost, prompt = super().compare_pair(*args, **kwargs)
        if type(answer) is not bool:
            raise ValueError(
                f"{self.config['name']}: comparison did not return a boolean"
            )
        return answer, cost, prompt

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        if not input_data:
            return [], 0.0
        schema = self.config["output"]["schema"]
        occupied = set(schema).union(*(row.keys() for row in input_data))
        identity = "__am_resolve_position"
        while identity in occupied:
            identity = f"_{identity}"
        partitions = self.config.get("am_resolve_partitions", [])
        groups: dict[tuple, list[dict]] = {}
        for position, row in enumerate(input_data):
            key = tuple(row[field] for field in partitions)
            groups.setdefault(key, []).append({**deepcopy(row), identity: position})
        answers: dict[int, dict] = {}
        cost = 0.0
        for records in groups.values():
            # DocETL 0.3.0 divides by the pair count before its singleton path.
            # A sole member already carrying the declared fields needs no resolution.
            results, charge = (
                (records, 0.0) if len(records) == 1 else super().execute(records)
            )
            cost += charge
            expected = {row[identity] for row in records}
            for result in results:
                position = result.get(identity)
                if (
                    type(position) is not int
                    or position not in expected
                    or position in answers
                ):
                    raise ValueError(
                        f"{self.config['name']}: invalid or duplicate member identity"
                    )
                if (
                    not schema.keys() <= result.keys()
                    or not validate_output_types(result, schema)[0]
                ):
                    raise ValueError(
                        f"{self.config['name']}: invalid resolution fields"
                    )
                answers[position] = {
                    **input_data[position],
                    **{field: result[field] for field in schema},
                }
            if not expected <= answers.keys():
                raise RuntimeError(
                    f"{self.config['name']}: resolution dropped input members"
                )
        return [answers[i] for i in range(len(input_data))], cost
