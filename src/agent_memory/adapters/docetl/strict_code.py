"""Native Python operations with checked results, not an isolated executor."""

from copy import copy, deepcopy
from typing import Any, cast

from docetl.operations.code_operations import (
    CodeFilterOperation,
    CodeMapOperation,
    CodeReduceOperation,
    resolve_transform,
)
from docetl.operations.utils.validation import validate_output_types


class _CodeResults:
    """Keep native grouping and execution; check the declared return contract."""

    config: dict[str, Any]

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        transform = resolve_transform(self.config["code"])
        schema = self.config.get("output", {}).get("schema", {})
        identities = self.config.get("am_identity_fields", [])

        def checked(data: dict | list) -> Any:
            # Native code is trusted Python. Copy arguments only to preserve
            # shared input rows, not to isolate filesystem or network access.
            result = transform(deepcopy(data))
            if isinstance(self, CodeFilterOperation):
                if type(result) is not bool:
                    raise TypeError("code_filter must return a boolean")
                return result
            if not isinstance(result, dict):
                raise TypeError("code_map/code_reduce must return a dictionary")
            mapping = self.config.get("am_preprocessed_fields", {})
            source = data if isinstance(data, dict) else (data[0] if data else {})
            for key in identities:
                if key in result and result[key] != source[key]:
                    raise ValueError(f"code result changes input identity {key!r}")
            if mapping:
                # CodeMap returns updates, not a replacement row. Prepare copies
                # from that merged view without overwriting other consumers' data.
                merged = {**cast(dict, data), **result} if isinstance(self, CodeMapOperation) else result
                prepared = {target: merged[key] for key, target in mapping.items()}
                return {**{key: value for key, value in result.items() if key not in mapping}, **prepared}
            return result

        local = copy(self)
        local.config = {**self.config, "code": checked}
        rows, cost = super(_CodeResults, local).execute(deepcopy(input_data))  # type: ignore[misc]
        # Native Map retains input fields and Reduce supplies group keys.
        # Validate the published rows, not the transform's partial dictionary.
        for row in rows:
            if not schema.keys() <= row.keys():
                raise ValueError("code result lacks required output fields")
            valid, _ = validate_output_types(row, schema)
            if not valid:
                raise TypeError("code result has invalid output field types")
        return rows, cost


class StrictCodeMap(_CodeResults, CodeMapOperation):
    """Execute native CodeMap and preserve adapter-owned identities."""


class StrictCodeReduce(_CodeResults, CodeReduceOperation):
    """Execute native CodeReduce and validate its declared outputs."""


class StrictCodeFilter(_CodeResults, CodeFilterOperation):
    """Execute native CodeFilter without treating an invalid return as False."""
