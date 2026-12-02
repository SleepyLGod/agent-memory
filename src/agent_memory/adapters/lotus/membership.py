"""Full-partition semantic membership generation, without connectivity closure."""

import json

import pandas as pd

from agent_memory.policy.logical import ColumnSpec, QueryExpr
from agent_memory.adapters.membership import (
    membership_constraints,
    membership_partitions,
    membership_records,
    publish_memberships,
    validate_memberships,
)
from .context import LotusExecutionContext
from .json_output import strict_json_loads
from .structured import StructuredLMExecutor


def execute_memberships(
    query: QueryExpr, source: pd.DataFrame, context: LotusExecutionContext
) -> pd.DataFrame:
    """Generate and validate complete memberships before publishing any rows."""
    columns = list(query.params["columns"])
    if source.empty:
        return pd.DataFrame(columns=columns)
    parts = membership_partitions(query, source)
    C = query.params.get("C")
    context.configure()
    result: list[pd.DataFrame] = []
    output = tuple(
        ColumnSpec(name=name, description=description)
        for name, description in (
            ("record", "Integer record number from the input."),
            (
                "group",
                "Nonnegative integer identifying a group within this input.",
            ),
        )
    )
    for partition_number, part in enumerate(parts):
        records = membership_records(query, part)
        payload = pd.DataFrame(
            {"records": [json.dumps(records, ensure_ascii=False, default=str)]}
        )
        constraints = membership_constraints(query)

        def validate_output(raw: str) -> None:
            value = strict_json_loads(raw)
            if (
                not isinstance(value, dict)
                or set(value) != {"rows"}
                or not isinstance(value["rows"], list)
            ):
                raise ValueError("grouping requires a JSON object with a rows array")
            if any(
                not isinstance(row, dict) or set(row) != {"record", "group"}
                for row in value["rows"]
            ):
                raise ValueError("grouping rows require only record and group fields")
            validate_memberships(
                value["rows"], len(part), query.params["membership"], C
            )

        generated = StructuredLMExecutor(payload)(
            input_cols=("records",),
            output_cols=output,
            shape="array",
            instruction=(
                "Group the input records according to this criterion:\n"
                + str(query.params["instruction"]).replace("{", "{{").replace("}", "}}")
                + "\n\n"
                + constraints
                + "\nInput records: {records}"
            ),
            format_example={"record": 0, "group": 0},
            progress_bar_desc="Semantic grouping",
            model_kwargs={},
            structured_max_tokens=context.config.structured_max_tokens,
            structured_parse_retries=context.config.structured_parse_retries,
            structured_output_transport=context.config.structured_output_transport,
            operator="sem_groupby",
            output_validator=validate_output,
        )
        result.append(
            publish_memberships(
                query, part, generated.parsed_outputs[0], partition_number
            )
        )
    return pd.concat(result, ignore_index=True).loc[:, columns]
