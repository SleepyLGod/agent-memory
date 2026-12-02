"""Shared partition preparation and membership publication."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from agent_memory.policy.grouping import GROUP_ID, RECORD_ID
from agent_memory.policy.logical import QueryExpr


def validate_memberships(
    rows: Sequence[Mapping[str, Any]],
    size: int,
    membership: str,
    C: int | None = None,
) -> tuple[list[int], list[int]]:
    """Reject incomplete, ambiguous or duplicated membership output."""
    seen: set[tuple[int, int]] = set()
    groups: set[int] = set()
    counts = [0] * size
    positions: list[int] = []
    group_numbers: list[int] = []
    for row in rows:
        index = row.get("record")
        group = row.get("group")
        if type(index) is not int or not 0 <= index < size:
            raise ValueError("grouping returned an unknown record")
        if type(group) is not int or group < 0:
            raise ValueError("grouping requires nonnegative integer group numbers")
        groups.add(group)
        pair = (index, group)
        if pair in seen:
            raise ValueError("grouping returned duplicate membership")
        seen.add(pair)
        counts[index] += 1
        positions.append(index)
        group_numbers.append(group)
    if any(count == 0 or (membership == "single" and count != 1) for count in counts):
        raise ValueError("grouping violates membership coverage or cardinality")
    if C is not None and len(groups) > C:
        raise ValueError("grouping returned more groups than target C")
    return positions, group_numbers


def membership_partitions(query: QueryExpr, source: pd.DataFrame) -> list[pd.DataFrame]:
    """Return the complete partitions required by the declared grouping."""
    if source.empty:
        return []
    if not source.index.is_unique:
        raise ValueError("grouping requires unique upstream occurrence identities")
    partitions = tuple(query.params["partition_by"])
    parts = (
        [
            part
            for _, part in source.groupby(
                list(partitions), dropna=False, sort=False, observed=True
            )
        ]
        if partitions
        else [source]
    )
    C = query.params.get("C")
    if C is not None and any(len(part) < C for part in parts):
        raise ValueError("semantic grouping partition has fewer records than target C")
    return parts


def membership_constraints(query: QueryExpr) -> str:
    """Describe the existing membership contract to either backend."""
    constraints = (
        "Return one row per membership, not one row per group. "
        "Use the supplied integer record numbers and nonnegative integer group numbers. "
        + (
            "Every record must have exactly one membership. "
            if query.params["membership"] == "single"
            else "Every record must have one or more memberships. "
        )
        + "No duplicate memberships or omitted records are allowed. "
    )
    C = query.params.get("C")
    if C is not None:
        constraints += (
            f"The target number of groups is {C}. Aim for {C} groups; "
            "fewer nonempty groups are allowed, but do not exceed the target. "
        )
    return constraints


def membership_records(query: QueryExpr, part: pd.DataFrame) -> list[dict[str, Any]]:
    """Number occurrences locally without changing their upstream identities."""
    return [
        {"record": index, "content": row}
        for index, row in enumerate(
            part.loc[:, list(query.params["input_cols"])].to_dict("records")
        )
    ]


def publish_memberships(
    query: QueryExpr,
    part: pd.DataFrame,
    rows: Sequence[Mapping[str, Any]],
    partition_number: int,
) -> pd.DataFrame:
    """Validate memberships and recover original rows, including duplicates."""
    positions, numbers = validate_memberships(
        rows, len(part), query.params["membership"], query.params.get("C")
    )
    members = part.take(positions).copy()
    members[RECORD_ID] = members.index.astype(str)
    identities = {
        group: json.dumps([partition_number, group]) for group in set(numbers)
    }
    members[GROUP_ID] = [identities[group] for group in numbers]
    return members
