"""Grouping primitives shared by execution backends."""

from __future__ import annotations

from collections.abc import Sequence
import re

from agent_memory.policy.logical import ColumnSpec


PAIRWISE_PLACEHOLDER_PATTERN = re.compile(
    r"(?<!\{)\{([A-Za-z_][A-Za-z0-9_]*)(?::(left|right))?\}(?!\})"
)


def lower_pairwise_grouping_instruction(
    instruction: str,
    *,
    input_cols: Sequence[str],
) -> str:
    """Lower semantic-key placeholders for a two-row grouping predicate."""

    available = {str(column) for column in input_cols}

    def replace(match: re.Match[str]) -> str:
        column, side = match.groups()
        if side is not None:
            raise ValueError(
                "sem_groupby instructions describe one semantic key and cannot use "
                f"side-qualified placeholder {match.group(0)!r}"
            )
        if column not in available:
            raise ValueError(
                f"unknown sem_groupby input column placeholder: {column!r}; "
                f"available columns are {sorted(available)}"
            )
        return column

    return PAIRWISE_PLACEHOLDER_PATTERN.sub(replace, instruction)


def labeled_groupby_instruction(
    instruction: str,
    labels: Sequence[ColumnSpec],
    label_col: str,
) -> str:
    """Append the closed-world label set to a semantic groupby instruction."""

    label_lines = "\n".join(
        f"- {label.name}: {label.description or label.name}"
        for label in labels
    )
    return (
        f"{instruction}\n\n"
        f"Assign each row to exactly one declared label and put it in {label_col}.\n"
        "Declared labels:\n"
        f"{label_lines}\n"
        "Return only one of the declared label names. Do not invent labels. "
        "If an 'other' bucket is needed, it must be declared as a label."
    )


class UnionFind:
    """Small deterministic union-find for semantic groups."""

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, value: int) -> int:
        """Return the canonical root for a value."""

        parent = self._parent[value]
        if parent != value:
            self._parent[value] = self.find(parent)
        return self._parent[value]

    def union(self, left: int, right: int) -> None:
        """Merge two sets while preserving the smaller root."""

        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        root = min(left_root, right_root)
        other = max(left_root, right_root)
        self._parent[other] = root
