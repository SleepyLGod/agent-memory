"""Prepare existing execution backends before accepting application data."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .planner.differential_policy import DifferentiatedPolicy, PolicyDifferentiator
from .planner.rules import DifferentialRules

if TYPE_CHECKING:
    from .api import Memory
    from .storage.deployment import StorageDeployment


def compile_policy(
    policy: type[Memory], storage: StorageDeployment | None = None,
    *, rules: DifferentialRules | None = None,
) -> DifferentiatedPolicy:
    """Use the same logical compilation for preparation and Memory construction."""
    if storage is None:
        return policy.differentiate_policy(rules=rules)
    return PolicyDifferentiator(rules=rules).differentiate(
        policy.spec(), statements=storage.statements,
    )


def compile(
    policy: type[Memory], *, adapter: Any, storage: StorageDeployment | None = None,
    optimization: Any = None,
    rules: DifferentialRules | None = None,
) -> Any:
    """Prepare a backend; only an explicitly supplied optimizer may run a search."""
    logical = compile_policy(policy, storage, rules=rules)
    if optimization is None:
        return adapter
    # Optional backend dependencies are not required to import AM or use LOTUS.
    from .adapters.docetl.adapter import DocetlAdapter
    from .adapters.docetl.compiled import MOAR, prepare

    if not isinstance(optimization, MOAR) or not isinstance(adapter, DocetlAdapter):
        raise TypeError("MOAR compilation requires a DocetlAdapter and MOAR configuration")
    return prepare(logical, adapter, optimization)
