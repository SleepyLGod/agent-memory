"""DocETL execution adapter."""

from typing import Any

from .adapter import DocetlAdapter
from .context import DEFAULT_DOCETL_MODEL, DocetlExecutionConfig

__all__ = ["DEFAULT_DOCETL_MODEL", "DocetlAdapter", "DocetlExecutionConfig", "MOAR"]


def __getattr__(name: str) -> Any:
    """Load optional offline-search dependencies only when requested."""
    if name == "MOAR":
        from .compiled import MOAR

        return MOAR
    raise AttributeError(name)
