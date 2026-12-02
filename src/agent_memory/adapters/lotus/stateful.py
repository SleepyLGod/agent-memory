"""LOTUS model calls for the shared state-maintenance algorithm."""

from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd

from agent_memory.adapters.stateful import execute_stateful as maintain
from .context import LotusExecutionContext
from .structured import execute_schema_lm


def execute_stateful(
    plan: Any,
    inputs: Mapping[str, Any],
    execute: Callable[..., Any],
    context: LotusExecutionContext,
) -> pd.DataFrame:
    """Execute typed maintenance with LOTUS's existing generation settings."""

    def generate(**kwargs: Any) -> dict[str, Any]:
        context.configure()
        return execute_schema_lm(
            **kwargs,
            config=context.config,
            max_retries=context.config.maintenance_parse_retries,
        )

    return maintain(plan, inputs, execute, generate)
