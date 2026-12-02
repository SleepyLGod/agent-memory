"""Model fields consumed by the native operations and AM strict implementations."""

from collections.abc import Iterator


def execution_model_fields(operation: dict) -> Iterator[tuple[dict, str]]:
    """Yield writable model fields, without changing the operation."""
    kind = operation["type"].removeprefix("am_")
    if kind == "parallel_map":
        for prompt in operation.get("prompts", []):
            yield prompt, "model"
    elif kind == "resolve":
        for role in ("comparison_model", "resolution_model"):
            yield operation, role
    elif kind == "equijoin":
        yield operation, "comparison_model"
    else:
        yield operation, "model"


def execution_models(operation: dict, default: str | None) -> set[str | None]:
    """Resolve effective models using the execution implementation's defaults."""
    kind = operation["type"].removeprefix("am_")
    # StrictResolve already supports a common model below its role overrides.
    fallback = operation.get("model", default) if kind == "resolve" else default
    result = set()
    for owner, key in execution_model_fields(operation):
        model = owner.get(key, fallback)
        # Native ParallelMap treats an empty subtask model as unspecified.
        result.add((model or fallback) if kind == "parallel_map" else model)
    return result
