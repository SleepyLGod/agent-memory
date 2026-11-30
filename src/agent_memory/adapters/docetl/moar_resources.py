"""Bind native chunk proposals to the embedding resources supplied by the caller."""

from collections.abc import Sequence
import json
from typing import Any, cast

from docetl.operations.sample import SampleOperation
from docetl.reasoning_optimizer.instantiate_schemas import (
    DocumentChunkingInstantiateSchema,
    DocumentChunkingTopKInstantiateSchema,
    SamplingConfig,
    TopKConfig,
)
from pydantic import BaseModel, Field, JsonValue, create_model, model_validator


def selection_model(op: dict) -> str | None:
    """Return the embedding model actually consumed by native selection."""
    if op["type"] == "topk" and op.get("method") in {"embedding", "llm_compare"}:
        return op.get("embedding_model") or TopKConfig.model_fields["embedding_model"].default
    if op["type"] == "sample" and op.get("method") in {"outliers", "top_embedding"}:
        return (op.get("method_kwargs") or {}).get("embedding_model") or TopKConfig.model_fields["embedding_model"].default
    if op["type"] == "resolve" and (
        op.get("blocking_threshold") is not None
        or not op.get("blocking_conditions") and not op.get("limit_comparisons")
    ):
        # Automatic blocking is data-dependent. Do not require embeddings for
        # small inputs, but check an explicitly proposed resource when present.
        return op.get("embedding_model")
    return None


def check_selection(op: dict, models: Sequence[str]) -> None:
    """Reject unavailable resources without changing the proposed computation."""
    model = selection_model(op)
    if model is not None and model not in models:
        raise ValueError(f"{op['name']}: embedding model {model!r} is not configured")


def chunk_schema(strategy: str, models: Sequence[str]) -> type[BaseModel]:
    """Specialize native proposal schemas without mutating their global definitions."""
    choices = tuple(models)
    methods = ["uniform", "first", "top_fts"]
    if choices:
        methods += ["outliers", "top_embedding"]

    class AvailableSampling(SamplingConfig):
        method: str = Field(default="uniform", json_schema_extra={"enum": cast(JsonValue, methods)})

        @model_validator(mode="after")
        def check_resources(self) -> Any:
            if self.method not in methods:
                raise ValueError(f"sampling method {self.method!r} is unavailable; choices: {methods}")
            options = json.loads(self.method_kwargs) if self.method_kwargs else {}
            if not isinstance(options, dict):
                raise ValueError("sample method_kwargs must be a JSON object")
            if self.method in {"outliers", "top_embedding"} and options.get("embedding_model") not in choices:
                raise ValueError(f"embedding_model must be one of {choices}")
            config = {"name": "chunk_sample", "type": "sample", "method": self.method,
                      "samples": self.samples, "method_kwargs": options,
                      "stratify_key": ["document"], "samples_per_group": self.samples_per_group}
            SampleOperation.schema.model_validate(config)
            check_selection(config, choices)
            return self

    topk_methods = ["fts", "embedding"] if choices else ["fts"]

    class AvailableTopK(TopKConfig):
        method: str = Field(..., json_schema_extra={"enum": cast(JsonValue, topk_methods)})
        embedding_model: str | None = Field(
            None, description="Required for embedding; choose an explicitly configured model.",
            json_schema_extra={"enum": [*choices, None]},
        )

        @model_validator(mode="after")
        def check_resources(self) -> Any:
            if self.method not in topk_methods:
                raise ValueError(f"embedding is not configured; choices: {topk_methods}")
            if self.method == "embedding" and self.embedding_model not in choices:
                raise ValueError(f"embedding_model must be one of {choices}")
            return self

    if strategy == "doc_chunking_topk":
        return create_model("AvailableChunkTopK", __base__=DocumentChunkingTopKInstantiateSchema,
                            topk_config=(AvailableTopK, ...))
    return create_model("AvailableChunkSampling", __base__=DocumentChunkingInstantiateSchema,
                        sampling_config=(AvailableSampling | None, None))
