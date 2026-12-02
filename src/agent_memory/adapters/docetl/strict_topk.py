"""Checked native TopK shared by direct execution and the exported graph."""

from collections.abc import Mapping
from copy import copy
from typing import Any

from docetl.operations.topk import TopKOperation


class _RankingAPI:
    """Check each decision before Rank can turn a parsing error into a valid ranking."""

    def __init__(self, api: Any, k: int, completion_kwargs: Mapping[str, Any], output: Mapping[str, Any]) -> None:
        self.api = api
        # In 0.3.0 gen_embedding returns the same priced response on a cache
        # hit, but calls _track_token_usage only after a provider request.
        self.embedding_api = copy(api)
        if hasattr(self.embedding_api, "_am_native_gen_embedding"):
            from am_docetl_runner.embeddings import rebind_embedding_api

            rebind_embedding_api(self.embedding_api)
        self.embedding_api._track_token_usage = self._charge_embedding
        self.k = k
        self.completion_kwargs = completion_kwargs
        self.output = output
        self.known_cost = 0.0
        self.unknown_calls = 0
        self.parsed: Any = None

    def _charge_embedding(self, model: str, response: Any) -> None:
        from litellm import completion_cost

        self.api._track_token_usage(model, response)
        # DocETL's cost helper silently converts pricing failures to zero.
        price = getattr(response, "_completion_cost", None)
        if price is None:
            try:
                price = completion_cost(completion_response=response)
            except Exception as exc:
                raise ValueError("sem_topk embedding cost is unavailable") from exc
        self.known_cost += price

    def gen_embedding(self, **kwargs: Any) -> Any:
        self.unknown_calls += 1
        response = self.embedding_api.gen_embedding(**kwargs)
        self.unknown_calls -= 1
        return response

    def call_llm(
        self, model: str, op: str, messages: list, schema: dict, **kwargs: Any
    ) -> Any:
        self.unknown_calls += 1
        kwargs["litellm_completion_kwargs"] = dict(self.completion_kwargs)
        # Native TopK drops output settings when constructing its inner Rank.
        if self.output:
            kwargs["op_config"] = {**kwargs["op_config"], "output": dict(self.output)}
        response = self.api.call_llm(model, op, messages, schema, **kwargs)
        price = response.total_cost
        if response.response is None and not price:
            raise ValueError("sem_topk received no ranking response or confirmed charge")
        if price is None:
            raise ValueError("sem_topk ranking cost is unavailable")
        self.known_cost += price
        self.unknown_calls -= 1
        self.parsed = self.api.parse_llm_response(response.response, schema)
        picks = self.parsed[0].get("top_picks") if len(self.parsed) == 1 else None
        # Bounds of the pinned Rank picky window, not indices in the full input.
        config = kwargs["op_config"]
        count = config.get("num_top_items_per_window", 3)
        step = max(1, self.k // max(1, config["rerank_call_budget"] - 1))
        width = min(
            self.k, max(count, int(step / (1 - config.get("overlap_fraction", 0.5))))
        )
        if (
            not isinstance(picks, list)
            or len(picks) != count
            or any(type(i) is not int or not 0 <= i < width for i in picks)
            or len(set(picks)) != count
        ):
            raise ValueError(f"sem_topk received invalid window picks: {picks!r}")
        return response

    def parse_llm_response(self, response: Any, schema: Any) -> Any:
        return self.parsed


class StrictTopK(TopKOperation):
    """Keep native ranking, but reject bad answers and report actual known charges."""

    def execute(self, input_data: list[dict], is_build: bool = False) -> tuple[list[dict], float]:
        if not input_data:
            return [], 0.0
        owner = self.runner
        api = _RankingAPI(owner.api, min(len(input_data), self.config["k"]),
                          self.config.get("litellm_completion_kwargs", {}),
                          self.config.get("output", {}))
        self.runner = copy(owner)
        self.runner.api = api
        try:
            ranked, _ = super().execute(input_data, is_build)
        except Exception as exc:
            # Both callers normally account for the returned cost; failures have no return.
            owner.total_cost += api.known_cost
            exc.add_note(
                f"sem_topk: known cost {api.known_cost}; calls with unknown cost {api.unknown_calls}"
            )
            raise
        finally:
            self.runner = owner
        return ranked, api.known_cost
