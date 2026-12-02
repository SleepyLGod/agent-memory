"""Execute AM's exported named graphs on the pinned DocETL runtime."""

from copy import deepcopy
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from docetl.containers import OpContainer, StepBoundary
from docetl.runner import DSLRunner
from docetl.utils import load_config

from .graph import ordered_steps
from .outputs import configure_execution_api, validate_output_modes
from .embeddings import configure_embeddings


class _RecordedInput(OpContainer):
    def _execute_and_track(
        self, input_data: list | dict, input_len: int, is_build: bool
    ) -> tuple:
        sink = self.kwargs.get("input_records")
        if sink is not None:
            sink[self.name] = deepcopy(input_data)
        return super()._execute_and_track(input_data, input_len, is_build)


class _NamedInputs(_RecordedInput):
    def _pull_children(
        self, is_build: bool = False, sample_size_needed: int | None = None
    ) -> tuple:
        inputs, cost, logs = {}, 0.0, ""
        for port, child in zip(self.kwargs["ports"], self.children, strict=True):
            rows, spent, log = child.next(is_build, sample_size_needed)
            inputs[port] = rows
            cost += spent
            logs += log
        if cast(dict, self.config)["type"] == "equijoin":
            inputs = {f"{port}_data": rows for port, rows in inputs.items()}
        return inputs, sum(map(len, inputs.values())), cost, logs


class _SharedResult(StepBoundary):
    def next(
        self, is_build: bool = False, sample_size_needed: int | None = None
    ) -> tuple:
        # DSLRunner.load() resets datasets for every run; failed steps never publish.
        if self.step_name in self.runner.datasets:
            return self.runner.datasets[self.step_name].load(), 0.0, ""
        # The native signature says int, but its default and runtime accept None.
        return super().next(is_build, sample_size_needed)  # pyright: ignore[reportArgumentType]


class AdaptedDSLRunner:
    """Execute explicit dependencies and native operation sequences with shared results."""

    def __init__(
        self,
        config: dict,
        *,
        max_threads: int | None = None,
        capture_inputs: bool = False,
        on_api: Callable[[Any], None] | None = None,
    ) -> None:
        config = deepcopy(config)
        if config.get("named_graph") is not True:
            raise ValueError("expected an exported named_graph pipeline")
        if max_threads is None:
            max_threads = config.get("max_threads", 1)
        if type(max_threads) is not int or max_threads < 1:
            raise ValueError("max_threads must be a positive integer")
        pipeline = config["pipeline"]
        if pipeline.get("output", {}).get("intermediate_dir"):
            raise ValueError("named graphs do not support disk checkpoints")
        if not pipeline["steps"]:
            raise ValueError("named graph has no steps")
        if "__empty__" in config["datasets"]:
            raise ValueError("__empty__ is reserved by the DocETL dataset loader")
        self.config = config
        self._capture_inputs = capture_inputs
        self._on_api = on_api
        self._parent_records: tuple[dict, str] | None = None
        self.operation_inputs: dict[str, list[dict] | dict[str, list[dict]]] = {}
        records = self.operation_inputs if capture_inputs else None
        steps = ordered_steps(config)
        validate_output_modes(config)
        # Give DocETL the real datasets and operations, but not a sequence of
        # steps that its stock builder would incorrectly interpret as a chain.
        native = self._native = DSLRunner(
            {**config, "pipeline": {**pipeline, "steps": []}}, max_threads=max_threads
        )
        configure_execution_api(native.api)
        configure_embeddings(native.api)
        if on_api is not None:
            on_api(native.api)
        native.am_child_runner = self.child  # type: ignore[attr-defined]
        sources: dict[str, OpContainer] = {}
        for name in config["datasets"]:
            sources[name] = OpContainer(
                f"inputs/{name}",
                native,
                {"name": f"scan_{name}", "type": "scan", "dataset_name": name},
            )
        for step in steps:
            name = step["name"]
            ops = step["operations"]
            spec = native.find_operation(ops[0])
            key = f"{name}/{ops[0]}"
            if "inputs" in step:
                ports = step["inputs"]
                node = _NamedInputs(
                    key, native, spec, ports=tuple(ports), input_records=records
                )
                refs = ports.values()
            else:
                node = _RecordedInput(key, native, spec, input_records=records)
                refs = [step["input"]]
            for ref in refs:
                node.add_child(sources[ref])
            node.syntax_check()
            for op_name in ops[1:]:
                following = _RecordedInput(
                    f"{name}/{op_name}",
                    native,
                    native.find_operation(op_name),
                    input_records=records,
                )
                following.add_child(node)
                following.syntax_check()
                node = following
            boundary = _SharedResult(
                f"{name}/boundary", native, {"type": "step_boundary"}
            )
            boundary.add_child(node)
            sources[name] = boundary
        cast(Any, native).last_op_container = sources[pipeline["steps"][-1]["name"]]

    @classmethod
    def from_yaml(
        cls, path: str | Path, *, max_threads: int | None = None
    ) -> "AdaptedDSLRunner":
        """Load a serialized graph without importing a memory policy."""
        return cls(load_config(str(path)), max_threads=max_threads)

    def child(self, config: dict, scope: str) -> "AdaptedDSLRunner":
        """Create a nested execution sharing observers, not intermediate data."""
        config = {**{key: self.config[key] for key in ("embedding_model_list", "model_deployments") if key in self.config}, **config}
        child = type(self)(config, max_threads=self._native.max_threads,
                           capture_inputs=self._capture_inputs, on_api=self._on_api)
        if self._capture_inputs:
            child._parent_records = (self.operation_inputs, scope)
        return child

    @property
    def datasets(self) -> dict:
        """Input and completed step datasets from the latest run."""
        return self._native.datasets

    @property
    def total_cost(self) -> float:
        """Cumulative cost recorded by DocETL."""
        return self._native.total_cost

    def run(self) -> tuple[list[dict], float]:
        """Return output records and elapsed seconds, as DSLRunner.run does."""
        self.operation_inputs.clear()
        try:
            result = self._native.run()
            if self._parent_records is not None:
                sink, scope = self._parent_records
                sink.update({f"{scope}/{key}": value for key, value in self.operation_inputs.items()})
            return result
        except Exception:
            self.operation_inputs.clear()
            raise
