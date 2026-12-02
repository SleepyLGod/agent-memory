"""Locate nested query targets without flattening their execution graphs."""

from copy import copy, deepcopy
import json
from typing import Any, Iterator

from .moar_graph import CandidateGraph


def target_name(scope: tuple[str, ...], name: str) -> str:
    """Keep top-level names compatible and encode nested locations explicitly."""
    return "@body:" + json.dumps([*scope, name]) if scope else name


def graphs(config: dict, scope: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], dict]]:
    """Visit each static body once, independently of its runtime window count."""
    yield scope, config
    for op in config["operations"]:
        if op.get("action") == "process_window" and "body" in op:
            yield from graphs(op["body"], (*scope, op["name"]))


def operation_index(config: dict) -> dict[str, tuple[tuple[str, ...], dict]]:
    """Expose native operation descriptions for each nested optimization target."""
    return {
        target_name(scope, op["name"]): (scope, op)
        for scope, body in graphs(config)
        for op in CandidateGraph(body).optimizer_config["operations"]
    }


def body_at(config: dict, scope: tuple[str, ...]) -> dict:
    for name in scope:
        config = next(op for op in config["operations"] if op["name"] == name)["body"]
    return config


def _windows(records: dict, scope: tuple[str, ...]) -> Iterator[dict]:
    if not scope:
        yield records
        return
    prefix = f"{scope[0]}/windows/"
    windows: dict[str, dict] = {}
    for key, rows in records.items():
        if key.startswith(prefix):
            ordinal, local = key[len(prefix):].split("/", 1)
            windows.setdefault(ordinal, {})[local] = rows
    for rows in windows.values():
        yield from _windows(rows, scope[1:])


def scoped_node(node: Any, scope: tuple[str, ...]) -> Any:
    """Give existing directives a local graph and current successful window inputs."""
    if not scope:
        return node
    local = copy(node)
    local.parsed_yaml = CandidateGraph(body_at(node.parsed_yaml, scope)).optimizer_config
    local.op_dict = {op["name"]: op for op in local.parsed_yaml["operations"]}
    local.used_actions = {name: node.used_actions.get(target_name(scope, name), set())
                          for name in local.op_dict}
    samples = getattr(node, "sample_operation_inputs", None) or {
        "input": getattr(node, "operation_inputs", {})
    }
    local.sample_operation_inputs = {
        f"{sample}/window/{i}": records
        for sample, source in samples.items()
        for i, records in enumerate(_windows(source, scope))
    }
    local.operation_inputs = {}
    return local


def local_targets(node: Any, targets: list[str]) -> tuple[Any, tuple[str, ...], list[str]]:
    if not any(name.startswith("@body:") for name in targets):
        return node, (), targets
    index = operation_index(node.parsed_yaml)
    chosen = [index[name] for name in targets]
    scope = chosen[0][0]
    if any(path != scope for path, _ in chosen):
        raise ValueError("rewrite targets must belong to the same query body")
    return scoped_node(node, scope), scope, [op["name"] for _, op in chosen]


def replace_body(config: dict, scope: tuple[str, ...], body: dict) -> dict:
    result = deepcopy(config)
    target = body_at(result, scope)
    target.clear()
    target.update(body)
    return result
