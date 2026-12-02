"""Validate and order explicit step dependencies without executing operations."""

from graphlib import CycleError, TopologicalSorter


def ordered_steps(config: dict) -> list[dict]:
    """Return topological steps, rejecting ambiguous names and input interfaces."""
    operations = {}
    for op in config["operations"]:
        name = op["name"]
        if not isinstance(name, str) or not name or name in operations or "/" in name:
            raise ValueError(f"duplicate or invalid operation name: {name!r}")
        operations[name] = op
    datasets = config["datasets"]
    steps = {}
    dependencies = {name: set() for name in datasets}
    for step in config["pipeline"]["steps"]:
        name = step["name"]
        if (
            not isinstance(name, str)
            or not name
            or name in steps
            or name in datasets
            or name == "__empty__"
            or "/" in name
        ):
            raise ValueError(f"duplicate or reserved result name: {name!r}")
        ops = step["operations"]
        if (
            not isinstance(ops, list)
            or not ops
            or any(not isinstance(op, str) or op not in operations for op in ops)
        ):
            raise ValueError(f"expected a nonempty operation sequence in step {name}")
        if len(set(ops)) != len(ops):
            raise ValueError(f"duplicate operation occurrence in step {name}")
        if ("input" in step) == ("inputs" in step):
            raise ValueError(f"expected either input or inputs in step {name}")
        kind = operations[ops[0]]["type"]
        if "inputs" in step:
            ports = step["inputs"]
            if (
                not isinstance(ports, dict)
                or not ports
                or any(not isinstance(p, str) or not p for p in ports)
            ):
                raise ValueError(f"invalid input ports in step {name}")
            if kind in {"am_equijoin", "equijoin"}:
                if set(ports) != {"left", "right"}:
                    raise ValueError(
                        f"equijoin requires left/right ports in step {name}"
                    )
            elif kind != "am_rows":
                raise ValueError(
                    f"{kind} does not accept named input ports in step {name}"
                )
            refs = list(ports.values())
        else:
            if kind in {"am_rows", "am_equijoin", "equijoin"}:
                raise ValueError(f"{kind} requires named input ports in step {name}")
            refs = [step["input"]]
        if any(not isinstance(ref, str) for ref in refs):
            raise ValueError(f"invalid input reference in step {name}")
        if any(
            operations[op]["type"] in {"am_rows", "am_equijoin", "equijoin"}
            for op in ops[1:]
        ):
            raise ValueError(f"named-input operation must start its step: {name}")
        steps[name] = step
        dependencies[name] = set(refs)
    if not steps:
        raise ValueError("named graph has no steps")
    missing = set().union(*dependencies.values()) - dependencies.keys()
    if missing:
        raise ValueError(f"unknown input references: {sorted(missing)}")
    try:
        order = tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise ValueError("cycle in pipeline dependencies") from exc
    return [steps[name] for name in order if name in steps]
