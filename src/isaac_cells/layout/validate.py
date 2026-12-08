"""Structural checks on a layout. Each check is registered, so new rules are added without editing others."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

import networkx as nx

from isaac_cells.registry import Registry

from .geometry import penetration, segment_distance
from .kinds import KINDS
from .spec import LayoutSpec, MachineSpec, PortDirection

OVERLAP_TOL_M = 1e-4  # touching footprints (a belt end on the next belt's start) are fine


@dataclass(frozen=True)
class Issue:
    """One problem: a short ``code`` (the check that found it), a message, and the machines involved."""

    code: str
    message: str
    machines: tuple[str, ...] = ()


@dataclass(frozen=True)
class ValidationOptions:
    """Switches for checks that depend on what the layout is for."""

    allow_cycles: bool = False
    skip: frozenset[str] = field(default_factory=frozenset)


class LayoutError(ValueError):
    """A layout failed validation; ``issues`` lists every problem found."""

    def __init__(self, issues: list[Issue]) -> None:
        self.issues = issues
        super().__init__("invalid layout:\n" + "\n".join(f"  [{i.code}] {i.message}" for i in issues))


Check = Callable[[LayoutSpec, ValidationOptions], list[Issue]]
CHECKS: Registry[Check] = Registry("layout check")


def validate(layout: LayoutSpec, *, allow_cycles: bool = False, skip: tuple[str, ...] = ()) -> list[Issue]:
    """Run every registered check and return all issues (empty when valid)."""
    opts = ValidationOptions(allow_cycles, frozenset(skip))
    ids = Counter(m.machine_id for m in layout.machines)
    dupes = [Issue("ids", f"duplicate machine id {i!r}", (i,)) for i, n in ids.items() if n > 1]
    if dupes:  # later checks index machines by id
        return dupes
    return [issue for name in CHECKS if name not in opts.skip for issue in CHECKS[name](layout, opts)]


def check(layout: LayoutSpec, *, allow_cycles: bool = False, skip: tuple[str, ...] = ()) -> LayoutSpec:
    """Validate and return the layout, or raise ``LayoutError``."""
    issues = validate(layout, allow_cycles=allow_cycles, skip=skip)
    if issues:
        raise LayoutError(issues)
    return layout


@CHECKS.register("kinds")
def _kinds(layout: LayoutSpec, _: ValidationOptions) -> list[Issue]:
    return [
        Issue(
            "kinds", f"{m.machine_id}: unknown kind {m.kind!r}; registered: {KINDS.names()}", (m.machine_id,)
        )
        for m in layout.machines
        if m.kind not in KINDS
    ]


@CHECKS.register("connections")
def _connections(layout: LayoutSpec, _: ValidationOptions) -> list[Issue]:
    by_id = {m.machine_id: m for m in layout.machines}
    issues: list[Issue] = []
    for c in layout.connections:
        ends = (c.from_machine, c.to_machine)
        missing = [i for i in ends if i not in by_id]
        if missing:
            issues.append(Issue("connections", f"connection {ends} names unknown machines {missing}", ends))
            continue
        if (c.exit_port is None) != (c.entry_port is None):
            issues.append(Issue("connections", f"connection {ends} gives only one port", ends))
            continue
        if c.exit_port is None or c.entry_port is None:
            if not any(KINDS[by_id[i].kind].by_reach for i in ends if by_id[i].kind in KINDS):
                issues.append(Issue("connections", f"connection {ends} has no ports and no robot", ends))
            continue
        src, dst = by_id[c.from_machine], by_id[c.to_machine]
        try:
            out, inp = src.port(c.exit_port), dst.port(c.entry_port)
        except KeyError as err:
            issues.append(Issue("connections", str(err.args[0]), ends))
            continue
        if out.direction != "exit" or inp.direction != "entry":
            issues.append(Issue("connections", f"{ends}: must join an exit port to an entry port", ends))
        elif not src.port_pose(out.name).close_to(dst.port_pose(inp.name)):
            issues.append(
                Issue(
                    "port_mismatch",
                    f"{src.machine_id}.{out.name} and {dst.machine_id}.{inp.name} do not meet",
                    ends,
                )
            )
    return issues


@CHECKS.register("ports")
def _ports(layout: LayoutSpec, _: ValidationOptions) -> list[Issue]:
    """Port counts per kind, and every port used by exactly one connection (no dangling ports)."""
    uses = Counter(
        [(c.from_machine, c.exit_port) for c in layout.connections if c.exit_port]
        + [(c.to_machine, c.entry_port) for c in layout.connections if c.entry_port]
    )
    issues: list[Issue] = []
    for m in layout.machines:
        if m.kind not in KINDS:
            continue
        rule = KINDS[m.kind]
        bounds: tuple[tuple[PortDirection, tuple[int, int | None]], ...] = (
            ("entry", rule.entry_ports),
            ("exit", rule.exit_ports),
        )
        for direction, (lo, hi) in bounds:
            n = len(m.ports_of(direction))
            if n < lo or (hi is not None and n > hi):
                bound = f"{lo}" if lo == hi else f"{lo} to {hi if hi is not None else 'any'}"
                issues.append(
                    Issue(
                        "ports",
                        f"{m.machine_id} ({m.kind}) has {n} {direction} ports, needs {bound}",
                        (m.machine_id,),
                    )
                )
        for p in m.ports:
            n = uses[(m.machine_id, p.name)]
            if n == 0:
                issues.append(
                    Issue("dangling_port", f"{m.machine_id}.{p.name} is not connected", (m.machine_id,))
                )
            elif n > 1:
                issues.append(
                    Issue("ports", f"{m.machine_id}.{p.name} is used by {n} connections", (m.machine_id,))
                )
    return issues


@CHECKS.register("reach_flows")
def _reach_flows(layout: LayoutSpec, _: ValidationOptions) -> list[Issue]:
    """Robots pick from at least one machine and place onto at least one, all within reach."""
    by_id = {m.machine_id: m for m in layout.machines}
    issues: list[Issue] = []
    for m in layout.machines:
        if m.kind not in KINDS or not KINDS[m.kind].by_reach:
            continue
        rule = KINDS[m.kind]
        ins = [c.from_machine for c in layout.connections if c.to_machine == m.machine_id and not c.by_ports]
        outs = [c.to_machine for c in layout.connections if c.from_machine == m.machine_id and not c.by_ports]
        if len(ins) < rule.min_in or len(outs) < rule.min_out:
            issues.append(
                Issue(
                    "reach",
                    f"{m.machine_id} picks from {len(ins)} and places on {len(outs)} machines",
                    (m.machine_id,),
                )
            )
        reach = float(m.params.get("reach", math.inf))
        for other in (by_id[i] for i in ins + outs if i in by_id):
            d = _distance_to(m, other)
            if d > reach + OVERLAP_TOL_M:
                issues.append(
                    Issue(
                        "reach",
                        f"{other.machine_id} is {d:.3f} m from {m.machine_id}, reach {reach} m",
                        (m.machine_id, other.machine_id),
                    )
                )
    return issues


@CHECKS.register("overlap")
def _overlap(layout: LayoutSpec, _: ValidationOptions) -> list[Issue]:
    shapes = [(m.machine_id, m.footprint.corners(m.pose)) for m in layout.machines if m.footprint is not None]
    issues: list[Issue] = []
    for (ia, a), (ib, b) in itertools.combinations(shapes, 2):
        if _far_apart(a, b):
            continue
        depth = penetration(a, b)
        if depth > OVERLAP_TOL_M:
            issues.append(Issue("overlap", f"{ia} and {ib} overlap by {depth:.3f} m", (ia, ib)))
    return issues


@CHECKS.register("cycles")
def _cycles(layout: LayoutSpec, opts: ValidationOptions) -> list[Issue]:
    if opts.allow_cycles:
        return []
    g = nx.DiGraph([(c.from_machine, c.to_machine) for c in layout.connections])
    try:
        cycle = nx.find_cycle(g)
    except nx.NetworkXNoCycle:
        return []
    nodes = tuple(dict.fromkeys(n for edge in cycle for n in edge[:2]))
    return [
        Issue("cycles", f"items can circulate through {' -> '.join(nodes)} (pass allow_cycles=True)", nodes)
    ]


@CHECKS.register("spares")
def _spares(layout: LayoutSpec, _: ValidationOptions) -> list[Issue]:
    by_id = {m.machine_id: m for m in layout.machines}
    issues: list[Issue] = []
    for m in layout.machines:
        for covered in m.covers:
            if covered not in by_id:
                issues.append(
                    Issue("spares", f"{m.machine_id} covers unknown machine {covered!r}", (m.machine_id,))
                )
            elif by_id[covered].kind != m.kind:
                issues.append(
                    Issue(
                        "spares",
                        f"{m.machine_id} ({m.kind}) cannot cover {covered} ({by_id[covered].kind})",
                        (m.machine_id, covered),
                    )
                )
        if m.covers and not m.standby:
            issues.append(
                Issue("spares", f"{m.machine_id} covers machines but is not on standby", (m.machine_id,))
            )
    return issues


def _distance_to(robot: MachineSpec, other: MachineSpec) -> float:
    """Distance from a robot's base to a belt's centreline, or to another machine's origin."""
    line = other.centreline()
    return math.dist(robot.pose.xy, other.pose.xy) if line is None else segment_distance(robot.pose.xy, *line)


def _far_apart(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> bool:
    ax, ay = zip(*a, strict=True)
    bx, by = zip(*b, strict=True)
    return max(ax) < min(bx) or max(bx) < min(ax) or max(ay) < min(by) or max(by) < min(ay)
