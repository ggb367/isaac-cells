"""Minimum-cost flow of items through a layout over the time they take to cross it. Pure Python.

Shared by the central controller (every tick, from privileged state) and the central replanner (Phase 7b).

The layout is expanded in time: node ``(machine, segment, t)`` for each time bin ``t`` of ``bin_s`` seconds
up to the horizon, with one segment per bin an item takes to cross the machine. An item advances one segment
per bin, then enters each downstream machine. A robot takes items from the segments in its reach, at most
``capacity * bin_s`` per bin, and places them on its output belt after its cycle time. Picking earns
``pick_reward`` per item and every bin of transit costs one; entering a sink no robot's output reaches (an
overflow) costs ``overflow_cost``; items still in the layout at the horizon leave at no cost. So the solution
picks as many items as robot capacity allows, as early as possible, and holds the rest rather than dropping
them.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import networkx as nx

from isaac_cells.layout.geometry import chord
from isaac_cells.layout.spec import BELT_KINDS, LayoutSpec, MachineSpec

SINK = "__sink__"


@dataclass(frozen=True)
class FlowParams:
    """Time discretisation and costs. ``scale`` turns fractional item rates into integer flow units."""

    bin_s: float = 2.0
    horizon_s: float = 60.0
    pick_reward: int = 1000
    overflow_cost: int = 500
    scale: int = 10
    belt_capacity: float = 3.0  # items/s a belt or diverter can carry
    default_speed: float = 0.3
    default_cycle_time: float = 4.0


@dataclass
class FlowPlan:
    """Planned flow on edges ``(from_machine, to_machine, bin)``, in items, plus the plan's settings."""

    flows: dict[tuple[str, str, int], float] = field(default_factory=dict)
    params: FlowParams = field(default_factory=FlowParams)
    picks: float = 0.0
    cost: float = 0.0

    def out_flow(self, machine: str, bins: int | None = None, start: int = 0) -> dict[str, float]:
        """Items planned to leave ``machine`` for each next machine in bins ``start`` to ``start + bins``."""
        out: dict[str, float] = defaultdict(float)
        for (u, v, t), f in self.flows.items():
            if u == machine and t >= start and (bins is None or t < start + bins):
                out[v] += f
        return dict(out)

    def robot_rate(self, robot: str, bins: int = 5, start: int = 0) -> float:
        """Planned picks per second of ``robot`` over bins ``start`` to ``start + bins``."""
        picked = sum(f for (u, v, t), f in self.flows.items() if v == robot and start <= t < start + bins)
        return picked / (bins * self.params.bin_s)


def transit_time(m: MachineSpec, speed: float | None, p: FlowParams) -> float:
    """Seconds an item spends on ``m``: length (or arc) over speed, a diverter's width, a robot's cycle."""
    if m.kind == "robot":
        return float(m.params.get("cycle_time", p.default_cycle_time))
    s = speed if speed is not None else float(m.params.get("speed", p.default_speed))
    if s <= 0:
        return math.inf
    if m.kind in BELT_KINDS:
        if "radius" in m.params:
            return float(m.params["radius"]) * abs(float(m.params["angle"])) / s
        return float(m.params.get("length", 0.0)) / s
    if m.kind == "diverter":
        return float(m.params.get("width", 0.0)) / s
    return 0.0


def _segments(m: MachineSpec, speed: float | None, p: FlowParams) -> int:
    """Bins an item spends on ``m`` (each one a segment of the machine)."""
    if m.kind in ("source", "sink"):
        return 1
    tau = transit_time(m, speed, p)
    return max(1, math.ceil(tau / p.bin_s - 1e-9)) if math.isfinite(tau) else 0


def _span(robot: MachineSpec, belt: MachineSpec, n: int) -> tuple[list[int], int]:
    """Segments of ``belt`` (out of ``n``) inside ``robot``'s reach, and the segment nearest the robot."""
    line = belt.centreline()
    if line is None:
        return list(range(n)), 0
    (ax, ay), (bx, by) = line
    length = math.hypot(bx - ax, by - ay)
    window = chord(robot.pose.xy, float(robot.params.get("reach", 0.0)), *line)
    if window is None or length == 0:
        return [], 0
    lo, hi = window
    segs = [k for k in range(n) if (k + 1) * length / n > lo and k * length / n < hi]
    mid = min(n - 1, int(((lo + hi) / 2) / length * n))
    return segs, mid


def solve(
    layout: LayoutSpec,
    items_on: Mapping[str, int | Sequence[float]],
    inflow: Mapping[str, float],
    *,
    speeds: Mapping[str, float] | None = None,
    capacity: Mapping[str, float] | None = None,
    params: FlowParams | None = None,
) -> FlowPlan:
    """Plan item flow from the items now on each machine and each source's arrival rate (items/s).

    ``items_on`` gives, per machine, a count (items at its entry) or each item's fraction of the way along it
    (0 at the entry, 1 at the exit). ``speeds`` overrides belt speeds (a stopped belt passes nothing);
    ``capacity`` overrides robot pick rates (items/s; 0 for a faulted robot). Default robot capacity is
    ``1 / cycle_time``. A belt is a chain of segments, one bin of travel each; a robot may pick from the
    segments inside its reach.
    """
    p = params or FlowParams()
    speeds = speeds or {}
    capacity = capacity or {}
    n_bins = max(1, round(p.horizon_s / p.bin_s))
    machines = {m.machine_id: m for m in layout.machines}
    nseg = {mid: _segments(m, speeds.get(mid), p) for mid, m in machines.items() if m.kind != "robot"}
    g = nx.DiGraph()
    supply: dict[object, int] = defaultdict(int)
    belt_cap = round(p.belt_capacity * p.bin_s * p.scale)

    def node(mid: str, k: int, t: int) -> object:
        return SINK if t >= n_bins else (mid, k, t)

    def add(
        u: object, v: object, cost: int, cap: int | None = None, label: tuple[str, str] | None = None
    ) -> None:
        if u == SINK or g.has_edge(u, v):
            return
        attrs: dict[str, object] = {"weight": cost}
        if cap is not None:
            attrs["capacity"] = cap
        if label is not None:
            attrs["label"] = label
        g.add_edge(u, v, **attrs)

    succ: dict[str, list[str]] = defaultdict(list)
    for c in layout.connections:
        if c.by_ports:
            succ[c.from_machine].append(c.to_machine)
    processed: set[str] = set()  # machines downstream of a robot's output
    frontier = [
        c.to_machine
        for c in layout.connections
        if not c.by_ports and machines[c.from_machine].kind == "robot"
    ]
    while frontier:
        mid = frontier.pop()
        if mid not in processed:
            processed.add(mid)
            frontier.extend(succ[mid])
    picks: list[tuple[str, str, list[int]]] = []
    places: dict[str, tuple[str, int]] = {}
    for c in layout.connections:
        if c.by_ports:
            continue
        a, b = machines[c.from_machine], machines[c.to_machine]
        if b.kind == "robot" and nseg.get(a.machine_id):
            picks.append((a.machine_id, b.machine_id, _span(b, a, nseg[a.machine_id])[0]))
        elif a.kind == "robot" and nseg.get(b.machine_id):
            places[a.machine_id] = (b.machine_id, _span(a, b, nseg[b.machine_id])[1])

    for t in range(n_bins):
        for mid, d in nseg.items():
            m = machines[mid]
            if d == 0:
                continue  # stopped
            if m.kind == "sink":
                add((mid, 0, t), SINK, 0 if mid in processed else p.overflow_cost)
                continue
            for k in range(d - 1):
                add((mid, k, t), node(mid, k + 1, t + 1), 1, belt_cap)
            step = 0 if m.kind == "source" else 1
            for nxt in succ[mid]:
                if nseg.get(nxt):
                    add((mid, d - 1, t), node(nxt, 0, t + step), step, belt_cap, (mid, nxt))
        for belt, rid, segs in picks:
            robot = machines[rid]
            cap = capacity.get(rid, 1.0 / transit_time(robot, None, p))
            for k in segs:
                add((belt, k, t), (f"{rid}#in", t), 0, None, (belt, rid))
            add((f"{rid}#in", t), (rid, t), -p.pick_reward, round(cap * p.bin_s * p.scale))
            if rid in places:
                place, k = places[rid]
                d = max(1, math.ceil(transit_time(robot, None, p) / p.bin_s - 1e-9))
                add((rid, t), node(place, k, t + d), d, None, (rid, place))
            else:
                add((rid, t), SINK, 0)

    for mid, items in items_on.items():
        d = nseg.get(mid, 0)
        if not d:
            continue
        fractions = [0.0] * items if isinstance(items, int) else list(items)
        for f in fractions:
            supply[(mid, min(d - 1, max(0, int(f * d))), 0)] += p.scale
    for sid, rate in inflow.items():
        for t in range(n_bins):
            supply[(sid, 0, t)] += round(rate * p.bin_s * p.scale)
    total = 0
    for n_, s_ in supply.items():
        if s_ and n_ in g:
            g.nodes[n_]["demand"] = -s_
            total += s_
    if not total:
        return FlowPlan(params=p)
    g.add_node(SINK, demand=total)
    for n_ in list(g.nodes):  # anything with no way out (a stopped belt downstream) leaves at a high cost
        if n_ != SINK and g.out_degree(n_) == 0:
            g.add_edge(n_, SINK, weight=10 * n_bins)
    flow = nx.min_cost_flow(g)
    plan = FlowPlan(params=p)
    for u, outs in flow.items():
        for v, f in outs.items():
            if not f:
                continue
            data = g.edges[u, v]
            plan.cost += f * data["weight"] / p.scale
            if data["weight"] < 0:
                plan.picks += f / p.scale
            label = data.get("label")
            if label is not None and isinstance(u, tuple):
                key = (label[0], label[1], int(u[-1]))
                plan.flows[key] = plan.flows.get(key, 0.0) + f / p.scale
    return plan
