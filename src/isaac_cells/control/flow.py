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


# Static maximum flow (the central replanner) ------------------------------------------------------------

NOMINAL_RATES: dict[str, float] = {"conveyor": 3.0, "buffer": 3.0, "diverter": 3.0}  # items/s by kind


@dataclass
class MaxFlowPlan:
    """Steady-state item rates (items/s) on each connection ``(from, to)`` and through each machine."""

    value: float = 0.0
    edges: dict[tuple[str, str], float] = field(default_factory=dict)
    through: dict[str, float] = field(default_factory=dict)

    def split(self, layout: LayoutSpec, diverter: str) -> dict[str, float]:
        """Share of a diverter's items per exit port; even over open exits when no flow passes."""
        exits = {c.exit_port: c.to_machine for c in layout.connections if c.from_machine == diverter}
        flows = {
            port: self.edges.get((diverter, nxt), 0.0) for port, nxt in exits.items() if port is not None
        }
        total = sum(flows.values())
        if total <= 1e-12:
            return {port: 1.0 / len(flows) for port in flows} if flows else {}
        return {port: f / total for port, f in flows.items()}


def machine_capacity(m: MachineSpec, p: FlowParams | None = None) -> float:
    """Nominal rate (items/s): ``params["capacity"]`` if given, a robot's ``1 / cycle_time``, else by kind."""
    p = p or FlowParams()
    if "capacity" in m.params:
        return float(m.params["capacity"])
    if m.kind == "robot":
        return 1.0 / transit_time(m, None, p)
    return NOMINAL_RATES.get(m.kind, math.inf)


def max_flow(
    layout: LayoutSpec,
    inflow: Mapping[str, float],
    capacity: Mapping[str, float] | None = None,
    *,
    solver: str = "maxflow",
    scale: int = 1000,
    useful_sinks: Sequence[str] | None = None,
) -> MaxFlowPlan:
    """Maximum steady throughput (items/s) from the sources (at most ``inflow``) to the useful sinks.

    Machines are nodes with capacity (``capacity`` overrides; a faulted machine gets 0). Useful sinks are,
    by default, those downstream of a robot (an item must be picked to count), or every sink in a layout
    without robots. ``solver``: ``maxflow`` (NetworkX preflow-push) or ``mincost`` (the maximum flow with
    the fewest machines crossed).
    """
    capacity = capacity or {}
    machines = {m.machine_id: m for m in layout.machines}
    if useful_sinks is None:
        robots = [m for m in layout.machines if m.kind == "robot"]
        if robots:
            down: dict[str, list[str]] = defaultdict(list)
            for c in layout.connections:
                down[c.from_machine].append(c.to_machine)
            seen: set[str] = set()
            stack = [c.to_machine for c in layout.connections if machines[c.from_machine].kind == "robot"]
            while stack:
                mid = stack.pop()
                if mid not in seen:
                    seen.add(mid)
                    stack.extend(down[mid])
            useful_sinks = [mid for mid in seen if machines[mid].kind == "sink"]
        else:
            useful_sinks = [m.machine_id for m in layout.machines if m.kind == "sink"]
    g = nx.DiGraph()

    def cap_of(mid: str) -> float:
        return float(capacity.get(mid, machine_capacity(machines[mid])))

    big = 10**12
    for mid in machines:
        c = cap_of(mid)
        g.add_edge(
            (mid, "in"), (mid, "out"), capacity=big if math.isinf(c) else max(0, round(c * scale)), weight=1
        )
    for c in layout.connections:
        g.add_edge((c.from_machine, "out"), (c.to_machine, "in"), capacity=big, weight=0)
    for sid, rate in inflow.items():
        g.add_edge("S", (sid, "in"), capacity=max(0, round(rate * scale)), weight=0)
    for kid in useful_sinks:
        g.add_edge((kid, "out"), "T", capacity=big, weight=0)
    if "S" not in g or "T" not in g:
        return MaxFlowPlan()
    if solver == "maxflow":
        value, flow = nx.maximum_flow(g, "S", "T")
    elif solver == "mincost":
        flow = nx.max_flow_min_cost(g, "S", "T")
        value = sum(flow["S"].values())
    else:
        raise ValueError(f"unknown solver {solver!r}: maxflow or mincost")
    plan = MaxFlowPlan(value=value / scale)
    for u, outs in flow.items():
        for v, f in outs.items():
            if not f or not isinstance(u, tuple) or not isinstance(v, tuple):
                continue
            if u[1] == "out" and v[1] == "in":
                plan.edges[(u[0], v[0])] = f / scale
            elif u[0] == v[0]:
                plan.through[u[0]] = f / scale
    return plan
