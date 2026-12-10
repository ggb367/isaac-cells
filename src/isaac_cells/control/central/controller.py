"""The standard central controller. Pure Python.

Every period it reads privileged state, solves the minimum-cost flow of items through the whole layout over
the time items take to cross it (``control.flow``), and turns the plan into:

- diverter routes: largest deficit; each item goes to the exit whose count of items sent is furthest
  below the plan's share;
- belt speeds: nominal, except that a last-chance pick belt stops while an unpicked item is about to leave
  reach (belt indexing);
- robot pick assignments, published as setpoints (``{"pick": item_id, "place": (x, y, z)}``) for the robots'
  own controllers (by default ``ScriptedPickPlace``). A robot the plan gives work gets the item in its reach
  that will leave its reach first; the place point is on its output belt, beside the robot.

It sees everything at once and is a reference that generates demonstrations, not how a plant runs.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from isaac_cells.layout.geometry import chord
from isaac_cells.layout.spec import LayoutSpec, MachineSpec
from isaac_cells.spatial import quat_to_matrix

from ..flow import FlowParams, FlowPlan, solve
from ..interface import Action, ControlContext, ControllerSpec, ItemState, Observation, PlantState


def along(m: MachineSpec, x: float, y: float) -> float | None:
    """Distance (m) from a straight belt's entry along its centreline, or None for other machines."""
    line = m.centreline()
    if line is None:
        return None
    (ax, ay), (bx, by) = line
    length = math.hypot(bx - ax, by - ay)
    return ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / length if length else None


def _flat(it: ItemState, max_tilt_deg: float = 10.0) -> bool:
    """Resting on a face: one of the item's axes within ``max_tilt_deg`` of vertical."""
    r = quat_to_matrix(it.orientation)
    return float(np.max(np.abs(r[2]))) >= math.cos(math.radians(max_tilt_deg))


@dataclass
class CentralController:
    """Plans with ``control.flow`` every ``period`` and controls diverters and belts; robots get setpoints.

    ``robot_cycle``: seconds per pick of the layer executing assignments (about 8 s for
    ``ScriptedPickPlace``), used as robot capacity in the plan unless the state gives one; None uses the
    layout's ``cycle_time``.
    """

    period: float = 1.0
    flow: FlowParams = field(default_factory=lambda: FlowParams(bin_s=4.0, horizon_s=80.0))
    robot_cycle: float | None = 8.0
    reach_margin: float = 0.85
    min_window: float = 0.8
    stop_window: float = 0.3
    keep_margin: float = 0.9
    place_height: float = 0.01
    route_bins: int = 10
    plan: FlowPlan | None = None
    _sent: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))
    _seen: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    _picks: dict[str, list[str]] = field(default_factory=dict)
    _pickers: dict[str, list[str]] = field(default_factory=dict)
    _last_chance: dict[str, bool] = field(default_factory=dict)
    _indexed: set[str] = field(default_factory=set)
    _nexts: dict[str, list[str]] = field(default_factory=dict)
    _div_speed: dict[str, float] = field(default_factory=dict)
    _serves: set[str] = field(default_factory=set)
    _places: dict[str, str] = field(default_factory=dict)
    _exit_port: dict[tuple[str, str], str] = field(default_factory=dict)
    _layout: LayoutSpec | None = None

    def spec(self) -> ControllerSpec:
        """Privileged; slow period."""
        return ControllerSpec(period=self.period, privileged=True)

    def reset(self, ctx: ControlContext) -> None:
        """Index the layout: who picks from and places onto what, and diverter exit ports."""
        layout = self._layout = ctx.layout
        self._picks, self._places, self._exit_port = defaultdict(list), {}, {}
        for c in layout.connections:
            if c.by_ports:
                self._exit_port[(c.from_machine, c.to_machine)] = str(c.exit_port)
            elif layout.machine(c.to_machine).kind == "robot":
                self._picks[c.to_machine].append(c.from_machine)
            elif layout.machine(c.from_machine).kind == "robot":
                self._places[c.from_machine] = c.to_machine
        self._pickers = defaultdict(list)
        for rid, belts in self._picks.items():
            for b in belts:
                self._pickers[b].append(rid)
        nexts: dict[str, list[str]] = defaultdict(list)
        for c in layout.connections:
            if c.by_ports:
                nexts[c.from_machine].append(c.to_machine)
        self._nexts = dict(nexts)
        # a pick belt is the last chance if nothing after it is picked from
        # machines from which items can still reach a pick belt
        self._serves = set(self._pickers)
        grew = True
        while grew:
            grew = False
            for a, outs in nexts.items():
                if a not in self._serves and any(o in self._serves for o in outs):
                    self._serves.add(a)
                    grew = True
        self._last_chance = {b: not any(n in self._pickers for n in nexts[b]) for b in self._pickers}
        self._sent.clear()
        self._indexed.clear()
        self._div_speed.clear()
        self._seen.clear()

    def act(self, obs: Mapping[str, Observation], ctx: ControlContext) -> dict[str, Action]:
        """Plan, then route diverters, run belts, and publish robot assignments."""
        state, layout = ctx.state, self._layout
        assert state is not None and layout is not None, "the central controller must be privileged"
        self.plan = self._solve(layout, state)
        belts = [mid for mid in obs if layout.machine(mid).kind in ("conveyor", "buffer")]
        routes = {mid: str(o["route"]) for mid, o in obs.items() if o.get("route") is not None}
        for mid, o in obs.items():  # a diverter's running speed, as first seen
            if routes.get(mid) is not None and float(o.get("speed", 0.0)) > 0:
                self._div_speed.setdefault(mid, float(o["speed"]))
        self._indexed = self._stopped(belts, routes, layout, state)
        actions: dict[str, Action] = {}
        for mid in obs:
            m = layout.machine(mid)
            if m.kind == "diverter":
                actions[mid] = {"route": self._route(mid, m, state)}
                if mid in self._div_speed:
                    actions[mid]["speed"] = 0.0 if mid in self._indexed else self._div_speed[mid]
            elif mid in belts:
                actions[mid] = {"speed": 0.0 if mid in self._indexed else float(m.params.get("speed", 0.3))}
        self._assign(layout, state, ctx)
        return actions

    def _solve(self, layout: LayoutSpec, state: PlantState) -> FlowPlan:
        items_on: dict[str, list[float]] = defaultdict(list)
        for it in state.items.values():
            if it.machine is None or it.held_by is not None:
                continue
            m = layout.machine(it.machine)
            s = along(m, it.position[0], it.position[1])
            length = float(m.params.get("length", 0.0))
            items_on[it.machine].append(min(1.0, max(0.0, s / length)) if s is not None and length else 0.5)
        inflow = {mid: float(st.get("rate", 0.0)) for mid, st in state.machines.items() if "rate" in st}
        capacity = {mid: float(st["capacity"]) for mid, st in state.machines.items() if "capacity" in st}
        if self.robot_cycle:  # the executing layer's real pick rate, unless the state says otherwise
            for rid in self._picks:
                capacity.setdefault(rid, 1.0 / self.robot_cycle)
        speeds = {  # belts it stopped itself (indexing) are planned at their nominal speed
            mid: float(st["speed"])
            for mid, st in state.machines.items()
            if "speed" in st and mid not in self._indexed
        }
        return solve(layout, items_on, inflow, speeds=speeds, capacity=capacity, params=self.flow)

    def _route(self, mid: str, m: MachineSpec, state: PlantState) -> str:
        """Largest deficit: the exit whose count of items sent is furthest below the plan's share of them."""
        assert self.plan is not None
        sent = self._sent[mid]
        for it in state.items.values():  # count items newly seen on each exit's next machine
            for (frm, nxt), port in self._exit_port.items():
                if frm == mid and it.machine == nxt and it.item_id not in self._seen[mid]:
                    self._seen[mid].add(it.item_id)
                    sent[port] += 1
        planned = self.plan.out_flow(mid, bins=self.route_bins)
        share: dict[str, float] = defaultdict(float)
        for nxt, f in planned.items():
            port = self._exit_port.get((mid, nxt))
            if port is not None:
                share[port] += f
        exits = {port: to for (frm, to), port in self._exit_port.items() if frm == mid}
        if sum(share.values()) <= 1e-9:  # nothing planned here: spread over exits that lead to a robot
            share = defaultdict(
                float, {k: 1.0 for k, to in exits.items() if to in self._serves} or dict.fromkeys(exits, 1.0)
            )
        total = sum(share.values())
        if total <= 1e-9:
            return m.ports_of("exit")[0].name
        n = sum(sent.values()) + 1
        open_ports = [k for k in exits if not self._full(exits[k], state)] or list(exits)
        serving = [k for k in open_ports if exits[k] in self._serves]
        open_ports = serving or open_ports  # overflow only when every exit toward a robot is full
        return max(open_ports, key=lambda k: share.get(k, 0.0) / total * n - sent[k])

    def _stopped(
        self, belts: list[str], routes: Mapping[str, str], layout: LayoutSpec, state: PlantState
    ) -> set[str]:
        """Belts and diverters to stop, so items queue on their own belt instead of pushing into the next.

        Indexed pick belts stop; then, until nothing changes, any belt about to pass an item into a stopped
        machine, and any diverter holding an item whose current exit leads to one.
        """
        stopped = {
            b for b in belts if self._index(b, float(layout.machine(b).params.get("speed", 0.3)), state)
        }
        occupied = {it.machine for it in state.items.values() if it.held_by is None}
        changed = True
        while changed:
            changed = False
            for d, route in routes.items():
                nxt = next(
                    (to for (frm, to), port in self._exit_port.items() if frm == d and port == route), None
                )
                if d not in stopped and nxt in stopped and d in occupied:
                    stopped.add(d)
                    changed = True
            for b in belts:
                if b in stopped or not any(n in stopped for n in self._nexts.get(b, [])):
                    continue
                if self._near_exit(layout.machine(b), state):
                    stopped.add(b)
                    changed = True
        return stopped

    def _full(self, mid: str | None, state: PlantState) -> bool:
        """Stopped with its queue reaching back to its entry: send nothing more there."""
        if mid is None or mid not in self._indexed or self._layout is None:
            return False
        m = self._layout.machine(mid)
        for it in state.items.values():
            if it.machine == mid and it.held_by is None:
                s = along(m, it.position[0], it.position[1])
                if s is None or s < max(it.size_m[:2]) + 0.5:
                    return True
        return False

    def _near_exit(self, m: MachineSpec, state: PlantState) -> bool:
        length = float(m.params.get("length", 0.0))
        margin = float(m.params.get("speed", 0.3)) * self.period + 0.1
        for it in state.items.values():
            if it.machine != m.machine_id or it.held_by is not None:
                continue
            s = along(m, it.position[0], it.position[1])
            if s is not None and length - s < max(it.size_m[:2]) / 2 + margin:
                return True
        return False

    def _index(self, mid: str, speed: float, state: PlantState) -> bool:
        """Belt indexing: stop a last-chance pick belt while an unpicked item is about to leave reach."""
        robots = self._pickers.get(mid)
        if not robots or self._last_chance.get(mid) is False or self._layout is None:
            return False
        layout = self._layout
        margin = self.stop_window + speed * self.period
        for it in state.items.values():
            if it.machine != mid or it.held_by is not None or not _flat(it):
                continue  # a tipped item cannot be gripped: let it pass rather than stop the belt for it
            lefts = [self._time_left(layout.machine(r), it, layout) for r in robots]
            if any(left is not None and left <= margin for left in lefts) and all(
                left is None or left <= margin for left in lefts
            ):
                return True
        return False

    def _assign(self, layout: LayoutSpec, state: PlantState, ctx: ControlContext) -> None:
        plan = self.plan
        assert plan is not None
        taken = {
            sp["pick"] for sp in ctx.setpoints.values() if isinstance(sp, dict) and sp.get("pick") is not None
        }
        order = sorted(self._picks, key=lambda r: -plan.robot_rate(r, bins=3))  # the plan's choice first
        buried = self._buried(state)
        for rid in order:
            belts = self._picks[rid]
            robot = layout.machine(rid)
            sp = ctx.setpoints.get(rid) or {}
            current = state.items.get(sp.get("pick", -1))
            if current is not None and (
                current.held_by == rid
                or (self._pickable(robot, current, layout) and current.item_id not in buried)
            ):
                continue
            if current is None or current.held_by not in (None, rid):
                ctx.setpoints[rid] = None
            if float(state.machines.get(rid, {}).get("capacity", 1.0)) <= 0:
                continue
            # the item leaving reach first; one under a taller neighbour only if nothing else (a wrist
            # would land on the neighbour)
            options: list[tuple[bool, float, ItemState]] = []
            for it in state.items.values():
                if it.item_id in taken or it.held_by is not None or it.machine not in belts or not _flat(it):
                    continue
                left = self._time_left(robot, it, layout)
                need = 0.0 if it.machine in self._indexed else self.min_window  # a stopped item can wait
                if left is not None and left >= need:
                    options.append((it.item_id in buried, left, it))
            best = min(options, key=lambda o: (o[0], o[1]))[1:] if options else None
            if best is None:
                ctx.setpoints[rid] = None
                continue
            item = best[1]
            taken.add(item.item_id)
            ctx.setpoints[rid] = {
                "pick": item.item_id,
                "place": self._place_point(robot, item, layout, state),
            }

    def _buried(self, state: PlantState, taller: float = 0.1) -> set[int]:
        """Items touching a neighbour more than ``taller`` metres higher (a wrist would land on it)."""
        free = [it for it in state.items.values() if it.held_by is None and it.machine is not None]
        out: set[int] = set()
        for a in free:
            top_a = a.position[2] + max(a.size_m) / 2
            for b in free:
                if b is a or b.position[2] + max(b.size_m) / 2 <= top_a + taller:
                    continue
                gap = math.hypot(a.position[0] - b.position[0], a.position[1] - b.position[1])
                if gap < (math.hypot(*a.size_m[:2]) + math.hypot(*b.size_m[:2])) / 2 + 0.05:
                    out.add(a.item_id)
                    break
        return out

    def _pickable(self, robot: MachineSpec, it: ItemState, layout: LayoutSpec) -> bool:
        """Keep an assignment while the item is on a belt inside the robot's reach.

        That holds even after it passes onto the next belt: the robot is already on its way.
        """
        if it.machine is None or layout.machine(it.machine).kind not in ("conveyor", "buffer"):
            return False
        dist = math.hypot(it.position[0] - robot.pose.x, it.position[1] - robot.pose.y)
        return dist <= float(robot.params["reach"]) * self.keep_margin

    def _time_left(
        self, robot: MachineSpec, it: ItemState, layout: LayoutSpec, margin: float | None = None
    ) -> float | None:
        """Metres of belt the item still travels inside the robot's (shrunk) reach; None if outside it."""
        if it.machine is None:
            return None
        belt = layout.machine(it.machine)
        line = belt.centreline()
        s = along(belt, it.position[0], it.position[1])
        if line is None or s is None:
            return None
        shrink = self.reach_margin if margin is None else margin
        window = chord(robot.pose.xy, float(robot.params["reach"]) * shrink, *line)
        if window is None or not window[0] <= s <= window[1]:
            return None
        return window[1] - s

    def _place_point(
        self, robot: MachineSpec, it: ItemState, layout: LayoutSpec, state: PlantState
    ) -> tuple[float, float, float]:
        """The point on the robot's output belt nearest the robot, at the height of the placed item's top."""
        belt = layout.machine(self._places[robot.machine_id])
        line = belt.centreline()
        top = float(state.machines.get(belt.machine_id, {}).get("top_z", 0.8))
        z = top + it.size_m[2] + self.place_height
        if line is None:
            return (belt.pose.x, belt.pose.y, z)
        (ax, ay), (bx, by) = line
        length = math.hypot(bx - ax, by - ay)
        s = along(belt, *robot.pose.xy) or 0.0
        s = min(max(s, 0.3), length - 0.3)
        return (ax + (bx - ax) * s / length, ay + (by - ay) * s / length, z)
