"""Default setpoint followers: belts follow a speed, diverters a split, robots an assignment. Pure Python.

They are ordinary controllers with local observations; a supervisor (for example ``CentralReplanner``)
writes the setpoints they follow. Without a setpoint each falls back to the machine's nominal behaviour.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from isaac_cells.layout.geometry import chord
from isaac_cells.layout.spec import LayoutSpec, MachineSpec
from isaac_cells.robots import ROBOTS

from ..central.controller import along
from ..interface import Action, ControlContext, ControllerSpec, Observation
from .pick_place import IDLE, ScriptedPickPlace, item_height, item_top, rests_on


@dataclass
class BeltSpeedFollower:
    """Belts run at their setpoint ``speed``, else at their nominal (spec) speed."""

    period: float = 0.5

    def spec(self) -> ControllerSpec:
        """Slow period."""
        return ControllerSpec(period=self.period)

    def reset(self, ctx: ControlContext) -> None:
        """Nothing to reset."""

    def act(self, obs: Mapping[str, Observation], ctx: ControlContext) -> dict[str, Action]:
        """One speed per belt."""
        out = {}
        for mid, o in obs.items():
            sp = o.get("setpoint") or {}
            out[mid] = {"speed": float(sp.get("speed", ctx.layout.machine(mid).params.get("speed", 0.3)))}
        return out


@dataclass
class SplitFollower:
    """Diverters send items to their exits in the setpoint's ``split`` shares (largest deficit per item).

    It counts each item as it crosses the junction (``occupied`` in the observation) and, once the junction
    clears, routes the next item to the exit furthest below its share, skipping exits whose next machine is
    stopped (``exits_open``, for example a full buffer). Without a setpoint: even shares.
    """

    period: float = 0.05
    counts: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))
    _was: dict[str, bool] = field(default_factory=dict)

    def spec(self) -> ControllerSpec:
        """Fast enough to see each item cross."""
        return ControllerSpec(period=self.period)

    def reset(self, ctx: ControlContext) -> None:
        """Clear counts."""
        self.counts.clear()
        self._was.clear()

    def act(self, obs: Mapping[str, Observation], ctx: ControlContext) -> dict[str, Action]:
        """A route per diverter."""
        out: dict[str, Action] = {}
        for mid, o in obs.items():
            exits = [p.name for p in ctx.layout.machine(mid).ports_of("exit")]
            split = (o.get("setpoint") or {}).get("split") or {e: 1.0 / len(exits) for e in exits}
            occupied = bool(o.get("occupied"))
            if occupied and not self._was.get(mid, False):
                self.counts[mid][str(o.get("route"))] += 1
            self._was[mid] = occupied
            n = sum(self.counts[mid].values()) + 1
            opened = o.get("exits_open") or {}
            usable = [e for e in exits if float(split.get(e, 0.0)) > 0 and opened.get(e, True)]
            if usable:  # an exit whose next machine is stopped (a full buffer) is skipped
                route = max(
                    usable, key=lambda e: (float(split[e]) * n - self.counts[mid][e], -exits.index(e))
                )
                out[mid] = {"route": route}
        return out


@dataclass
class LocalPickPlace(ScriptedPickPlace):
    """Robots pick what reaches them, from local observations: the plant's own pick-and-place logic.

    Each idle robot takes the unclaimed item on its pick belts with the least belt left inside its reach
    (at least ``min_window`` m, and at least ``min_window_s`` of belt travel: the time an arm takes to get
    there and grip, so it does not chase an item out of reach), or else the highest item with a level,
    uncovered top in a bin it picks from (the top of the pile), and places it on its output belt. A
    setpoint ``{"active": False}`` (a replanner taking the robot out) stops new picks.
    Executed by ``ScriptedPickPlace``.
    """

    reach_margin: float = 0.85
    min_window: float = 0.3
    min_window_s: float = 3.0  # UR20 in Isaac: approach + descend take up to about 3.6 s (90th percentile)
    min_flat: float = 0.7  # bins: the cup tilts to meet a face up to about 45 degrees from level
    lean_within: float = 0.35  # bins: pick spots this close to a wall get the cup leant off it (m)
    lean_deg: float = 25.0  # bins: the most the cup leans off straight up there; bellows cups take ~30
    wall_clearance: float = 0.15  # bins: tool height above the wall top moving in and out
    wrist: float = 0.3  # bins: wrist centre above the item top while gripping, for the 3D reach check
    retry_s: float = 10.0  # an item a robot failed to grip is skipped by it this long, doubling per failure
    retry_max_s: float = 120.0
    _skip: dict[tuple[str, int], float] = field(default_factory=dict)
    _fails: dict[tuple[str, int], int] = field(default_factory=dict)
    _aborts: dict[str, int] = field(default_factory=dict)
    _now: float = 0.0
    place_height: float = 0.01
    top_z: float = 0.8
    _picks: dict[str, list[str]] = field(default_factory=dict)
    _places: dict[str, str] = field(default_factory=dict)
    _claims: dict[str, int] = field(default_factory=dict)
    # optional: robot -> (kinematic chain, tool column pointing out); items it cannot reach are not chosen
    reach_chains: Mapping[str, tuple[Any, int]] = field(default_factory=dict)
    reach_axis_tol_deg: float = 15.0  # how far the cup may be off the face normal and still count as reaching
    reach_memo_s: float = 5.0
    _obs: dict[str, Observation] = field(default_factory=dict)
    _first_q: dict[str, np.ndarray] = field(default_factory=dict)
    _reach_memo: dict[tuple, tuple[bool, float]] = field(default_factory=dict)

    def reset(self, ctx: ControlContext) -> None:
        """Index pick and place belts from the layout."""
        super().reset(ctx)
        self._picks, self._places, self._claims = defaultdict(list), {}, {}
        self._skip, self._aborts, self._fails = {}, {}, {}
        for c in ctx.layout.connections:
            if c.by_ports:
                continue
            if ctx.layout.machine(c.to_machine).kind == "robot":
                self._picks[c.to_machine].append(c.from_machine)
            elif ctx.layout.machine(c.from_machine).kind == "robot":
                self._places[c.from_machine] = c.to_machine

    def act(self, obs: Mapping[str, Observation], ctx: ControlContext) -> dict[str, Action]:
        """Assign locally, then execute."""
        layout = ctx.layout
        local: dict[str, Observation] = {}
        for rid, o in obs.items():
            o = dict(o)
            sp = o.get("setpoint") or {}
            arm = self.arms.get(rid)
            busy = arm is not None and arm.phase != IDLE
            claim = self._claims.get(rid)
            if arm is not None and arm.aborts > self._aborts.get(rid, 0):  # it failed this one: try others
                if claim is not None:
                    n = self._fails[(rid, claim)] = self._fails.get((rid, claim), 0) + 1
                    self._skip[(rid, claim)] = ctx.time + min(self.retry_s * 2 ** (n - 1), self.retry_max_s)
                claim = None
                self._claims.pop(rid, None)
            self._aborts[rid] = arm.aborts if arm is not None else 0
            self._now = ctx.time
            items: Mapping[int, Mapping[str, Any]] = o.get("items", {})
            robot = layout.machine(rid)
            self._obs[rid] = o
            if claim is not None and (
                claim not in items or (not busy and self._key(robot, items[claim], layout) is None)
            ):
                claim = None
            if claim is None and not busy and sp.get("active", True):
                claim = self._choose(robot, items, layout)
            if claim is None:
                self._claims.pop(rid, None)
                o["setpoint"] = None
            else:
                self._claims[rid] = claim
                o["setpoint"] = {"pick": claim, "place": self._place(robot, items[claim], layout)}
                b = self._bin_of(robot, items[claim], layout)
                if b is not None:  # clear the bin's walls on the way in and out
                    wall = float(b.params.get("top_z", self.top_z)) + float(b.params["wall_height"])
                    o["setpoint"]["transit"] = wall + self.wall_clearance
                    lean = self._lean(b, item_top(items[claim]))
                    if lean is not None:
                        o["setpoint"]["tool_axis"] = lean
            local[rid] = o
        return super().act(local, ctx)

    def _choose(
        self, robot: MachineSpec, items: Mapping[int, Mapping[str, Any]], layout: LayoutSpec
    ) -> int | None:
        taken = {c for r, c in self._claims.items() if r != robot.machine_id}
        best: tuple[tuple[int, float], int] | None = None
        for iid, it in items.items():
            why, key = self._judge(robot, int(iid), it, items, layout, taken)
            if why is None and key is not None and (best is None or key < best[0]):
                best = (key, int(iid))
        return None if best is None else best[1]

    def _judge(
        self,
        robot: MachineSpec,
        iid: int,
        it: Mapping[str, Any],
        items: Mapping[int, Mapping[str, Any]],
        layout: LayoutSpec,
        taken: set[int],
    ) -> tuple[str | None, tuple[int, float] | None]:
        """Why this robot would not pick an item now (None: it may), and the item's urgency key."""
        arm = self.arms.get(robot.machine_id)
        if iid in taken:
            return "taken", None
        if self._skip.get((robot.machine_id, iid), -math.inf) > self._now:
            return "skipped", None
        if arm and iid in arm.placed:
            return "placed", None
        key = self._key(robot, it, layout)
        if key is None:
            return self._unpickable(robot, it, layout), None
        if key[0] == 1 and self._covered(iid, it, items):
            return "covered", key
        if self.reach_chains and not self._reaches(robot, it, layout):
            return "kinematically_out", None
        return None, key

    def _reaches(self, robot: MachineSpec, it: Mapping[str, Any], layout: LayoutSpec) -> bool:
        """Whether the arm, within its current joint limits (a fault's included), can put the cup on the item.

        Inverse kinematics on ``reach_chains[robot]`` (a ``robots.chain.Chain`` and the tool column pointing
        out), from the current posture and the first one seen; the result is kept ``reach_memo_s`` seconds.
        """
        rid = robot.machine_id
        o = self._obs.get(rid)
        if rid not in self.reach_chains or o is None or o.get("q") is None or o.get("q_lower") is None:
            return True
        chain, axis = self.reach_chains[rid]
        top = item_top(it)
        b = self._bin_of(robot, it, layout)
        lean = self._lean(b, top) if b is not None else None
        n = np.asarray(lean if lean is not None else it.get("normal", (0.0, 0.0, 1.0)), float)
        lo, hi = np.asarray(o["q_lower"], float), np.asarray(o["q_upper"], float)
        key = (rid, *np.round(top, 2), *np.round(n, 1), *np.round(lo, 2), *np.round(hi, 2))
        hit = self._reach_memo.get(key)
        if hit is not None and self._now - hit[1] < self.reach_memo_s:
            return hit[0]
        q = np.asarray(o["q"], float)
        first = self._first_q.setdefault(rid, q.copy())
        tol = 1.0 - math.cos(math.radians(self.reach_axis_tol_deg))
        ok = chain.reach(top, -n, lo, hi, [q, first], axis=axis, axis_tol=tol, iters=120).q is not None
        self._reach_memo[key] = (ok, self._now)
        return ok

    def _unpickable(self, robot: MachineSpec, it: Mapping[str, Any], layout: LayoutSpec) -> str:
        """Why ``_key`` refused an item."""
        if self._belt_of(robot, it, layout) is not None:
            return "short_window" if self._left(robot, it, layout) is not None else "outside_reach"
        if self._bin_of(robot, it, layout) is None:
            return "not_on_pick_machine"
        if float(it.get("flat", 1.0)) < self.min_flat:
            return "tilted"
        return "outside_reach"

    def explain(self, robot: str, obs: Observation, layout: LayoutSpec) -> dict[int, str]:
        """For every item the robot observes: ``pickable`` or the reason it would not pick it now.

        Uses the same tests as the choice, so a diagnosis cannot drift from what the robot does. Reasons:
        ``taken`` (another robot's claim), ``skipped`` (it failed to grip it recently), ``placed``,
        ``not_on_pick_machine``, ``outside_reach`` (outside the reach margin), ``short_window`` (too little
        belt left in reach), ``tilted`` (top face too steep for the cup), ``kinematically_out`` (no joint
        angles within the current limits reach it; only with ``reach_chains``),
        ``covered`` (another item rests on it).
        """
        spec = layout.machine(robot)
        items: Mapping[int, Mapping[str, Any]] = obs.get("items", {})
        self._obs[robot] = obs
        taken = {c for r, c in self._claims.items() if r != robot}
        return {
            int(i): self._judge(spec, int(i), it, items, layout, taken)[0] or "pickable"
            for i, it in items.items()
        }

    def _key(self, robot: MachineSpec, it: Mapping[str, Any], layout: LayoutSpec) -> tuple[int, float] | None:
        """How urgent an item is for this robot, or None if it cannot pick it (smaller first).

        On a belt: the least belt left inside reach. In a bin: the top of the pile first, and only items
        whose top face is level enough for the cup.
        """
        left = self._left(robot, it, layout)
        if left is not None:
            belt = self._belt_of(robot, it, layout)
            speed = abs(float(belt.params.get("speed", 0.0))) if belt is not None else 0.0
            return (0, left) if left >= max(self.min_window, speed * self.min_window_s) else None
        if self._bin_of(robot, it, layout) is None or float(it.get("flat", 1.0)) < self.min_flat:
            return None
        top = item_top(it)
        mount = float(
            robot.params.get(
                "mount_height", ROBOTS[robot.asset].mount_height if robot.asset in ROBOTS else 0.0
            )
        )
        shoulder = (*robot.pose.xy, robot.pose.z + mount)
        wrist = (float(top[0]), float(top[1]), float(top[2]) + self.wrist)
        if math.dist(wrist, shoulder) > float(robot.params["reach"]) * self.reach_margin:
            return None  # out of reach in 3D: a pile is higher than a belt
        return (1, -float(top[2]))

    def _covered(self, iid: int, it: Mapping[str, Any], items: Mapping[int, Mapping[str, Any]]) -> bool:
        """Whether another item lies on this one anywhere (lifting it would drag that item along)."""
        return any(jid != iid and rests_on(o, it) for jid, o in items.items())

    def _lean(self, b: MachineSpec, top: np.ndarray) -> tuple[float, float, float] | None:
        """Tool axis leaning off the walls a pick spot is within ``lean_within`` of, up to ``lean_deg``.

        The arm's wrist sits about 0.4 m above the cup; straight down next to a wall, it rests on the wall.
        """
        if self.lean_within <= 0 or self.lean_deg <= 0:
            return None
        lx, ly = b.pose.inverse().point(float(top[0]), float(top[1]))
        away = np.zeros(2)
        halves = (float(b.params["length"]) / 2, float(b.params["width"]) / 2)
        for i, (c, half) in enumerate(zip((lx, ly), halves, strict=True)):
            away[i] += max(0.0, 1.0 - (c + half) / self.lean_within)  # near the low wall: lean to +
            away[i] -= max(0.0, 1.0 - (half - c) / self.lean_within)
        size = float(np.linalg.norm(away))
        if size < 1e-9:
            return None
        cy, sy = math.cos(b.pose.yaw), math.sin(b.pose.yaw)
        d = np.array([cy * away[0] - sy * away[1], sy * away[0] + cy * away[1]]) / size
        tilt = math.radians(self.lean_deg) * min(size, 1.0)
        return (float(d[0] * math.sin(tilt)), float(d[1] * math.sin(tilt)), math.cos(tilt))

    def _bin_of(self, robot: MachineSpec, it: Mapping[str, Any], layout: LayoutSpec) -> MachineSpec | None:
        x, y, _ = it["position"]
        for bid in self._picks.get(robot.machine_id, []):
            b = layout.machine(bid)
            if b.kind != "bin" or b.footprint is None:
                continue
            lx, ly = b.pose.inverse().point(x, y)
            if abs(lx) <= b.footprint.length / 2 and abs(ly) <= b.footprint.width / 2:
                return b
        return None

    def _belt_of(self, robot: MachineSpec, it: Mapping[str, Any], layout: LayoutSpec) -> MachineSpec | None:
        x, y, _ = it["position"]
        for bid in self._picks.get(robot.machine_id, []):
            belt = layout.machine(bid)
            s = along(belt, x, y)
            if s is None or belt.footprint is None:
                continue
            _, ly = belt.pose.inverse().point(x, y)
            if (
                0.0 <= s <= belt.footprint.length
                and abs(ly - belt.footprint.center_y) <= belt.footprint.width / 2
            ):
                return belt
        return None

    def _left(self, robot: MachineSpec, it: Mapping[str, Any], layout: LayoutSpec) -> float | None:
        """Metres of belt the item still travels inside the robot's shrunk reach, or None."""
        belt = self._belt_of(robot, it, layout)
        line = None if belt is None else belt.centreline()
        if belt is None or line is None:
            return None
        s = along(belt, it["position"][0], it["position"][1])
        window = chord(robot.pose.xy, float(robot.params["reach"]) * self.reach_margin, *line)
        if s is None or window is None or not window[0] <= s <= window[1]:
            return None
        return window[1] - s

    def _place(
        self, robot: MachineSpec, it: Mapping[str, Any], layout: LayoutSpec
    ) -> tuple[float, float, float]:
        belt = layout.machine(self._places[robot.machine_id])
        z = float(belt.params.get("top_z", self.top_z)) + item_height(it) + self.place_height
        line = belt.centreline()
        if line is None:
            return (belt.pose.x, belt.pose.y, z)
        (ax, ay), (bx, by) = line
        length = math.hypot(bx - ax, by - ay)
        s = min(max(along(belt, *robot.pose.xy) or 0.0, 0.3), length - 0.3)
        return (ax + (bx - ax) * s / length, ay + (by - ay) * s / length, z)
