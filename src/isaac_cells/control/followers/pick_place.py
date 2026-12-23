"""Scripted pick-and-place: follows a robot's assignment setpoint. Pure Python.

The setpoint is ``{"pick": item_id, "place": (x, y, z)}``, where ``place`` is where the tool should be when
the item sits on the output belt, plus an optional ``transit`` height: the tool stays at or above it moving
to the item and the held item clears it leaving (a bin's wall top). The robot moves above the item, follows
it down with suction on until attached, lifts, moves above the place point, waits until the spot is clear,
lowers, releases, and rises. No timers: each step ends when its condition is met; with no assignment the robot
returns home and idles.

Observations used: ``tool_position``, ``tool_orientation``, ``base_position`` (optional), ``holding`` (item id
or None) and ``items`` (items in reach: id -> ``position``, ``size``). Actions: ``ee_pose`` (position,
orientation) and ``gripper`` (bool).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from isaac_cells.registry import Registry
from isaac_cells.spatial import quat_from_axis_angle, quat_from_yaw, quat_mul, quat_to_matrix

from ..interface import Action, ControlContext, ControllerSpec, Observation

IDLE, APPROACH, DESCEND, LIFT, MOVE, OVER, LOWER, RELEASE, RETREAT = (
    "idle",
    "approach",
    "descend",
    "lift",
    "move",
    "over",
    "lower",
    "release",
    "retreat",
)


def item_top(item: Mapping[str, Any]) -> np.ndarray:
    """Centre of the item's top face.

    From ``top`` when the plant reports it (any face may be up), else from an upright item's ``size``.
    """
    if item.get("top") is not None:
        return np.asarray(item["top"], float)
    return np.asarray(item["position"], float) + np.array([0.0, 0.0, float(item["size"][2]) / 2])


def item_normal(item: Mapping[str, Any]) -> np.ndarray:
    """Outward normal of the item's top face (``normal`` when reported, else straight up)."""
    n = np.asarray(item.get("normal", (0.0, 0.0, 1.0)), float)
    return n / float(np.linalg.norm(n))


def item_corners(item: Mapping[str, Any]) -> np.ndarray:
    """The item's eight box corners (8, 3), from ``orientation`` when reported, else upright."""
    rot = quat_to_matrix(item.get("orientation", (1.0, 0.0, 0.0, 0.0)))
    half = np.asarray(item["size"], float) / 2
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return np.asarray(item["position"], float) + (signs * half) @ rot.T


def _hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull of 2D points, counter-clockwise (monotone chain)."""
    p = sorted(map(tuple, pts))
    if len(p) < 3:
        return np.asarray(p)

    def side(o: tuple, a: tuple, b: tuple) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo: list[tuple] = []
    hi: list[tuple] = []
    for q in p:
        while len(lo) >= 2 and side(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(p):
        while len(hi) >= 2 and side(hi[-2], hi[-1], q) <= 0:
            hi.pop()
        hi.append(q)
    return np.asarray(lo[:-1] + hi[:-1])


def _inside(pts: np.ndarray, poly: np.ndarray, margin: float) -> np.ndarray:
    """Which 2D points lie inside a counter-clockwise convex outline, at least ``margin`` from its edges."""
    inside = np.ones(len(pts), bool)
    for i in range(len(poly)):
        e = poly[(i + 1) % len(poly)] - poly[i]
        norm = float(np.linalg.norm(e))
        if norm < 1e-9:
            continue
        cross = (e[0] * (pts[:, 1] - poly[i][1]) - e[1] * (pts[:, 0] - poly[i][0])) / norm
        inside &= cross >= margin
    return inside


_GRID = np.stack(np.meshgrid(*[np.linspace(-1.0, 1.0, 6)] * 3, indexing="ij"), -1).reshape(-1, 3)


def rests_on(
    upper: Mapping[str, Any], lower: Mapping[str, Any], gap: float = 0.04, margin: float = 0.02
) -> bool:
    """Whether ``upper`` lies on ``lower``'s top face, so lifting ``lower`` would drag it along.

    Part of ``upper``'s volume (a grid of points through its box) lies over ``lower``'s outline (at least
    ``margin`` inside it) within ``gap`` of ``lower``'s top face, taken as a plane, so a tilted face counts
    where it is high. A side neighbour only touches the outline, so it does not count; neither does an item
    that is not higher.
    """
    face = item_top(lower)
    n = item_normal(lower)
    cu, cl = item_corners(upper), item_corners(lower)
    if (
        float(cu[:, 2].max()) <= float(cl[:, 2].max()) + 0.02
        or float(cu[:, 2].min()) > float(cl[:, 2].max()) + gap
    ):
        return False
    reach = float(np.linalg.norm(upper["size"]) + np.linalg.norm(lower["size"])) / 2
    if math.dist(upper["position"][:2], lower["position"][:2]) > reach:
        return False
    rot = quat_to_matrix(upper.get("orientation", (1.0, 0.0, 0.0, 0.0)))
    pts = np.asarray(upper["position"], float) + (_GRID * np.asarray(upper["size"], float) / 2) @ rot.T
    pts = pts[_inside(pts[:, :2], _hull(cl[:, :2]), margin)]
    if not len(pts):
        return False
    # each point's height above the top face's plane (a tilted face slopes)
    above = (pts - face) @ n / max(float(n[2]), 0.3)
    return bool((np.abs(above) <= gap).any())


def item_height(item: Mapping[str, Any]) -> float:
    """The item's height as it lies (``height`` when reported, else ``size[2]``)."""
    return float(item.get("height", item["size"][2]))


def held_size(item: Mapping[str, Any]) -> np.ndarray:
    """Footprint and height of an item as it is held: its other two sizes, then its height as it lies."""
    size = [float(v) for v in item["size"]]
    h = item_height(item)
    rest = list(size)
    rest.remove(min(rest, key=lambda v: abs(v - h)))
    return np.array([*rest, h])


def _align(normal: np.ndarray) -> np.ndarray | None:
    """The smallest rotation taking straight up to ``normal`` (None when it is up already)."""
    axis = np.cross([0.0, 0.0, 1.0], normal)
    sin = float(np.linalg.norm(axis))
    if sin < 1e-6:
        return None
    return quat_from_axis_angle(axis / sin, float(np.arctan2(sin, normal[2])))


def _within_turns(a: float, lo: float, hi: float) -> float:
    """``a`` moved by whole turns into [lo, hi] (the base joint's range as angles), clipped if it cannot."""
    if np.isfinite(lo) and a < lo:
        a += 2 * np.pi * np.ceil((lo - a) / (2 * np.pi))
    if np.isfinite(hi) and a > hi:
        a -= 2 * np.pi * np.ceil((a - hi) / (2 * np.pi))
    return float(np.clip(a, lo, hi))


def _turn_via_home(a0: float, a1: float, home: float, lo: float, hi: float) -> float:
    """The goal angle within half a turn of home: the swing passes the home side (no wind-up)."""
    return _within_turns(a1 + 2 * np.pi * round((home - a1) / (2 * np.pi)), lo, hi)


def _turn_shortest(a0: float, a1: float, home: float, lo: float, hi: float) -> float:
    """The goal angle nearest the current one, unless that is past the base joint's limits."""
    return _within_turns(a1 + 2 * np.pi * round((a0 - a1) / (2 * np.pi)), lo, hi)


TURNS: Registry[Callable[[float, float, float, float, float], float]] = Registry("base turn rule")
TURNS.add("via_home", _turn_via_home)
TURNS.add("shortest", _turn_shortest)


def _polar(p: np.ndarray, base: np.ndarray) -> tuple[float, float, float]:
    dx, dy = p[0] - base[0], p[1] - base[1]
    return float(np.hypot(dx, dy)), float(np.arctan2(dy, dx)), float(p[2])


@dataclass
class _Arm:
    """Per-robot memory."""

    home: np.ndarray | None = None
    base: np.ndarray | None = None
    mount: tuple[float, float] | None = None  # the pedestal's top height and half diagonal (m)
    base_q: tuple[float, float, float] | None = None  # base joint at home, and its lower and upper limits
    angle: float | None = None
    home_angle: float | None = None
    low_z: float = 0.0
    belt_v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    held_size: np.ndarray | None = None
    rise_since: float | None = None
    unsafe: int = 0
    seen: dict[int, tuple[float, np.ndarray]] = field(default_factory=dict)
    vel: dict[int, np.ndarray] = field(default_factory=dict)
    prev_pos: dict[int, np.ndarray] = field(default_factory=dict)
    low_since: float = 0.0
    orientation: tuple[float, ...] | None = None
    target: np.ndarray | None = None
    phase: str = IDLE
    item: int | None = None
    place: np.ndarray | None = None
    since: float = 0.0
    lift_z: float = 0.0
    last_seen: dict[int, tuple[float, np.ndarray]] = field(default_factory=dict)
    picks: int = 0
    placed: set[int] = field(default_factory=set)
    aborts: int = 0
    transit: float = 0.0  # lowest tool height while moving to and from the pick spot (a bin's walls)
    descend_from: float = 0.0
    align: np.ndarray | None = None  # turns the tool's axis onto a tilted face's normal
    lean: np.ndarray | None = None  # tool axis for a level face, leaning off a wall (setpoint ``tool_axis``)
    offset: float = 0.0  # tool distance from the face along its normal while gripping
    best: float = np.inf  # closest the tool has come to its approach goal, and since when
    best_since: float = 0.0
    pick_from: np.ndarray | None = None  # where the held item was gripped, to put it back
    returning: bool = False  # carrying the item back: it could not be lifted clear or carried on


@dataclass
class ScriptedPickPlace:
    """Pick-and-place for every robot it is attached to.

    ``hover``: height above the pick point (and any item within ``neighbour_radius``) while approaching, and
    above the place point while carrying (m). ``wait_offset``: how far from the place point, toward the
    robot, the item waits for the spot to clear (m). ``swing_radius``: distance from the base the item is
    pulled in to before the arm swings round with it (m). ``speed``: tool speed limit (m/s).
    ``tolerance``: how close counts as arrived (m). ``press``: how far below the item top the tool aims while
    gripping.
    ``clearance``: free radius (m) around the place point before lowering. ``timeout``: seconds a grip or
    release may take before the assignment is dropped (``approach_timeout``: seconds an approach may go
    without getting closer). ``stall_time``: seconds the tool may stop descending
    while lowering before it releases. ``turn``: which way the base swings, a key of ``TURNS``.
    ``carry_timeout``: seconds a carry may make no headway before the item is put back where it was gripped.
    A held item is carried above the robot's pedestal (observation ``mount``) when its path crosses it.
    """

    hover: float = 0.15
    wait_offset: float = 0.5
    neighbour_radius: float = 0.6
    swing_radius: float = 0.55
    margin: float = 0.05
    tool_radius: float = 0.08
    rise_timeout: float = 3.0
    place_press: float = 0.012
    predict_s: float = 1.0
    settle: float = 0.15
    speed: float = 1.2
    tolerance: float = 0.02
    press: float = 0.01
    clearance: float = 0.12
    lead: float = 0.15
    descend_speed: float = 0.4
    timeout: float = 3.0
    approach_timeout: float = 6.0
    standoff: float = 0.08  # come straight down to this far off the face, then in along its normal
    stall_time: float = 0.3
    turn: str = "via_home"  # base swing direction, a key of TURNS
    carry_timeout: float = 6.0  # seconds a carry may make no headway before the item is put back
    period: float = 1.0 / 60.0
    arms: dict[str, _Arm] = field(default_factory=dict)
    _last_time: float | None = None

    def spec(self) -> ControllerSpec:
        """Runs every tick; local observations only."""
        return ControllerSpec(period=self.period)

    def reset(self, ctx: ControlContext) -> None:
        """Forget all state."""
        self.arms.clear()
        self._last_time = None

    def act(self, obs: Mapping[str, Observation], ctx: ControlContext) -> dict[str, Action]:
        """One action per robot."""
        dt = 0.0 if self._last_time is None else ctx.time - self._last_time
        self._last_time = ctx.time
        return {rid: self._step(rid, o, ctx.time, dt) for rid, o in obs.items()}

    # helpers
    def _velocity(self, arm: _Arm, item: int, pos: np.ndarray, now: float) -> np.ndarray:
        prev = arm.last_seen.get(item)
        arm.last_seen = {item: (now, pos)}
        if prev is None or now - prev[0] <= 0:
            return np.zeros(3)
        v = (pos - prev[1]) / (now - prev[0])
        v[2] = 0.0
        return v

    def _go(self, arm: _Arm, goal: np.ndarray, dt: float) -> None:
        """Move the target toward ``goal`` at ``speed``.

        With a known base the path is straight in (radius, angle, height) about the base axis, so the tool
        swings round the robot instead of passing over its base (a shoulder singularity).
        """
        assert arm.target is not None
        step = self.speed * dt
        if arm.base is None:
            delta = goal - arm.target
            dist = float(np.linalg.norm(delta))
            arm.target = goal.copy() if dist <= step or dt == 0 else arm.target + delta * (step / dist)
            return
        (r0, a0, z0), (r1, a1, z1) = _polar(arm.target, arm.base), _polar(goal, arm.base)
        if arm.angle is None or arm.home_angle is None:
            arm.home_angle = arm.angle = _polar(arm.home, arm.base)[1] if arm.home is not None else a0
        # start from where the target is (other phases set it directly), unwrapped next to the last angle so
        # the swing stays within half a turn of home (no joint wind-up)
        a0 += 2 * np.pi * round((arm.angle - a0) / (2 * np.pi))
        a1 = TURNS[self.turn](a0, a1, arm.home_angle, *self._turn_range(arm))
        da = a1 - a0
        d = np.array([r1 - r0, da * max(r0, r1, 0.3), z1 - z0])
        dist = float(np.linalg.norm(d))
        if dist <= step or dt == 0:
            arm.target, arm.angle = goal.copy(), a1
            return
        f = step / dist
        arm.angle = a0 + da * f
        r, a, z = r0 + (r1 - r0) * f, a0 + da * f, z0 + (z1 - z0) * f
        arm.target = np.array([arm.base[0] + r * np.cos(a), arm.base[1] + r * np.sin(a), z])

    def _turn_range(self, arm: _Arm) -> tuple[float, float]:
        """The base's reachable angles about its axis, from its joint limits (0.1 rad inside them)."""
        if arm.base_q is None or arm.home_angle is None:
            return -np.inf, np.inf
        q0, lo, hi = arm.base_q
        return arm.home_angle + lo - q0 + 0.1, arm.home_angle + hi - q0 - 0.1

    def _stalled(self, arm: _Arm, dist: float, now: float) -> bool:
        """Whether the tool has come no closer to its goal (by 1 cm) for ``carry_timeout`` seconds."""
        if dist < arm.best - 0.01:
            arm.best, arm.best_since = dist, now
        return now - arm.best_since > self.carry_timeout

    def _put_back(self, arm: _Arm, now: float) -> None:
        """Carry the held item back to where it was gripped and set it down there."""
        if arm.pick_from is None or arm.held_size is None:
            arm.aborts += 1
            self._enter(arm, RETREAT, now)
            return
        arm.returning = True
        arm.place = arm.pick_from + np.array([0.0, 0.0, 0.01])
        self._enter(arm, OVER, now)

    def _enter(self, arm: _Arm, phase: str, now: float) -> None:
        arm.phase, arm.since = phase, now
        arm.rise_since = None  # climbing time is capped per phase, so an out-of-reach height cannot loop
        arm.best, arm.best_since = np.inf, now
        if phase != DESCEND:
            arm.align = None  # level again once it lifts (or gives up)

    def _step(self, rid: str, o: Observation, now: float, dt: float) -> Action:
        arm = self.arms.setdefault(rid, _Arm())
        tool = np.asarray(o["tool_position"], float)
        if arm.home is None:
            arm.home, arm.orientation, arm.target = tool.copy(), tuple(o["tool_orientation"]), tool.copy()
            if o.get("base_position") is not None:
                arm.base = np.asarray(o["base_position"], float)
            if o.get("q") is not None and o.get("q_lower") is not None and o.get("q_upper") is not None:
                arm.base_q = (float(o["q"][0]), float(o["q_lower"][0]), float(o["q_upper"][0]))
            if o.get("mount") is not None:
                arm.mount = (float(o["mount"][0]), float(o["mount"][1]))
        assert arm.home is not None and arm.target is not None
        items: Mapping[int, Mapping[str, Any]] = o.get("items", {})
        self._track(arm, items, now)
        holding = o.get("holding")
        sp = o.get("setpoint") or {}
        grip = arm.phase in (DESCEND, LIFT, MOVE, OVER, LOWER)
        item = items.get(arm.item) if arm.item is not None else None
        near = float(np.linalg.norm(arm.target - tool)) <= self.tolerance * 2

        if arm.phase == IDLE:
            self._go_clear(arm, tool, [arm.home], self._tool_req(arm, tool, [arm.home], items), dt)
            pick = sp.get("pick")
            if pick is not None and pick in items and pick not in arm.placed and sp.get("place") is not None:
                arm.item, arm.place = int(pick), np.asarray(sp["place"], float)
                arm.transit = float(sp.get("transit", 0.0))
                arm.lean = None if sp.get("tool_axis") is None else np.asarray(sp["tool_axis"], float)
                self._enter(arm, APPROACH, now)
        elif arm.phase in (APPROACH, DESCEND) and (item is None or sp.get("pick") != arm.item):
            arm.aborts += 1
            self._enter(arm, RETREAT, now)
        elif arm.phase == APPROACH:
            assert item is not None
            pos = np.asarray(item["position"], float)
            top = item_top(item)
            v = self._velocity(arm, int(arm.item if arm.item is not None else -1), pos, now)
            goal = top + v * self.lead
            goal[2] = self._clear_height(pos, float(top[2]), items) + self.hover  # above taller neighbours
            goal[2] = max(goal[2], arm.transit)
            others = {k: x for k, x in items.items() if k != arm.item}
            req = max(self._tool_req(arm, tool, [goal], others), arm.transit)
            self._go_clear(arm, tool, [goal], req, dt)
            dist = float(np.linalg.norm(goal - tool))
            if dist < arm.best - 0.01:
                arm.best, arm.best_since = dist, now
            if np.linalg.norm((goal - tool)[:2]) <= self.tolerance * 2 and abs(goal[2] - tool[2]) < 0.05:
                arm.descend_from = float(tool[2] - top[2])
                arm.offset = self.standoff
                self._enter(arm, DESCEND, now)
            elif (
                now - arm.best_since > self.approach_timeout
            ):  # no closer for a while: out of reach or blocked
                arm.aborts += 1
                self._enter(arm, RETREAT, now)
        elif arm.phase == DESCEND:
            assert item is not None
            pos = np.asarray(item["position"], float)
            top = item_top(item)
            v = self._velocity(arm, int(arm.item if arm.item is not None else -1), pos, now)
            n = item_normal(item)
            if arm.lean is not None:  # lean the tool off a wall by as much as it leans off straight up
                n = n + arm.lean - np.array([0.0, 0.0, 1.0])
                n = n / np.linalg.norm(n)
            arm.align = _align(n)  # the cup meets a tilted face square on
            stand = top + v * self.lead + n * self.standoff
            assert arm.target is not None
            if arm.target[2] > stand[2] + 1e-6:  # down to the standoff above the face, following the item
                arm.target[:2] = stand[:2]
                arm.target[2] = max(stand[2], arm.target[2] - self.descend_speed * dt)
            else:  # then in along the face's normal until the cup presses on it
                arm.offset = max(-self.press, arm.offset - self.descend_speed * dt)
                arm.target = top + v * self.lead + n * arm.offset
            if holding is not None and holding != arm.item:  # gripped another item (one under it in a pile)
                arm.aborts += 1
                self._enter(arm, RETREAT, now)
            elif holding == arm.item:
                arm.picks += 1
                arm.pick_from, arm.returning = top.copy(), False
                arm.belt_v = v.copy()
                arm.prev_pos = {}
                assert arm.place is not None
                others = {k: x for k, x in items.items() if k != arm.item}
                arm.held_size = held_size(item)
                clear = self._clear_height(pos, 0.0, others) + float(arm.held_size[2]) + 0.02
                path = self._transfer_path(arm, tool)
                arm.lift_z = max(float(arm.place[2]) + self.hover, float(tool[2]), clear + self.hover)
                arm.lift_z = max(arm.lift_z, self._held_req(arm, tool, path, others))
                arm.lift_z = max(
                    arm.lift_z, arm.transit + float(arm.held_size[2])
                )  # the item clears the walls
                arm.low_z, arm.low_since = float(tool[2]), now
                self._enter(arm, LIFT, now)
            elif (
                now - arm.since > self.timeout + max(arm.descend_from - self.hover, 0.0) / self.descend_speed
            ):
                arm.aborts += 1  # the timeout counts from the hover height: a deep bin takes longer
                self._enter(arm, RETREAT, now)
        elif arm.phase == LIFT:  # rise while moving with the items around it, so none of them hits it
            assert arm.target is not None
            arm.target[:2] += self._neighbour_velocity(arm, tool, items, dt)[:2] * dt
            others = {k: x for k, x in items.items() if k != arm.item}
            arm.lift_z = max(arm.lift_z, self._held_req(arm, tool, self._transfer_path(arm, tool), others))
            goal = np.array([arm.target[0], arm.target[1], arm.lift_z])
            self._go(arm, goal, dt)
            if tool[2] > arm.low_z + 0.002:
                arm.low_z, arm.low_since = float(tool[2]), now
            # risen, or risen as far as it can
            risen = tool[2] >= goal[2] - 0.05
            walls = arm.transit + float(arm.held_size[2]) if arm.held_size is not None else 0.0
            stuck = not risen and now - arm.low_since > self.stall_time
            if stuck and arm.transit > 0 and tool[2] < walls - 0.05:
                self._put_back(arm, now)  # stuck below the walls: it cannot leave the bin
            elif risen or now - arm.low_since > self.stall_time:
                assert arm.place is not None  # never carry lower than over the place belt
                arm.lift_z = max(min(arm.lift_z, float(tool[2])), float(arm.place[2]) + self.hover)
                self._enter(arm, MOVE, now)
        elif arm.phase == MOVE:
            # carry at lift_z where the arm can; insist only on real clearance (items, the place belt), or an
            # arm that cannot hold lift_z far out climbs back in and goes out again: it shakes
            assert arm.place is not None
            others = {k: x for k, x in items.items() if k != arm.item}
            path = self._transfer_path(arm, tool)[:-1]  # (pull-in point,) wait point
            floor = float(arm.place[2]) + self.hover
            req = max(self._held_req(arm, tool, path, others), floor)
            self._go_clear(arm, tool, path, req, dt, now)
            if np.linalg.norm((path[-1] - tool)[:2]) <= self.tolerance * 2 and self._clear(arm, items, tool):
                self._enter(arm, OVER, now)
            elif self._stalled(arm, float(np.linalg.norm((path[-1] - tool)[:2])), now) and self._clear(
                arm, items, tool
            ):
                self._put_back(arm, now)  # it makes no headway with a clear place spot: give the item up
        elif arm.phase == OVER:
            assert arm.place is not None
            others = {k: x for k, x in items.items() if k != arm.item}
            floor = float(arm.place[2]) + self.hover
            goal = np.array([arm.place[0], arm.place[1], floor])
            req = max(self._held_req(arm, tool, [goal], others), floor)
            self._go_clear(arm, tool, [goal], req, dt, now)
            if np.linalg.norm((goal - tool)[:2]) <= self.tolerance * 2 and tool[2] >= req - 0.05:
                arm.low_z, arm.low_since = float(tool[2]), now
                self._enter(arm, LOWER, now)
            elif self._stalled(arm, float(np.linalg.norm(goal - tool)), now):
                if arm.returning:  # cannot even get back: let go where it is
                    arm.aborts += 1
                    self._enter(arm, RETREAT, now)
                else:
                    self._put_back(arm, now)
        elif arm.phase == LOWER:  # set the item down on the belt (press into it), let go once it rests
            assert arm.place is not None
            down = arm.place - np.array([0.0, 0.0, self.place_press])
            self._go(arm, down, dt)
            if tool[2] < arm.low_z - 0.002:
                arm.low_z, arm.low_since = float(tool[2]), now
            stalled = now - arm.low_since > self.stall_time  # the item rests on the belt already
            if tool[2] <= down[2] + 0.005 or stalled:
                self._enter(arm, RELEASE, now)
        elif arm.phase == RELEASE:
            grip = False
            if holding is None and now - arm.since >= self.settle:  # hold still while the item settles
                if arm.returning:
                    arm.aborts += 1  # put back where it came from: a failed pick
                elif arm.item is not None:
                    arm.placed.add(arm.item)
                self._enter(arm, RETREAT, now)
        elif arm.phase == RETREAT:
            goal = np.array([tool[0], tool[1], arm.home[2]])
            self._go(arm, goal, dt)
            if (near and abs(tool[2] - arm.home[2]) < 0.05) or now - arm.since > self.timeout:
                arm.item, arm.place, arm.returning = None, None, False
                self._enter(arm, IDLE, now)
        if holding is None and arm.phase in (LIFT, MOVE, OVER, LOWER):  # dropped on the way
            arm.aborts += 1
            self._enter(arm, RETREAT, now)
            grip = False
        return {"ee_pose": (tuple(arm.target), self._orientation(arm)), "gripper": grip}

    def _orientation(self, arm: _Arm) -> tuple[float, ...]:
        """Home tool orientation turned about z by the arm's swing, so a held item turns with the robot.

        While gripping a tilted face it is also turned so the tool's axis meets the face square on.
        """
        if arm.base is None or arm.home_angle is None or arm.target is None or arm.orientation is None:
            q0 = np.asarray(arm.orientation or (1.0, 0.0, 0.0, 0.0), float)
            return tuple(float(x) for x in (quat_mul(arm.align, q0) if arm.align is not None else q0))
        a = _polar(arm.target, arm.base)[1]
        ref = arm.angle if arm.angle is not None else arm.home_angle
        a += 2 * np.pi * round((ref - a) / (2 * np.pi))
        q = quat_mul(quat_from_yaw(a - arm.home_angle), arm.orientation)
        if arm.align is not None:
            q = quat_mul(arm.align, q)
        return tuple(float(x) for x in q)

    def _transfer_path(self, arm: _Arm, tool: np.ndarray) -> list[np.ndarray]:
        """Waypoints from the tool to the place point: pull in (if the swing is large), wait point, place."""
        assert arm.place is not None
        wait = self._wait_point(arm)
        path = [wait, np.array([arm.place[0], arm.place[1], wait[2]])]
        if arm.base is not None:
            r_t, a_t, _ = _polar(tool, arm.base)
            turn = abs((_polar(wait, arm.base)[1] - a_t + np.pi) % (2 * np.pi) - np.pi)
            if turn > 0.2 and r_t > self.swing_radius + 0.05:
                r = self.swing_radius
                pull = arm.base[:2] + r * np.array([np.cos(a_t), np.sin(a_t)])
                path.insert(0, np.array([pull[0], pull[1], wait[2]]))
        return path

    def _samples(self, arm: _Arm, start: np.ndarray, waypoints: list[np.ndarray]) -> np.ndarray:
        """Horizontal points along the path ``_go`` takes through ``waypoints`` (arcs about the base)."""
        pts, a_prev = [np.asarray(start, float)[:2]], None
        cur = np.asarray(start, float)
        for wp in waypoints:
            if arm.base is None:
                pts += [cur[:2] + (wp[:2] - cur[:2]) * f for f in np.linspace(0, 1, 9)[1:]]
            else:
                (r0, a0, _), (r1, a1, _) = _polar(cur, arm.base), _polar(wp, arm.base)
                if a_prev is not None:
                    a0 = a_prev
                elif arm.angle is not None:
                    a0 += 2 * np.pi * round((arm.angle - a0) / (2 * np.pi))
                ref = arm.home_angle if arm.home_angle is not None else a0
                a1 = TURNS[self.turn](a0, a1, ref, *self._turn_range(arm))
                for f in np.linspace(0, 1, 13)[1:]:
                    r, a = r0 + (r1 - r0) * f, a0 + (a1 - a0) * f
                    pts.append(arm.base[:2] + r * np.array([np.cos(a), np.sin(a)]))
                a_prev = a1
            cur = np.asarray(wp, float)
        return np.array(pts)

    def _req(
        self,
        pts: np.ndarray,
        radius: float,
        hang: float,
        items: Mapping[int, Mapping[str, Any]],
        vel: Mapping[int, np.ndarray] | None = None,
    ) -> float:
        """Lowest tool height keeping a body (``radius``, hanging ``hang`` below the tool) clear of items.

        An item counts if the path, or the item itself moving on at its velocity ``vel`` for
        ``predict_s``, comes closer to the body than it is now.
        """
        if not items:
            return 0.0
        ids = list(items)
        pos = np.array([items[k]["position"] for k in ids], float)
        size = np.array([items[k]["size"] for k in ids], float)
        v = np.array([(vel or {}).get(k, np.zeros(3)) for k in ids], float)
        reach = radius + np.hypot(size[:, 0], size[:, 1]) / 2 + self.margin
        steps = np.linspace(0.0, self.predict_s, 5)
        fut = pos[None, :, :2] + steps[:, None, None] * v[None, :, :2]  # (time, item, xy)
        d = np.hypot(pts[None, :, None, 0] - fut[:, None, :, 0], pts[None, :, None, 1] - fut[:, None, :, 1])
        now = d[0, 0]  # tool to each item, now
        d[0, 0] = np.inf
        ahead = d.min(axis=(0, 1))
        near = (ahead < reach) & (ahead < now - 0.01)  # only items the path (or their motion) comes closer to
        if not near.any():
            return 0.0
        return float(np.max(pos[near, 2] + size[near].max(axis=1) / 2)) + hang + self.margin

    def _held_req(
        self, arm: _Arm, tool: np.ndarray, waypoints: list[np.ndarray], items: Mapping[int, Mapping[str, Any]]
    ) -> float:
        size = arm.held_size if arm.held_size is not None else np.zeros(3)
        radius = float(np.hypot(size[0], size[1])) / 2 + 0.05  # held off-centre by up to a few cm
        pts = self._samples(arm, tool, waypoints)
        req = self._req(pts, radius, float(np.max(size)), items, arm.vel)
        if arm.mount is not None and arm.base is not None and arm.held_size is not None:
            top, half = arm.mount  # the held item swings over the robot's own pedestal: carry it above
            if float(np.min(np.hypot(*(pts - arm.base[:2]).T))) < half + radius:
                req = max(req, top + float(np.max(size)) + self.margin)
        return req

    def _tool_req(
        self, arm: _Arm, tool: np.ndarray, waypoints: list[np.ndarray], items: Mapping[int, Mapping[str, Any]]
    ) -> float:
        return self._req(self._samples(arm, tool, waypoints), self.tool_radius, 0.0, items, arm.vel)

    def _go_clear(
        self,
        arm: _Arm,
        tool: np.ndarray,
        waypoints: list[np.ndarray],
        req: float,
        dt: float,
        now: float = 0.0,
    ) -> None:
        """Follow ``waypoints`` no lower than ``req``; below it, climb first (see ``_rise_point``).

        Climbing is capped at ``rise_timeout`` per phase; past it (``req`` out of reach) the arm goes on
        anyway, counted in ``unsafe``.
        """
        assert arm.target is not None
        if tool[2] < req - 0.03 and float(np.linalg.norm((waypoints[0] - tool)[:2])) > self.tolerance * 2:
            if arm.rise_since is None:
                arm.rise_since = now
            if now - arm.rise_since < self.rise_timeout or now == 0.0:
                self._go(arm, self._rise_point(arm, req), dt)
                return
            if arm.rise_since > -np.inf:  # count each give-up once
                arm.unsafe += 1
                arm.rise_since = -np.inf
        goal = waypoints[0].copy()
        goal[2] = max(float(goal[2]), req)
        self._go(arm, goal, dt)

    def _rise_point(self, arm: _Arm, req: float) -> np.ndarray:
        """Where to climb to ``req``: up, and in toward the base if out past ``swing_radius``.

        Near the base the arm reaches higher and is off the belt, so it does not wait over oncoming items. It
        pulls in across the belt only, never back against the belt's motion.
        """
        assert arm.target is not None
        goal = np.array([arm.target[0], arm.target[1], req])
        if arm.base is not None:
            r, a, _ = _polar(arm.target, arm.base)
            if r > self.swing_radius:
                d = arm.base[:2] + self.swing_radius * np.array([np.cos(a), np.sin(a)]) - goal[:2]
                v = arm.belt_v[:2]
                if float(np.hypot(*v)) > 0.05:  # never back against the belt, into the items behind
                    u = v / float(np.hypot(*v))
                    d -= min(0.0, float(d @ u)) * u
                goal[:2] += d
        return goal

    def _neighbour_velocity(
        self, arm: _Arm, tool: np.ndarray, items: Mapping[int, Mapping[str, Any]], dt: float
    ) -> np.ndarray:
        """Mean horizontal velocity of other items within ``neighbour_radius`` of the tool."""
        now_pos = {k: np.asarray(v["position"], float) for k, v in items.items() if k != arm.item}
        vs = [
            (p - arm.prev_pos[k]) / dt
            for k, p in now_pos.items()
            if k in arm.prev_pos and dt > 0 and np.hypot(*(p[:2] - tool[:2])) <= self.neighbour_radius
        ]
        arm.prev_pos = now_pos
        if vs:
            arm.belt_v = np.mean(vs, axis=0)
            arm.belt_v[2] = 0.0
        return arm.belt_v

    def _clear_height(self, pos: np.ndarray, top: float, items: Mapping[int, Mapping[str, Any]]) -> float:
        """The highest item top within ``neighbour_radius`` of ``pos`` (at least ``top``)."""
        for it in items.values():
            p = np.asarray(it["position"], float)
            if np.hypot(p[0] - pos[0], p[1] - pos[1]) <= self.neighbour_radius:
                top = max(top, float(item_top(it)[2]))
        return top

    def _wait_point(self, arm: _Arm) -> np.ndarray:
        """Where to hold the item until the place spot is clear.

        Beside the place point, toward the base, so it does not hang over items passing on the output belt.
        """
        assert arm.place is not None
        p = np.array([arm.place[0], arm.place[1], arm.lift_z])
        if arm.base is None:
            return p
        d = arm.base[:2] - p[:2]
        n = float(np.linalg.norm(d))
        if n > 1e-6:
            p[:2] += d / n * min(self.wait_offset, n * 0.5)
        return p

    def _track(self, arm: _Arm, items: Mapping[int, Mapping[str, Any]], now: float) -> None:
        """Update every visible item's velocity estimate (for predicting the place spot)."""
        for iid, it in items.items():
            p = np.asarray(it["position"], float)
            prev = arm.seen.get(iid)
            if prev is not None and now - prev[0] > 1e-6:
                v = (p - prev[1]) / (now - prev[0])
                arm.vel[iid] = 0.7 * arm.vel.get(iid, v) + 0.3 * v
            arm.seen[iid] = (now, p)
        for gone in set(arm.seen) - set(items):
            arm.seen.pop(gone, None)
            arm.vel.pop(gone, None)

    def _clear(self, arm: _Arm, items: Mapping[int, Mapping[str, Any]], tool: np.ndarray) -> bool:
        """No other item near the place point, now or before the held item would be down.

        Near: within ``clearance`` plus its half length, horizontally; items move on at their velocity.
        """
        assert arm.place is not None
        travel = float(np.linalg.norm((arm.place - tool)[:2])) + max(0.0, float(tool[2] - arm.place[2]))
        horizon = travel / self.speed + self.stall_time + 0.5
        for iid, it in items.items():
            if iid == arm.item:
                continue
            p = np.asarray(it["position"], float)
            v = arm.vel.get(iid, np.zeros(3))
            reach = self.clearance + max(it["size"][:2]) / 2 + 0.2
            if abs(p[2] - arm.place[2]) >= 0.6:
                continue
            for t in np.linspace(0.0, horizon, 6):
                if np.linalg.norm(p[:2] + v[:2] * t - arm.place[:2]) < reach:
                    return False
        return True

    def phase(self, robot: str) -> str:
        """Current phase of one robot (for logs and tests)."""
        return self.arms[robot].phase if robot in self.arms else IDLE
