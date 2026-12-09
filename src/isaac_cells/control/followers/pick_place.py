"""Scripted pick-and-place: follows a robot's assignment setpoint. Pure Python.

The setpoint is ``{"pick": item_id, "place": (x, y, z)}``, where ``place`` is where the tool should be when
the item sits on the output belt. The robot moves above the item, follows it down with suction on until
attached, lifts, moves above the place point, waits until the spot is clear, lowers, releases, and rises. No
timers: each step ends when its condition is met; with no assignment the robot returns home and idles.

Observations used: ``tool_position``, ``tool_orientation``, ``base_position`` (optional), ``holding`` (item id
or None) and ``items`` (items in reach: id -> ``position``, ``size``). Actions: ``ee_pose`` (position,
orientation) and ``gripper`` (bool).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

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


def _polar(p: np.ndarray, base: np.ndarray) -> tuple[float, float, float]:
    dx, dy = p[0] - base[0], p[1] - base[1]
    return float(np.hypot(dx, dy)), float(np.arctan2(dy, dx)), float(p[2])


@dataclass
class _Arm:
    """Per-robot memory."""

    home: np.ndarray | None = None
    base: np.ndarray | None = None
    angle: float | None = None
    home_angle: float | None = None
    low_z: float = 0.0
    belt_v: np.ndarray = field(default_factory=lambda: np.zeros(3))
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
    release may take before the assignment is dropped. ``stall_time``: seconds the tool may stop descending
    while lowering before it releases.
    """

    hover: float = 0.15
    wait_offset: float = 0.5
    neighbour_radius: float = 0.6
    swing_radius: float = 0.55
    speed: float = 1.2
    tolerance: float = 0.02
    press: float = 0.01
    clearance: float = 0.12
    lead: float = 0.15
    descend_speed: float = 0.4
    timeout: float = 3.0
    stall_time: float = 0.3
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
        a0 = arm.angle  # unwrapped: swing the way that stays within half a turn of home (no joint wind-up)
        a1 += 2 * np.pi * round((arm.home_angle - a1) / (2 * np.pi))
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

    def _enter(self, arm: _Arm, phase: str, now: float) -> None:
        arm.phase, arm.since = phase, now

    def _step(self, rid: str, o: Observation, now: float, dt: float) -> Action:
        arm = self.arms.setdefault(rid, _Arm())
        tool = np.asarray(o["tool_position"], float)
        if arm.home is None:
            arm.home, arm.orientation, arm.target = tool.copy(), tuple(o["tool_orientation"]), tool.copy()
            if o.get("base_position") is not None:
                arm.base = np.asarray(o["base_position"], float)
        assert arm.home is not None and arm.target is not None
        items: Mapping[int, Mapping[str, Any]] = o.get("items", {})
        holding = o.get("holding")
        sp = o.get("setpoint") or {}
        grip = arm.phase in (DESCEND, LIFT, MOVE, OVER, LOWER)
        item = items.get(arm.item) if arm.item is not None else None
        near = float(np.linalg.norm(arm.target - tool)) <= self.tolerance * 2

        if arm.phase == IDLE:
            self._go(arm, arm.home, dt)
            pick = sp.get("pick")
            if pick is not None and pick in items and pick not in arm.placed and sp.get("place") is not None:
                arm.item, arm.place = int(pick), np.asarray(sp["place"], float)
                self._enter(arm, APPROACH, now)
        elif arm.phase in (APPROACH, DESCEND) and (item is None or sp.get("pick") != arm.item):
            arm.aborts += 1
            self._enter(arm, RETREAT, now)
        elif arm.phase == APPROACH:
            assert item is not None
            pos = np.asarray(item["position"], float)
            top = pos + np.array([0.0, 0.0, float(item["size"][2]) / 2])
            v = self._velocity(arm, int(arm.item or 0), pos, now)
            goal = top + v * self.lead
            goal[2] = self._clear_height(pos, float(top[2]), items) + self.hover  # above taller neighbours
            self._go(arm, goal, dt)
            if np.linalg.norm((goal - tool)[:2]) <= self.tolerance * 2 and abs(goal[2] - tool[2]) < 0.05:
                self._enter(arm, DESCEND, now)
        elif arm.phase == DESCEND:
            assert item is not None
            pos = np.asarray(item["position"], float)
            top = pos + np.array([0.0, 0.0, float(item["size"][2]) / 2])
            v = self._velocity(arm, int(arm.item or 0), pos, now)
            goal = top + v * self.lead - np.array([0.0, 0.0, self.press])
            assert arm.target is not None
            arm.target[:2] = goal[:2]  # follow the item horizontally at once, come down at the speed limit
            arm.target[2] = max(goal[2], arm.target[2] - self.descend_speed * dt)
            if holding == arm.item:
                arm.picks += 1
                arm.belt_v = v.copy()
                arm.prev_pos = {}
                assert arm.place is not None
                others = {k: v for k, v in items.items() if k != arm.item}
                held_h = float(item["size"][2])
                clear = self._clear_height(pos, 0.0, others) + held_h + 0.02  # held item over its neighbours
                arm.lift_z = max(float(arm.place[2]), float(tool[2]), clear) + self.hover
                arm.low_z, arm.low_since = float(tool[2]), now
                self._enter(arm, LIFT, now)
            elif now - arm.since > self.timeout:
                arm.aborts += 1
                self._enter(arm, RETREAT, now)
        elif arm.phase == LIFT:  # rise while moving with the items around it, so none of them hits it
            assert arm.target is not None
            arm.target[:2] += self._neighbour_velocity(arm, tool, items, dt)[:2] * dt
            goal = np.array([arm.target[0], arm.target[1], arm.lift_z])
            self._go(arm, goal, dt)
            if tool[2] > arm.low_z + 0.002:
                arm.low_z, arm.low_since = float(tool[2]), now
            # risen, or risen as far as it can
            if tool[2] >= goal[2] - 0.05 or now - arm.low_since > self.stall_time:
                arm.lift_z = min(arm.lift_z, float(tool[2]))
                self._enter(arm, MOVE, now)
        elif arm.phase == MOVE:
            goal = self._wait_point(arm)
            if arm.base is not None:  # pull in before swinging, so the item does not sweep over the belts
                r_t, a_t, _ = _polar(tool, arm.base)
                a_g = _polar(goal, arm.base)[1]
                turn = abs((a_g - a_t + np.pi) % (2 * np.pi) - np.pi)
                if turn > 0.2 and r_t > self.swing_radius + 0.05:
                    r = self.swing_radius
                    goal = np.array([arm.base[0] + r * np.cos(a_t), arm.base[1] + r * np.sin(a_t), goal[2]])
            self._go(arm, goal, dt)
            if np.linalg.norm(goal - tool) <= self.tolerance * 2 and self._clear(arm, items):
                self._enter(arm, OVER, now)
        elif arm.phase == OVER:
            assert arm.place is not None
            goal = np.array([arm.place[0], arm.place[1], arm.lift_z])
            self._go(arm, goal, dt)
            if np.linalg.norm(goal - tool) <= self.tolerance * 2:
                arm.low_z, arm.low_since = float(tool[2]), now
                self._enter(arm, LOWER, now)
        elif arm.phase == LOWER:
            assert arm.place is not None
            self._go(arm, arm.place, dt)
            if tool[2] < arm.low_z - 0.002:
                arm.low_z, arm.low_since = float(tool[2]), now
            stalled = now - arm.low_since > self.stall_time  # the item rests on the belt already
            if np.linalg.norm(arm.place - tool) <= self.tolerance or stalled:
                self._enter(arm, RELEASE, now)
        elif arm.phase == RELEASE:
            grip = False
            if holding is None:
                arm.placed.add(int(arm.item or -1))
                self._enter(arm, RETREAT, now)
        elif arm.phase == RETREAT:
            goal = np.array([tool[0], tool[1], arm.home[2]])
            self._go(arm, goal, dt)
            if (near and abs(tool[2] - arm.home[2]) < 0.05) or now - arm.since > self.timeout:
                arm.item, arm.place = None, None
                self._enter(arm, IDLE, now)
        if holding is None and arm.phase in (LIFT, MOVE, OVER, LOWER):  # dropped on the way
            arm.aborts += 1
            self._enter(arm, RETREAT, now)
            grip = False
        return {"ee_pose": (tuple(arm.target), arm.orientation), "gripper": grip}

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
                top = max(top, float(p[2]) + float(it["size"][2]) / 2)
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

    def _clear(self, arm: _Arm, items: Mapping[int, Mapping[str, Any]]) -> bool:
        """No other item within ``clearance`` (plus its half length) of the place point, horizontally."""
        assert arm.place is not None
        for iid, it in items.items():
            if iid == arm.item:
                continue
            p = np.asarray(it["position"], float)
            reach = self.clearance + max(it["size"][:2]) / 2 + 0.2
            if np.linalg.norm(p[:2] - arm.place[:2]) < reach and abs(p[2] - arm.place[2]) < 0.6:
                return False
        return True

    def phase(self, robot: str) -> str:
        """Current phase of one robot (for logs and tests)."""
        return self.arms[robot].phase if robot in self.arms else IDLE
