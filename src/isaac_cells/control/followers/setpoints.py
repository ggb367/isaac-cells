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

from isaac_cells.layout.geometry import chord
from isaac_cells.layout.spec import LayoutSpec, MachineSpec

from ..central.controller import along
from ..interface import Action, ControlContext, ControllerSpec, Observation
from .pick_place import IDLE, ScriptedPickPlace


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
    (and at least ``min_window`` m), and places it on its output belt. A setpoint ``{"active": False}`` (a
    replanner taking the robot out) stops new picks. Executed by ``ScriptedPickPlace``.
    """

    reach_margin: float = 0.85
    min_window: float = 0.3
    place_height: float = 0.01
    top_z: float = 0.8
    _picks: dict[str, list[str]] = field(default_factory=dict)
    _places: dict[str, str] = field(default_factory=dict)
    _claims: dict[str, int] = field(default_factory=dict)

    def reset(self, ctx: ControlContext) -> None:
        """Index pick and place belts from the layout."""
        super().reset(ctx)
        self._picks, self._places, self._claims = defaultdict(list), {}, {}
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
            items: Mapping[int, Mapping[str, Any]] = o.get("items", {})
            robot = layout.machine(rid)
            if claim is not None and (
                claim not in items or (not busy and self._left(robot, items[claim], layout) is None)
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
            local[rid] = o
        return super().act(local, ctx)

    def _choose(
        self, robot: MachineSpec, items: Mapping[int, Mapping[str, Any]], layout: LayoutSpec
    ) -> int | None:
        taken = {c for r, c in self._claims.items() if r != robot.machine_id}
        best: tuple[float, int] | None = None
        for iid, it in items.items():
            if iid in taken or (
                self.arms.get(robot.machine_id) and iid in self.arms[robot.machine_id].placed
            ):
                continue
            left = self._left(robot, it, layout)
            if left is not None and left >= self.min_window and (best is None or left < best[0]):
                best = (left, int(iid))
        return None if best is None else best[1]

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
        z = float(belt.params.get("top_z", self.top_z)) + float(it["size"][2]) + self.place_height
        line = belt.centreline()
        if line is None:
            return (belt.pose.x, belt.pose.y, z)
        (ax, ay), (bx, by) = line
        length = math.hypot(bx - ax, by - ay)
        s = min(max(along(belt, *robot.pose.xy) or 0.0, 0.3), length - 0.3)
        return (ax + (bx - ax) * s / length, ay + (by - ay) * s / length, z)
