"""Side guide rails along belts, buffers and diverters, as data. Pure Python.

Real conveyors have side guides so that items pushed sideways (by a queue, a turn or a neighbour) stay on
the belt. Rails run along both long sides of a straight belt or buffer, along both edges of a curve, and
along every side of a diverter that is not a port. Ends stay open, so items pass from belt to belt, and
robots pick and place from above, over the rails.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import Pose, wrap_angle
from .spec import LayoutSpec, MachineSpec


@dataclass(frozen=True)
class Rail:
    """One straight rail: centre pose (layout frame, yaw along the rail) and length (m)."""

    pose: Pose
    length: float


def machine_rails(m: MachineSpec, thickness: float, segments_per_rad: float = 12.0) -> list[Rail]:
    """Rails of one machine, with their inner faces on its edges (the belt keeps its full width)."""
    if m.kind in ("conveyor", "buffer") and "radius" in m.params:
        return _curve_rails(m, thickness, segments_per_rad)
    if m.kind in ("conveyor", "buffer"):
        length, half = float(m.params["length"]), float(m.params["width"]) / 2 + thickness / 2
        return [Rail((m.pose @ Pose(0.0, side)).rounded(), length) for side in (-half, half)]
    if m.kind == "diverter":
        return _diverter_rails(m, thickness)
    return []


def layout_rails(
    layout: LayoutSpec, thickness: float, segments_per_rad: float = 12.0
) -> dict[str, list[Rail]]:
    """Rails of every machine that has them, by machine id."""
    out = {m.machine_id: machine_rails(m, thickness, segments_per_rad) for m in layout.machines}
    return {k: v for k, v in out.items() if v}


def _diverter_rails(m: MachineSpec, thickness: float) -> list[Rail]:
    half = float(m.params["width"]) / 2
    # side k of the square faces direction k * pi/2 (0 = +x, 1 = +y, 2 = -x, 3 = -y); ports open their side
    open_sides = set()
    for p in m.ports:
        if math.hypot(p.pose.x, p.pose.y) > 1e-9:
            open_sides.add(round(math.atan2(p.pose.y, p.pose.x) / (math.pi / 2)) % 4)
    rails = []
    for side in range(4):
        if side in open_sides:
            continue
        a, d = side * math.pi / 2, half + thickness / 2
        centre = Pose(math.cos(a) * d, math.sin(a) * d, 0.0, wrap_angle(a + math.pi / 2))
        rails.append(Rail((m.pose @ centre).rounded(), 2 * half + 2 * thickness))
    return rails


def _curve_rails(m: MachineSpec, thickness: float, segments_per_rad: float) -> list[Rail]:
    radius, angle, width = float(m.params["radius"]), float(m.params["angle"]), float(m.params["width"])
    n = max(4, math.ceil(abs(angle) * segments_per_rad))
    rails = []
    for r in (radius - width / 2 - thickness / 2, radius + width / 2 + thickness / 2):
        chord = 2 * r * math.sin(abs(angle) / n / 2) * 1.02  # small overlap, no gaps
        for k in range(n):
            a = angle * (k + 0.5) / n
            local = Pose(0.0, 0.0, 0.0, a) @ Pose(0.0, -math.copysign(r, angle))
            rails.append(Rail((m.pose @ local).rounded(), chord))
    return rails


__all__ = ["Rail", "layout_rails", "machine_rails"]
