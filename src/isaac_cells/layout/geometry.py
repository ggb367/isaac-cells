"""Planar geometry for layouts: poses, rectangular footprints, overlap and reach tests.

The layout frame is right-handed, z up, metres and radians. A pose is a position plus a yaw about z.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Placements are rounded to a micrometre so generated YAML stays readable and round-trips exactly.
POSITION_DECIMALS = 6
YAW_DECIMALS = 9


def wrap_angle(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    w = math.remainder(a, 2 * math.pi)
    return math.pi if w == -math.pi else w


@dataclass(frozen=True)
class Pose:
    """Position (m) and yaw (rad) in a parent frame."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0

    def __matmul__(self, child: Pose) -> Pose:
        """Compose: ``parent @ child`` expresses ``child`` (given in this frame) in the parent's frame."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Pose(
            self.x + c * child.x - s * child.y,
            self.y + s * child.x + c * child.y,
            self.z + child.z,
            wrap_angle(self.yaw + child.yaw),
        )

    def inverse(self) -> Pose:
        """The pose that undoes this one: ``p @ p.inverse()`` is the identity."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Pose(-(c * self.x + s * self.y), -(-s * self.x + c * self.y), -self.z, wrap_angle(-self.yaw))

    @property
    def xy(self) -> tuple[float, float]:
        """Planar position."""
        return self.x, self.y

    def point(self, x: float, y: float) -> tuple[float, float]:
        """A local planar point expressed in the parent frame."""
        p = self @ Pose(x, y)
        return p.x, p.y

    def rounded(self) -> Pose:
        """Rounded to micrometres and nanoradians (see ``POSITION_DECIMALS``)."""
        r = round
        return Pose(
            r(self.x, POSITION_DECIMALS) + 0.0,
            r(self.y, POSITION_DECIMALS) + 0.0,
            r(self.z, POSITION_DECIMALS) + 0.0,
            r(self.yaw, YAW_DECIMALS) + 0.0,
        )

    def close_to(self, other: Pose, tol_m: float = 1e-3, tol_rad: float = 1e-3) -> bool:
        """Same position within ``tol_m`` and same heading within ``tol_rad``."""
        return (
            math.dist((self.x, self.y, self.z), (other.x, other.y, other.z)) <= tol_m
            and abs(wrap_angle(self.yaw - other.yaw)) <= tol_rad
        )


@dataclass(frozen=True)
class Footprint:
    """A rectangle on the floor in the machine's frame: ``length`` along local x, ``width`` along local y."""

    length: float
    width: float
    center_x: float = 0.0
    center_y: float = 0.0

    def corners(self, pose: Pose) -> list[tuple[float, float]]:
        """The four corners in the parent frame, counter-clockwise."""
        hl, hw = self.length / 2, self.width / 2
        local = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]
        return [pose.point(self.center_x + x, self.center_y + y) for x, y in local]


def penetration(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Overlap depth (m) of two convex polygons along their edge normals; <= 0 means apart or touching."""
    depth = math.inf
    for poly in (a, b):
        for i, (x0, y0) in enumerate(poly):
            x1, y1 = poly[(i + 1) % len(poly)]
            nx, ny = y1 - y0, x0 - x1
            norm = math.hypot(nx, ny)
            if norm == 0:
                continue
            nx, ny = nx / norm, ny / norm
            pa = [x * nx + y * ny for x, y in a]
            pb = [x * nx + y * ny for x, y in b]
            depth = min(depth, min(max(pa), max(pb)) - max(min(pa), min(pb)))
            if depth <= 0:
                return depth
    return depth


def segment_distance(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    """Distance from point ``p`` to segment ``ab``."""
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    seg2 = dx * dx + dy * dy
    t = 0.0 if seg2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def chord(
    center: tuple[float, float], radius: float, a: tuple[float, float], b: tuple[float, float]
) -> tuple[float, float] | None:
    """The part of segment ``ab`` inside a circle, as distances from ``a`` along the segment, or None."""
    (cx, cy), (ax, ay), (bx, by) = center, a, b
    length = math.hypot(bx - ax, by - ay)
    if length == 0:
        return None
    ux, uy = (bx - ax) / length, (by - ay) / length
    along = (cx - ax) * ux + (cy - ay) * uy
    off2 = (cx - ax) ** 2 + (cy - ay) ** 2 - along**2
    if off2 >= radius**2:
        return None
    half = math.sqrt(radius**2 - off2)
    lo, hi = max(0.0, along - half), min(length, along + half)
    return (lo, hi) if hi > lo else None
