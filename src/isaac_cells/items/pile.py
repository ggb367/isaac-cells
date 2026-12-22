"""Seeded dumps: where to drop the next item so a pile forms the way a tipped load forms one. Pure Python.

Items fall one at a time from just above the pile, near its middle, each with a random yaw and tilt.
Physics does the rest: items tumble off the top and the pile settles into a mound at its own angle of
repose, as a dump from a chute or a tipped cart does. ``drop`` only chooses a start pose that is clear of
the items already there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Drop:
    """Where one item starts: centre (area frame, z above the area's floor), yaw, and tilt about local x."""

    x: float
    y: float
    z: float
    yaw: float
    tilt: float


def drop(
    size: tuple[float, float, float],
    tops: np.ndarray,
    rng: np.random.Generator,
    *,
    falling: np.ndarray | None = None,
    max_base: float = np.inf,
    edge_base: float = np.inf,
    slope: float = 1.0,
    spread: float = 0.35,
    clearance: float = 0.1,
    max_tilt: float = 0.6,
    bounds: tuple[float, float] | None = None,
    tries: int = 12,
) -> Drop | None:
    """A start pose for an item of ``size`` over a pile of items given as ``tops`` rows, or None.

    Each row is an item at rest: x, y, top z (area frame) and half diagonal. The new item starts ``clearance``
    above every resting item it could touch, at a spot drawn around the centre with standard deviation
    ``spread`` (m), kept within ``bounds`` (half length, half width of the area) so the whole item fits. Spots
    under a ``falling`` item (rows as in ``tops``) are skipped, so a drop never lands on one still in the air,
    and so are spots where the pile right under it is already ``max_base`` high, or, near the edge of
    ``bounds``, higher than ``edge_base`` plus ``slope`` times the distance to the edge (so the pile stays
    below the walls there); each skip widens the spread, so a full middle fills the sides. After ``tries``
    skips it returns None and the caller waits.
    """
    radius = math.hypot(*size) / 2  # the item's half diagonal, at any orientation
    for k in range(tries):
        x, y = (float(v) for v in rng.normal(0.0, spread * (1.0 + k / 2), 2))
        if bounds is not None:
            hl, hw = max(bounds[0] - radius, 0.0), max(bounds[1] - radius, 0.0)
            x, y = min(max(x, -hl), hl), min(max(y, -hw), hw)
        if (
            falling is not None
            and (np.hypot(falling[:, 0] - x, falling[:, 1] - y) <= radius + falling[:, 3]).any()
        ):
            continue
        base = under = 0.0
        if len(tops):
            dist = np.hypot(tops[:, 0] - x, tops[:, 1] - y)
            near = dist <= radius + tops[:, 3]
            if near.any():
                base = float(tops[near, 2].max())
            # what the item lands on: centres under its body, or bodies under its centre (0.75: well inside)
            below = (dist <= 0.75 * math.hypot(size[0], size[1]) / 2) | (dist <= 0.75 * tops[:, 3])
            if below.any():
                under = float(tops[below, 2].max())
        limit = max_base
        if bounds is not None:  # lower near the walls: the pile slopes down to ``edge_base`` at the edge
            edge = min(bounds[0] - abs(x), bounds[1] - abs(y))
            limit = min(limit, edge_base + slope * max(edge, 0.0))
        if under > limit:
            continue
        z = base + clearance + radius
        return Drop(x, y, z, float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(-max_tilt, max_tilt)))
    return None


__all__ = ["Drop", "drop"]
