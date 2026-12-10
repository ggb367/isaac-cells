"""Photo eye: a horizontal beam across a belt that reports when an item breaks it, and counts items.

The beam is a segment between ``params["beam"]`` end points (layout frame, x-y) at ``params["height"]``. It
is cast against each item's box (centre, orientation, size): a ray against the items' exact boxes, without a
physics query, so it is deterministic and costs nothing. ``count`` goes up on each clear-to-blocked change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from isaac_cells.layout.spec import MachineSpec
from isaac_cells.spatial import quat_to_matrix

from .base import SENSORS, ItemPoses


def beam_hits(p0: np.ndarray, p1: np.ndarray, centre: np.ndarray, quat: np.ndarray, size: np.ndarray) -> bool:
    """Whether segment ``p0``-``p1`` passes through the box at ``centre`` (slab test in the box frame)."""
    rot = quat_to_matrix(quat)
    a = rot.T @ (np.asarray(p0, float) - centre)
    b = rot.T @ (np.asarray(p1, float) - centre)
    d = b - a
    half = np.asarray(size, float) / 2
    t0, t1 = 0.0, 1.0
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if abs(a[k]) > half[k]:
                return False
            continue
        lo, hi = sorted(((-half[k] - a[k]) / d[k], (half[k] - a[k]) / d[k]))
        t0, t1 = max(t0, lo), min(t1, hi)
        if t0 > t1:
            return False
    return True


@dataclass
class PhotoEye:
    """A beam that reports ``blocked`` and counts items breaking it."""

    spec: MachineSpec
    blocked: bool = False
    count: int = 0
    blocked_by: int | None = None
    last_change: float = 0.0
    _p0: np.ndarray = field(init=False, repr=False)
    _p1: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        (x0, y0), (x1, y1) = self.spec.params["beam"]
        z = float(self.spec.params["height"])
        self._p0, self._p1 = np.array([x0, y0, z], float), np.array([x1, y1, z], float)

    def update(self, time: float, items: ItemPoses) -> None:
        """Cast the beam; count a new item breaking it."""
        hit = None
        mid = (self._p0 + self._p1) / 2
        reach = float(np.linalg.norm(self._p1 - self._p0)) / 2
        for i in range(len(items.ids)):
            c = items.positions[i]
            if np.hypot(*(c[:2] - mid[:2])) > reach + float(np.max(items.sizes[i])):
                continue  # far from the beam
            if beam_hits(self._p0, self._p1, c, items.orientations[i], items.sizes[i]):
                hit = int(items.ids[i])
                break
        if (hit is not None) != self.blocked:
            self.blocked, self.last_change = hit is not None, time
            if hit is not None:
                self.count += 1
        self.blocked_by = hit

    def observe(self) -> dict[str, Any]:
        """``blocked``, ``count`` and the time the state last changed."""
        return {"blocked": self.blocked, "count": self.count, "since": self.last_change}


SENSORS.add("photo_eye", PhotoEye)
