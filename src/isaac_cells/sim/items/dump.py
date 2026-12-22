"""Dumps: tip a load of items into a bin, one after another, so they settle into a pile (``items.pile``)."""

from __future__ import annotations

import numpy as np

from isaac_cells.items.pile import drop
from isaac_cells.items.sampler import ItemSampler
from isaac_cells.layout.geometry import Pose

from ..machines.bins import Bin
from .pool import ItemPool


class Dump:
    """Drops ``count`` items from ``sampler`` into ``bin`` from time ``at``, at most one every ``interval`` s.

    Each starts clear above the resting pile, with a random yaw and tilt, and falls; a spot under an item
    still falling (faster than ``rest_speed``) is skipped, and the dump waits while no spot is clear. Drops
    land at least ``entry_margin`` from a fed bin's entry end, so the pile does not spill back onto the
    feeding belt, and by the walls the pile stays ``wall_clearance`` below their top, rising ``slope`` m per m
    inward, so nothing perches on them. Spots within ``arm_clearance`` of a ``keep_out`` point (along each
    robot arm) are skipped too, so nothing drops onto an arm working in the bin.
    An item whose variant has no free pool slot is skipped (counted in ``failed_no_slot``). The dump pauses
    while the pile is at the bin's ``pile_height`` everywhere it tries (``waits`` counts the waits of either
    kind).
    """

    def __init__(
        self,
        name: str,
        bin_: Bin,
        pool: ItemPool,
        sampler: ItemSampler,
        *,
        count: int,
        at: float = 0.0,
        interval: float = 0.15,
        rest_speed: float = 0.2,
        entry_margin: float = 0.5,
        wall_clearance: float = 0.3,
        slope: float = 0.5,
        arm_clearance: float = 0.35,
        seed: int = 0,
    ) -> None:
        self.name, self.bin, self.pool, self.sampler = name, bin_, pool, sampler
        self.count, self.at, self.interval, self.rest_speed = count, at, interval, rest_speed
        self.entry_margin = entry_margin if bin_.spec.ports_of("entry") else 0.0
        self.wall_clearance, self.slope, self.arm_clearance = wall_clearance, slope, arm_clearance
        self._rng = np.random.default_rng(seed)
        self._next = at
        self._item = None
        self._last: tuple[float, np.ndarray] | None = None
        self.spawned = 0
        self.failed_no_slot = 0
        self.waits = 0

    @property
    def done(self) -> bool:
        """Whether every item has been dropped."""
        return self.spawned + self.failed_no_slot >= self.count

    def update(
        self, now: float, positions: np.ndarray, active: list[int], keep_out: np.ndarray | None = None
    ) -> None:
        """Drop the next item if one is due and a spot is clear (``keep_out``: (n, 3) points on arms)."""
        last, self._last = self._last, (now, positions.copy())
        if self.done or now < self._next:
            return
        if self._item is None:
            self._item = self.sampler.sample()
        item = self._item
        frame = self.bin.spec.pose @ Pose(self.entry_margin / 2, 0.0)  # the area clear of the entry end
        inv = frame.inverse()
        rows = np.zeros((0, 4))
        moving = np.zeros(0, bool)
        if active:
            pts = positions[active]
            c, s = np.cos(inv.yaw), np.sin(inv.yaw)
            lx = c * pts[:, 0] - s * pts[:, 1] + inv.x
            ly = s * pts[:, 0] + c * pts[:, 1] + inv.y
            half = np.array([max(self.pool.size_m[k]) / 2 for k in active])
            diag = np.array([float(np.linalg.norm(self.pool.size_m[k])) / 2 for k in active])
            rows = np.column_stack([lx, ly, pts[:, 2] - self.bin.floor_z + half, diag])
            if last is not None and now > last[0]:
                speed = np.linalg.norm(pts - last[1][active], axis=1) / (now - last[0])
                moving = speed > self.rest_speed
            else:
                moving = np.ones(len(active), bool)
        if keep_out is not None and len(keep_out):
            c, s = np.cos(inv.yaw), np.sin(inv.yaw)
            kx = c * keep_out[:, 0] - s * keep_out[:, 1] + inv.x
            ky = s * keep_out[:, 0] + c * keep_out[:, 1] + inv.y
            arms = np.column_stack(
                [kx, ky, keep_out[:, 2] - self.bin.floor_z, np.full(len(kx), self.arm_clearance)]
            )
            rows, moving = np.vstack([rows, arms]), np.concatenate([moving, np.ones(len(kx), bool)])
        bounds = (
            (float(self.bin.spec.params["length"]) - self.entry_margin) / 2,
            float(self.bin.spec.params["width"]) / 2,
        )
        pile_top = self.bin.pile_top - self.bin.floor_z
        edge = self.bin.wall_top - self.bin.floor_z - self.wall_clearance
        d = drop(
            item.size_m,
            rows[~moving],
            self._rng,
            falling=rows[moving],
            bounds=bounds,
            max_base=pile_top,
            edge_base=edge,
            slope=self.slope,
        )
        if d is None:
            self.waits += 1
            return
        self._next = now + self.interval
        self._item = None
        p = frame @ Pose(d.x, d.y, 0.0, d.yaw)
        pose = Pose(p.x, p.y, self.bin.floor_z + d.z, p.yaw)
        if self.pool.spawn(item, pose, self.name, now, tilt=d.tilt) is None:
            self.failed_no_slot += 1
        else:
            self.spawned += 1
