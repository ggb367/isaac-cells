"""Sinks remove and count items that cross their entry plane on the belt (never one a robot holds)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from isaac_cells.items.accounting import sink_accepts
from isaac_cells.layout.spec import MachineSpec

from .pool import ItemPool, ItemRecord


@dataclass
class Arrival:
    """One item reaching a sink."""

    record: ItemRecord
    time: float


@dataclass
class Sink:
    """Counts an item once its centre passes the entry plane within the sink's width (plus a margin).

    Only items within ``depth`` past the plane count: the half-plane behind a sink may cross other belts.
    An item counts only while on the belt (centre at most its largest half-size plus ``rest_tolerance``
    above ``top_z``) and not held by a robot.
    """

    spec: MachineSpec
    top_z: float = 0.8
    margin: float = 0.3
    depth: float = 0.6
    rest_tolerance: float = 0.05
    arrivals: list[Arrival] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._to_local = self.spec.port_pose(self.spec.ports_of("entry")[0].name).inverse()
        self._half_width = (self.spec.footprint.width / 2 if self.spec.footprint else 0.5) + self.margin

    @property
    def count(self) -> int:
        """Items received."""
        return len(self.arrivals)

    def update(
        self,
        now: float,
        pool: ItemPool,
        positions: np.ndarray,
        active: list[int],
        held: frozenset[int] = frozenset(),
    ) -> list[int]:
        """Despawn and record every active item resting past the entry; returns the slots removed."""
        removed: list[int] = []
        p = self._to_local
        for slot in active:
            x, y, z = positions[slot, 0], positions[slot, 1], positions[slot, 2]
            lx, ly = p.point(float(x), float(y))
            max_z = self.top_z + max(pool.size_m[slot]) / 2 + self.rest_tolerance  # resting on any face
            on = sink_accepts(
                lx,
                ly,
                float(z),
                depth=self.depth,
                half_width=self._half_width,
                max_z=max_z,
                held=slot in held,
            )
            if on:
                record = pool.despawn(slot)
                if record is not None:
                    self.arrivals.append(Arrival(record, now))
                    removed.append(slot)
        return removed
