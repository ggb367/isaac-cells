"""Sinks remove and count items that cross their entry plane."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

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
    """

    spec: MachineSpec
    margin: float = 0.3
    depth: float = 0.6
    arrivals: list[Arrival] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._to_local = self.spec.port_pose(self.spec.ports_of("entry")[0].name).inverse()
        self._half_width = (self.spec.footprint.width / 2 if self.spec.footprint else 0.5) + self.margin

    @property
    def count(self) -> int:
        """Items received."""
        return len(self.arrivals)

    def update(self, now: float, pool: ItemPool, positions: np.ndarray, active: list[int]) -> list[int]:
        """Despawn and record every active item past the entry; returns the slots removed."""
        removed: list[int] = []
        p = self._to_local
        for slot in active:
            x, y = positions[slot, 0], positions[slot, 1]
            lx, ly = p.point(float(x), float(y))
            if 0.0 <= lx <= self.depth and abs(ly) <= self._half_width:
                record = pool.despawn(slot)
                if record is not None:
                    self.arrivals.append(Arrival(record, now))
                    removed.append(slot)
        return removed
