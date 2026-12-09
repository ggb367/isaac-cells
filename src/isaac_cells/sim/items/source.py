"""Sources spawn items at their exit port, at a set arrival rate, when the spawn spot is clear."""

from __future__ import annotations

import numpy as np

from isaac_cells.items.sampler import ItemSampler
from isaac_cells.layout.geometry import Pose
from isaac_cells.layout.spec import MachineSpec

from .pool import ItemPool


class Source:
    """Spawns items from a seeded ``ItemSampler``.

    ``rate`` is items per minute; ``arrival`` is ``interval`` (evenly spaced) or ``poisson``. With ``burst``
    > 1 items come in piles of that many, back to back, at the same average rate. An arrival that finds the
    spot occupied waits until it clears (counted in ``blocked_time``).
    """

    def __init__(
        self,
        spec: MachineSpec,
        pool: ItemPool,
        sampler: ItemSampler,
        *,
        top_z: float,
        rate: float,
        arrival: str = "interval",
        seed: int = 0,
        gap: float = 0.05,
        limit: int | None = None,
        burst: int = 1,
    ) -> None:
        if arrival not in ("interval", "poisson"):
            raise ValueError(f"unknown arrival process {arrival!r}")
        self.spec = spec
        self.pool = pool
        self.sampler = sampler
        self.rate = rate
        self.arrival = arrival
        self.limit = limit
        self.burst = max(1, int(burst))
        self.gap = gap
        self.port = spec.port_pose(spec.ports_of("exit")[0].name)
        self.top_z = top_z
        self._rng = np.random.default_rng(seed)
        self._next_time = 0.0
        self._next_item = sampler.sample()
        self.spawned = 0
        self.blocked_time = 0.0
        self.failed_no_slot = 0

    def _interval(self) -> float:
        mean = 60.0 / self.rate
        return float(self._rng.exponential(mean)) if self.arrival == "poisson" else mean

    def update(self, now: float, dt: float, positions: np.ndarray, active: list[int]) -> None:
        """Spawn the next item if it is due and its spot is clear."""
        if self.rate <= 0 or (self.limit is not None and self.spawned >= self.limit) or now < self._next_time:
            return
        item = self._next_item
        length, _, height = item.size_m
        pose = (self.port @ Pose(length / 2 + self.gap, 0.0)).rounded()
        pose = Pose(pose.x, pose.y, self.top_z + height / 2 + 0.005, pose.yaw)
        clearance = length / 2 + self.pool.max_half_length + self.gap
        if (
            active
            and np.min(np.hypot(positions[active, 0] - pose.x, positions[active, 1] - pose.y)) < clearance
        ):
            self.blocked_time += dt
            return
        if self.pool.spawn(item, pose, self.spec.machine_id, now) is None:
            self.failed_no_slot += 1
            return
        self.spawned += 1
        self._next_item = self.sampler.sample()
        if self.spawned % self.burst:  # rest of a pile: next one as soon as the spot clears
            return
        self._next_time = max(self._next_time + self._interval() * self.burst, now)
