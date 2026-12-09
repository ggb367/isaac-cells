"""A built layout in the simulator, and its step loop."""

from __future__ import annotations

from dataclasses import dataclass, field

from isaacsim.core.simulation_manager import SimulationManager
from pxr import Usd

from isaac_cells.layout.spec import LayoutSpec

from .app import get_app
from .config import SimConfig
from .items.pool import ItemPool, ItemRecord
from .items.sink import Sink
from .items.source import Source
from .machines.conveyors import Belt
from .machines.diverters import Diverter
from .machines.robots import Robot


@dataclass
class World:
    """Handles to every built machine, the item pool, sources and sinks, and simulated time."""

    stage: Usd.Stage
    layout: LayoutSpec
    cfg: SimConfig
    belts: dict[str, Belt] = field(default_factory=dict)
    diverters: dict[str, Diverter] = field(default_factory=dict)
    robots: dict[str, Robot] = field(default_factory=dict)
    sources: dict[str, Source] = field(default_factory=dict)
    sinks: dict[str, Sink] = field(default_factory=dict)
    pool: ItemPool | None = None
    unbuilt: list[str] = field(default_factory=list)
    lost: list[ItemRecord] = field(default_factory=list)
    seed: int = 0
    steps: int = 0
    steps_at_start: int = 0

    @property
    def items(self) -> ItemPool:
        """The item pool (layouts without a source have none)."""
        if self.pool is None:
            raise RuntimeError("this layout has no source, so no item pool")
        return self.pool

    @property
    def time(self) -> float:
        """Simulated seconds since play."""
        return self.steps * self.cfg.physics_dt

    def select(self, kind: str | None = None, cell: str | None = None) -> list[str]:
        """Machine ids by kind and cell."""
        return self.layout.select(kind=kind, cell=cell)

    def start_belts(self) -> None:
        """Run every belt at its nominal (spec) speed."""
        for belt in self.belts.values():
            belt.drive.set_speed(belt.nominal_speed)

    def step(self, n: int = 1) -> None:
        """Advance ``n`` physics steps, updating sources, sinks and diverters every ``item_update_every``.

        In ``app`` mode each Kit frame may run several physics steps; the step count comes from the
        simulation manager, so ``time`` is right in both modes.
        """
        app = get_app()
        target = self.steps + n
        while self.steps < target:
            if self.cfg.step_mode == "app":
                app.update()
            else:
                SimulationManager.step(steps=1)
            before, self.steps = self.steps, SimulationManager.get_num_physics_steps() - self.steps_at_start
            every = self.cfg.item_update_every
            if self.steps // every > before // every:
                self._update_items((self.steps - before) * self.cfg.physics_dt)

    def run(self, seconds: float) -> None:
        """Advance by ``seconds`` of simulated time."""
        self.step(round(seconds / self.cfg.physics_dt))

    def _update_items(self, dt: float) -> None:
        now = self.time
        for d in self.diverters.values():
            d.update(now)
        for robot in self.robots.values():
            robot.update(now)
            if robot.gripper is not None:
                robot.gripper.update(now, self.pool)
        if self.pool is None:
            return
        positions = self.pool.positions()
        active = self.pool.active()
        for sink in self.sinks.values():
            removed = set(sink.update(now, self.pool, positions, active))
            active = [s for s in active if s not in removed]
        for slot in [s for s in active if positions[s, 2] < self.cfg.lost_below_z]:
            record = self.pool.despawn(slot)
            if record is not None:
                self.lost.append(record)
            active.remove(slot)
        for source in self.sources.values():
            source.update(now, dt, positions, active)
            active = self.pool.active()
