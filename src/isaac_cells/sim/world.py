"""A built layout in the simulator, and its step loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Usd

from isaac_cells.items.accounting import Balance, Loss, balance
from isaac_cells.layout.spec import LayoutSpec
from isaac_cells.sensors import ItemPoses, Sensor

from .app import get_app
from .config import SimConfig
from .items.dump import Dump
from .items.pool import ItemPool, ItemRecord
from .items.sink import Sink
from .items.source import Source
from .machines.bins import Bin
from .machines.buffers import Buffer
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
    buffers: dict[str, Buffer] = field(default_factory=dict)
    bins: dict[str, Bin] = field(default_factory=dict)
    dumps: dict[str, Dump] = field(default_factory=dict)
    dump_settings: dict[str, dict] = field(default_factory=dict)
    diverters: dict[str, Diverter] = field(default_factory=dict)
    robots: dict[str, Robot] = field(default_factory=dict)
    sources: dict[str, Source] = field(default_factory=dict)
    sinks: dict[str, Sink] = field(default_factory=dict)
    sensors: dict[str, Sensor] = field(default_factory=dict)
    pool: ItemPool | None = None
    unbuilt: list[str] = field(default_factory=list)
    source_settings: dict[str, dict] = field(default_factory=dict)
    source_mixes: dict[str, Any] = field(default_factory=dict)
    lost: list[Loss] = field(default_factory=list)
    fault_drops: dict[int, tuple[str, float]] = field(default_factory=dict)  # slot -> (robot, time) dropped
    seed: int = 0
    root: str = "/World"
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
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
        for buf in self.buffers.values():
            buf.set_speeds([float(buf.spec.params.get("speed", 0.0))] * buf.n_zones)

    @property
    def layout_root(self) -> str:
        """Prim under which machines are built: ``<root>/Layout/<machine_id>``."""
        return f"{self.root}/Layout"

    def machine_path(self, machine_id: str) -> str:
        """Prim path of one machine."""
        return f"{self.layout_root}/{machine_id}"

    def step(self, n: int = 1) -> None:
        """Advance ``n`` physics steps (see ``step_worlds``)."""
        step_worlds([self], n)

    def run(self, seconds: float) -> None:
        """Advance by ``seconds`` of simulated time."""
        self.step(round(seconds / self.cfg.physics_dt))

    def item_poses(self, active: list[int] | None = None) -> ItemPoses:
        """Active items' ids, poses and sizes (layout frame), for sensors."""
        if self.pool is None:
            return ItemPoses.empty()
        slots = self.pool.active() if active is None else active
        if not slots:
            return ItemPoses.empty()
        pos, quat = self.pool.poses()
        ids = [r.item_id for r in (self.pool.records[s] for s in slots) if r is not None]
        sizes = [self.pool.size_m[s] for s in slots]
        return ItemPoses(np.array(ids), pos[slots], quat[slots], np.array(sizes, float))

    def _update_items(self, dt: float) -> None:
        now = self.time
        positions = self.pool.positions() if self.pool is not None else None
        active = self.pool.active() if self.pool is not None else []
        for d in self.diverters.values():
            d.update(now, positions, active)
        for robot in self.robots.values():
            robot.update(now)
            if robot.gripper is not None:
                robot.gripper.update(now, self.pool)
        if self.pool is None or positions is None:
            return
        if self.sensors or self.buffers:
            poses = self.item_poses(active)
            for sensor in self.sensors.values():
                sensor.update(now, poses)
            for buf in self.buffers.values():
                buf.update(now, poses)
        grippers = [r.gripper for r in self.robots.values() if r.gripper is not None]
        held = frozenset(g.holding for g in grippers if g.holding is not None)
        for sink in self.sinks.values():
            removed = set(sink.update(now, self.pool, positions, active, held))
            active = [s for s in active if s not in removed]
            for slot in removed:
                self.fault_drops.pop(slot, None)
        for slot, (rid, _) in list(self.fault_drops.items()):  # off every machine, the drop's clock waits
            if slot in active and not self._over_machine(positions[slot]):
                self.fault_drops[slot] = (rid, now)
        for slot in [s for s in active if positions[s, 2] < self.cfg.lost_below_z]:
            record = self.pool.despawn(slot)
            if record is not None:
                self.lost.append(self._loss(record, slot, now, positions[slot]))
            active.remove(slot)
        for source in self.sources.values():
            source.update(now, dt, positions, active)
            active = self.pool.active()
        keep_out = self._arm_points() if self.dumps else None
        for dump in self.dumps.values():
            dump.update(now, self.pool.positions(), active, keep_out)
            active = self.pool.active()
        if self.bins:
            pos = self.pool.positions()[active] if active else np.zeros((0, 3))
            sizes = np.array([self.pool.size_m[s] for s in active], float).reshape(-1, 3)
            for b in self.bins.values():
                b.update(pos, sizes)

    def record_fault_drop(self, slot: int, robot_id: str) -> None:
        """Note that a robot fault released the item in ``slot``; a fall soon after has that cause.

        "Soon" counts from when it comes to rest over a machine: a drop onto a rail or between belts is the
        fault's loss however long the item takes to slide off.
        """
        self.fault_drops[slot] = (robot_id, self.time)

    def _over_machine(self, position: np.ndarray) -> bool:
        """Whether a point is over a machine's footprint (a belt, a bin), not a gap or a rail beside one."""
        x, y = float(position[0]), float(position[1])
        return self.layout.nearest_machine(x, y, max_distance=0.0) is not None

    def _arm_points(self) -> np.ndarray:
        """Points along every robot arm, from its mount top to its tool (dumps keep clear of them)."""
        pts = []
        for r in self.robots.values():
            tool = np.asarray(r.tool_pose().position, float)
            base = np.array(
                [r.spec.pose.x, r.spec.pose.y, float(r.spec.params.get("mount_height", r.model.mount_height))]
            )
            pts += [base + (tool - base) * k for k in (0.25, 0.5, 0.75, 1.0)]
        return np.array(pts, float).reshape(-1, 3)

    def _loss(self, record: ItemRecord, slot: int, now: float, position: np.ndarray) -> Loss:
        dropped = self.fault_drops.pop(slot, None)
        if dropped is not None and now - dropped[1] > self.cfg.fault_drop_window:
            dropped = None  # it landed somewhere after the drop and fell later, for another reason
        x, y, z = (float(v) for v in position)
        return Loss(
            record.item_id,
            now,
            (x, y, z),
            "fault_drop" if dropped else "fell",
            near=self.layout.nearest_machine(x, y),
            by=dropped[0] if dropped else None,
        )

    def balance(self) -> Balance:
        """Spawned items against items in transit, delivered (per sink) and lost (per cause)."""
        spawned = sum(src.spawned for src in self.sources.values()) + sum(
            d.spawned for d in self.dumps.values()
        )
        in_transit = len(self.pool.active()) if self.pool is not None else 0
        return balance(spawned, in_transit, {k: s.count for k, s in self.sinks.items()}, self.lost)


def step_worlds(worlds: list[World], n: int = 1) -> None:
    """Advance ``n`` physics steps of the shared stage, updating every world's items and machines.

    Sources, sinks, diverters and robots update every ``item_update_every`` steps. In ``app`` mode each Kit
    frame may run several physics steps; the step count comes from the simulation manager, so ``time`` is
    right in both modes.
    """
    if not worlds:
        return
    app = get_app()
    cfg = worlds[0].cfg
    target = worlds[0].steps + n
    while worlds[0].steps < target:
        if cfg.step_mode == "app":
            app.update()
        else:
            SimulationManager.step(steps=1)
        total = SimulationManager.get_num_physics_steps()
        before = worlds[0].steps
        for w in worlds:
            w.steps = total - w.steps_at_start
            if w.pool is not None:
                w.pool.invalidate()
            for r in w.robots.values():
                r.invalidate()
        every = cfg.item_update_every
        if worlds[0].steps // every > before // every:
            for w in worlds:
                w._update_items((w.steps - before) * cfg.physics_dt)
