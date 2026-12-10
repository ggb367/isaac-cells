"""``SimPlant``: a built ``World`` behind the ``control.Plant`` protocol, so the runtime can drive it.

Observations and actions per machine kind are registered in ``OBSERVERS`` and ``APPLIERS``. All poses are in
the world's layout frame. Repeated identical actions are not re-sent (the runtime re-applies held actions
every tick).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from isaac_cells.control.interface import Action, ItemState, Observation, PlantState
from isaac_cells.layout.spec import LayoutSpec, MachineSpec
from isaac_cells.registry import Registry
from isaac_cells.spatial import Transform

from .world import World

Observer = Callable[["SimPlant", MachineSpec], Observation]
Applier = Callable[["SimPlant", MachineSpec, Action], None]
OBSERVERS: Registry[Observer] = Registry("observer")
APPLIERS: Registry[Applier] = Registry("action applier")
LOCATED_KINDS = ("conveyor", "buffer", "diverter")


class SimPlant:
    """Adapts one ``World`` (one layout copy) to the runtime."""

    def __init__(self, world: World, reach_view: float = 1.15) -> None:
        self.world = world
        self.layout: LayoutSpec = world.layout
        self.reach_view = reach_view
        self._sent: dict[str, dict[str, Any]] = {}
        self._located = [m for m in self.layout.machines if m.kind in LOCATED_KINDS and m.footprint]

    @property
    def time(self) -> float:
        """Simulated seconds since play."""
        return self.world.time

    @property
    def tick(self) -> float:
        """One item-update interval."""
        return self.world.cfg.physics_dt * self.world.cfg.item_update_every

    def advance(self, seconds: float) -> None:
        """Simulate ``seconds``."""
        self.world.run(seconds)

    def observe(self, machine_id: str) -> Observation:
        """Local observation by machine kind."""
        spec = self.layout.machine(machine_id)
        return OBSERVERS[spec.kind](self, spec) if spec.kind in OBSERVERS else {}

    def apply(self, machine_id: str, action: Action) -> None:
        """Send an action; entries equal to the last ones sent are skipped."""
        spec = self.layout.machine(machine_id)
        last = self._sent.setdefault(machine_id, {})
        changed = {k: v for k, v in action.items() if k not in last or not _same(last[k], v)}
        if changed:
            APPLIERS[spec.kind](self, spec, changed)
            last.update(changed)

    # privileged state
    def locate(self, x: float, y: float) -> str | None:
        """The belt or diverter whose footprint contains ``(x, y)``."""
        for m in self._located:
            assert m.footprint is not None
            lx, ly = m.pose.inverse().point(x, y)
            f = m.footprint
            if abs(lx - f.center_x) <= f.length / 2 and abs(ly - f.center_y) <= f.width / 2:
                return m.machine_id
        return None

    def wake_on(self, machine_id: str) -> None:
        """Wake items after ``machine_id`` restarts.

        All of them: items held still against it on other, running belts may be asleep too.
        """
        pool = self.world.pool
        if pool is not None:
            pool.wake_all(pool.active())

    def holder(self) -> dict[int, str]:
        """Pool slot -> robot holding it."""
        return {
            r.gripper.holding: rid
            for rid, r in self.world.robots.items()
            if r.gripper is not None and r.gripper.holding is not None
        }

    def state(self) -> PlantState:
        """Privileged state: every active item and each machine's status.

        Source rates and blocked time, belt and diverter speeds, robot status, sink counts and arrivals
        ``(item_id, spawned_at, arrived_at)``, and sensor readings.
        """
        w = self.world
        st = PlantState(w.time)
        if w.pool is not None:
            pos, quat = w.pool.poses()
            held = self.holder()
            for slot in w.pool.active():
                rec = w.pool.records[slot]
                assert rec is not None
                p = pos[slot]
                st.items[rec.item_id] = ItemState(
                    rec.item_id,
                    (float(p[0]), float(p[1]), float(p[2])),
                    tuple(float(v) for v in quat[slot]),  # type: ignore[arg-type]
                    rec.spec.size_m,
                    rec.spec.mass_kg,
                    None if slot in held else self.locate(float(p[0]), float(p[1])),
                    held.get(slot),
                )
        for sid, src in w.sources.items():
            st.machines[sid] = {
                "rate": src.rate / 60.0,
                "blocked_time": src.blocked_time,
                "spawned": src.spawned,
            }
        for kid, sink in w.sinks.items():
            st.machines[kid] = {
                "count": sink.count,
                "arrivals": [(a.record.item_id, a.record.spawned_at, a.time) for a in sink.arrivals],
            }
        for did, d in w.diverters.items():
            st.machines[did] = {"speed": d.speed, "route": d.route}
        for nid, sensor in w.sensors.items():
            st.machines[nid] = sensor.observe()
        for bid, belt in w.belts.items():
            st.machines[bid] = {"speed": belt.drive.speed, "top_z": belt.top_z}
        for rid, r in w.robots.items():
            st.machines[rid] = {"holding": r.gripper.holding if r.gripper else None}
        return st

    def item_id(self, slot: int | None) -> int | None:
        """Item id in a pool slot."""
        if slot is None or self.world.pool is None:
            return None
        rec = self.world.pool.records[slot]
        return rec.item_id if rec is not None else None


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(np.array_equal(np.asarray(a, dtype=object), np.asarray(b, dtype=object)))
    except (ValueError, TypeError):
        return a == b


@OBSERVERS.register("robot")
def _observe_robot(plant: SimPlant, spec: MachineSpec) -> Observation:
    w = plant.world
    r = w.robots[spec.machine_id]
    tool = r.tool_pose()
    items: dict[int, dict[str, Any]] = {}
    if w.pool is not None:
        pos = w.pool.positions()
        reach = float(r.model.reach) * plant.reach_view
        base = np.array(spec.pose.xy)
        for slot in w.pool.active():
            if np.hypot(*(pos[slot, :2] - base)) <= reach:
                rec = w.pool.records[slot]
                assert rec is not None
                items[rec.item_id] = {"position": tuple(float(v) for v in pos[slot]), "size": rec.spec.size_m}
    return {
        "q": r.joint_positions(),
        "qd": r.joint_velocities(),
        "tool_position": tool.position,
        "base_position": (spec.pose.x, spec.pose.y, spec.pose.z),
        "tool_orientation": tool.orientation,
        "gripper": bool(r.gripper.closed) if r.gripper else False,
        "holding": plant.item_id(r.gripper.holding) if r.gripper else None,
        "items": items,
    }


@APPLIERS.register("robot")
def _apply_robot(plant: SimPlant, spec: MachineSpec, action: Action) -> None:
    r = plant.world.robots[spec.machine_id]
    if "joint_position" in action:
        r.set_joint_positions(np.asarray(action["joint_position"], float))
    if "joint_velocity" in action:
        r.set_joint_velocities(np.asarray(action["joint_velocity"], float))
    if "ee_pose" in action:
        position, orientation = action["ee_pose"]
        r.set_ee_pose(Transform.of(position, orientation))
    if "gripper" in action:
        r.set_gripper(bool(action["gripper"]))


@OBSERVERS.register("conveyor")
def _observe_belt(plant: SimPlant, spec: MachineSpec) -> Observation:
    return {"speed": plant.world.belts[spec.machine_id].drive.speed}


@APPLIERS.register("conveyor")
def _apply_belt(plant: SimPlant, spec: MachineSpec, action: Action) -> None:
    belt = plant.world.belts[spec.machine_id]
    speed = float(action.get("speed", belt.drive.speed))
    if action.get("enabled") is False:
        speed = 0.0
    restart = belt.drive.speed == 0.0 and speed != 0.0
    belt.drive.set_speed(speed)
    if restart:
        plant.wake_on(spec.machine_id)


OBSERVERS.add("buffer", _observe_belt)


@OBSERVERS.register("sensor")
def _observe_sensor(plant: SimPlant, spec: MachineSpec) -> Observation:
    return plant.world.sensors[spec.machine_id].observe()


APPLIERS.add("buffer", _apply_belt)


@OBSERVERS.register("diverter")
def _observe_diverter(plant: SimPlant, spec: MachineSpec) -> Observation:
    d = plant.world.diverters[spec.machine_id]
    return {"route": d.route, "pending": d.pending[0] if d.pending else None, "speed": d.speed}


@APPLIERS.register("diverter")
def _apply_diverter(plant: SimPlant, spec: MachineSpec, action: Action) -> None:
    d = plant.world.diverters[spec.machine_id]
    if "route" in action:
        d.command(str(action["route"]), plant.world.time)
    if "speed" in action:
        restart = d.speed == 0.0 and float(action["speed"]) != 0.0
        d.set_speed(float(action["speed"]))
        if restart:
            plant.wake_on(spec.machine_id)
