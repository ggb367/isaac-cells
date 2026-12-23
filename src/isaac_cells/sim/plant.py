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
from isaac_cells.control.interlock import exit_occupied
from isaac_cells.layout.spec import LayoutSpec, MachineSpec
from isaac_cells.registry import Registry
from isaac_cells.spatial import Transform, quat_to_matrix

from .world import World

Observer = Callable[["SimPlant", MachineSpec], Observation]
Applier = Callable[["SimPlant", MachineSpec, Action], None]
FaultApplier = Callable[["SimPlant", MachineSpec, dict[str, Any]], None]
OBSERVERS: Registry[Observer] = Registry("observer")
APPLIERS: Registry[Applier] = Registry("action applier")
FAULT_EFFECTS: Registry[FaultApplier] = Registry("fault effect applier")
LOCATED_KINDS = ("conveyor", "buffer", "diverter", "bin")


class SimPlant:
    """Adapts one ``World`` (one layout copy) to the runtime."""

    def __init__(self, world: World, reach_view: float = 1.15) -> None:
        self.world = world
        self.layout: LayoutSpec = world.layout
        self.reach_view = reach_view
        self._sent: dict[str, dict[str, Any]] = {}
        self._located = [m for m in self.layout.machines if m.kind in LOCATED_KINDS and m.footprint]
        self._next = {c.from_machine: c.to_machine for c in self.layout.connections if c.by_ports}
        self._exits: dict[str, list[Any]] = {}
        for c in self.layout.connections:
            if c.by_ports:
                self._exits.setdefault(c.from_machine, []).append(c)
        self.effects: dict[str, dict[str, Any]] = {}
        self._commanded: dict[str, Any] = {}  # belt, buffer and diverter speeds before fault scaling
        self._lock_at: dict[str, dict[int, float]] = {}  # joint angles held by joint locks
        self.interlocks = world.cfg.interlocks
        self.interlocked: set[str] = set()  # carriers stopped by back-pressure (see control.interlock)

    @property
    def time(self) -> float:
        """Simulated seconds since play."""
        return self.world.time

    @property
    def tick(self) -> float:
        """One item-update interval."""
        return self.world.cfg.physics_dt * self.world.cfg.item_update_every

    def advance(self, seconds: float) -> None:
        """Update the back-pressure interlocks, then simulate ``seconds``."""
        if self.interlocks:
            self.update_interlocks()
        self.world.run(seconds)

    def update_interlocks(self) -> None:
        """Stop each belt or diverter with an item at its exit while the machine after it is stopped.

        It restarts once the item leaves or the next machine runs.
        """
        w = self.world
        if w.pool is None:
            return
        held = self.holder()
        slots = [s for s in w.pool.active() if s not in held]
        xyz = w.pool.positions()[slots] if slots else np.zeros((0, 3))
        zone = w.pool.max_half_length + 0.05
        for mid in [*w.belts, *w.diverters]:
            exit_ = self._exit_of(mid)
            if exit_ is None:
                continue
            spec = self.layout.machine(mid)
            port, nxt = exit_
            top = float(spec.params.get("top_z", w.cfg.belt_top_z))
            half = float(spec.params["width"]) / 2
            stop = not running(self, nxt) and exit_occupied(
                spec.port_pose(port), half, zone, xyz, max_z=top + 2 * w.pool.max_half_length
            )
            if stop != (mid in self.interlocked):
                if mid in w.belts:
                    self._commanded.setdefault(mid, w.belts[mid].drive.speed)
                else:
                    self._commanded.setdefault(mid, w.diverters[mid].speed)
                (self.interlocked.add if stop else self.interlocked.discard)(mid)
                (_drive_belt if mid in w.belts else _drive_diverter)(self, mid)
            if mid in w.diverters:
                w.diverters[mid].held = stop  # lets a re-route take the waiting item out another exit

    def _exit_of(self, mid: str) -> tuple[str, str] | None:
        """The exit port items leave by and the machine after it (a diverter's routed exit)."""
        exits = self._exits.get(mid, [])
        if mid in self.world.diverters:
            route = self.world.diverters[mid].route
            exits = [c for c in exits if c.exit_port == route]
        if not exits:
            return None
        c = exits[0]
        assert c.exit_port is not None
        return c.exit_port, c.to_machine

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

    def set_faults(self, machine_id: str, effects: dict[str, Any]) -> None:
        """Apply the merged effects of a machine's active faults (``{}`` restores it), below its controller.

        Held actions are re-sent afterwards, so they take effect under the new limits.
        """
        spec = self.layout.machine(machine_id)
        self.effects[machine_id] = dict(effects)
        if spec.kind not in FAULT_EFFECTS:
            raise KeyError(f"no fault effects for machine kind {spec.kind!r}")
        FAULT_EFFECTS[spec.kind](self, spec, dict(effects))
        self._sent.pop(machine_id, None)

    def locked(self, machine_id: str) -> bool:
        """Whether a machine is locked out by a frozen fault."""
        return bool(self.effects.get(machine_id, {}).get("locked"))

    # privileged state
    def locate(self, x: float, y: float) -> str | None:
        """The belt, buffer, diverter or bin whose footprint contains ``(x, y)``."""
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
        for fid, buf in w.buffers.items():
            st.machines[fid] = {
                "speed": max(buf.speeds) if buf.speeds else 0.0,
                "zone_speed": list(buf.speeds),
                "zones": buf.n_zones,
                "n_items": sum(len(z) for z in buf.items()),
                "top_z": buf.top_z,
            }
        for nid, sensor in w.sensors.items():
            st.machines[nid] = sensor.observe()
        for bid, b in w.bins.items():
            st.machines[bid] = _bin_state(b)
        for mid in self.effects:
            if self.locked(mid):
                st.machines.setdefault(mid, {})["locked"] = True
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


def top_face(
    position: np.ndarray, quat: np.ndarray, size: tuple[float, float, float]
) -> tuple[tuple[float, float, float], float, float, tuple[float, float, float]]:
    """An item's most upward face: its centre, the item's size along it, how level it is, its outward normal.

    Level is 1 for a flat face; a tipped item in a pile shows any of its faces on top.
    """
    rot = quat_to_matrix(np.asarray(quat, float))
    up = int(np.argmax(np.abs(rot[2])))
    sign = 1.0 if rot[2, up] >= 0 else -1.0
    n = rot[:, up] * sign
    c = np.asarray(position, float) + n * size[up] / 2
    normal = (float(n[0]), float(n[1]), float(n[2]))
    return (float(c[0]), float(c[1]), float(c[2])), float(size[up]), float(abs(rot[2, up])), normal


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(np.array_equal(np.asarray(a, dtype=object), np.asarray(b, dtype=object)))
    except (ValueError, TypeError):
        return a == b


def _mount(spec: MachineSpec) -> tuple[float, float]:
    """The pedestal's top height and half diagonal, for carrying items clear of it."""
    from isaac_cells.robots import ROBOTS

    default = ROBOTS[spec.asset].mount_height if spec.asset in ROBOTS else 0.0
    height = float(spec.params.get("mount_height", default))
    fp = spec.footprint
    half = float(np.hypot(fp.length, fp.width)) / 2 if fp else 0.0
    return spec.pose.z + height, half


@OBSERVERS.register("robot")
def _observe_robot(plant: SimPlant, spec: MachineSpec) -> Observation:
    w = plant.world
    r = w.robots[spec.machine_id]
    tool = r.tool_pose()
    items: dict[int, dict[str, Any]] = {}
    if w.pool is not None:
        pos, quat = w.pool.poses()
        reach = float(r.model.reach) * plant.reach_view
        base = np.array(spec.pose.xy)
        for slot in w.pool.active():
            if np.hypot(*(pos[slot, :2] - base)) <= reach:
                rec = w.pool.records[slot]
                assert rec is not None
                top, height, flat, normal = top_face(pos[slot], quat[slot], rec.spec.size_m)
                items[rec.item_id] = {
                    "position": tuple(float(v) for v in pos[slot]),
                    "size": rec.spec.size_m,
                    "top": top,
                    "height": height,
                    "flat": flat,
                    "normal": normal,
                    "orientation": tuple(float(v) for v in quat[slot]),
                }
    return {
        "q": r.joint_positions(),
        "q_lower": r.effective_limits()[0],  # a fault's limits included
        "q_upper": r.effective_limits()[1],
        "qd": r.joint_velocities(),
        "qd_max": r.max_velocities(),  # a fault's velocity scale included
        "tool_position": tool.position,
        "base_position": (spec.pose.x, spec.pose.y, spec.pose.z),
        "mount": _mount(spec),
        "tool_orientation": tool.orientation,
        "gripper": bool(r.gripper.closed) if r.gripper else False,
        "holding": plant.item_id(r.gripper.holding) if r.gripper else None,
        "items": items,
    }


@APPLIERS.register("robot")
def _apply_robot(plant: SimPlant, spec: MachineSpec, action: Action) -> None:
    if plant.locked(spec.machine_id):
        return  # locked out: ignores every command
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
    mid = spec.machine_id
    return {"speed": plant.world.belts[mid].drive.speed, "interlocked": mid in plant.interlocked}


@APPLIERS.register("conveyor")
def _apply_belt(plant: SimPlant, spec: MachineSpec, action: Action) -> None:
    belt = plant.world.belts[spec.machine_id]
    speed = float(action.get("speed", plant._commanded.get(spec.machine_id, belt.drive.speed)))
    if action.get("enabled") is False:
        speed = 0.0
    plant._commanded[spec.machine_id] = speed
    _drive_belt(plant, spec.machine_id)


def _drive_belt(plant: SimPlant, mid: str) -> None:
    """Run a belt at its commanded speed times its fault scale (stopped when locked out)."""
    belt = plant.world.belts[mid]
    e = plant.effects.get(mid, {})
    stopped = e.get("locked") or mid in plant.interlocked
    speed = 0.0 if stopped else plant._commanded[mid] * float(e.get("speed_scale", 1.0))
    restart = belt.drive.speed == 0.0 and speed != 0.0
    belt.drive.set_speed(speed)
    if restart:
        plant.wake_on(mid)


@FAULT_EFFECTS.register("conveyor")
def _fault_belt(plant: SimPlant, spec: MachineSpec, effects: dict[str, Any]) -> None:
    plant._commanded.setdefault(spec.machine_id, plant.world.belts[spec.machine_id].drive.speed)
    _drive_belt(plant, spec.machine_id)


@OBSERVERS.register("sensor")
def _observe_sensor(plant: SimPlant, spec: MachineSpec) -> Observation:
    return plant.world.sensors[spec.machine_id].observe()


def running(plant: SimPlant, machine_id: str) -> bool:
    """Whether a machine takes items on (a belt, buffer entry zone or diverter surface moving)."""
    w = plant.world
    if plant.locked(machine_id):
        return False
    if machine_id in w.belts:
        return w.belts[machine_id].drive.speed != 0.0
    if machine_id in w.buffers:
        return w.buffers[machine_id].speeds[0] != 0.0
    if machine_id in w.diverters:
        return w.diverters[machine_id].speed != 0.0
    if machine_id in w.bins:
        return w.bins[machine_id].accepts()
    return True  # sinks and anything else accept items


def _bin_state(b: Any) -> dict[str, Any]:
    return {
        "n_items": b.n_items,
        "capacity": b.capacity,
        "entry_height": b.entry_height,
        "accepts": b.accepts(),
        "top_z": b.top_z,
    }


@OBSERVERS.register("bin")
def _observe_bin(plant: SimPlant, spec: MachineSpec) -> Observation:
    return _bin_state(plant.world.bins[spec.machine_id])


@OBSERVERS.register("buffer")
def _observe_buffer(plant: SimPlant, spec: MachineSpec) -> Observation:
    buf = plant.world.buffers[spec.machine_id]
    nxt = plant._next.get(spec.machine_id)
    return {
        "zone_speed": list(buf.speeds),
        "zone_blocked": [e.blocked for e in buf.eyes],
        "zone_eye_item": [e.blocked_by for e in buf.eyes],
        "zone_items": buf.items(),
        "release": True if nxt is None else running(plant, nxt),
        "speed": max(buf.speeds) if buf.speeds else 0.0,
    }


@APPLIERS.register("buffer")
def _apply_buffer(plant: SimPlant, spec: MachineSpec, action: Action) -> None:
    buf = plant.world.buffers[spec.machine_id]
    cmd = list(plant._commanded.get(spec.machine_id, buf.speeds))
    if "speed" in action:
        cmd = [float(action["speed"])] * buf.n_zones
    if "zone_speed" in action:
        cmd = [float(v) for v in action["zone_speed"]]
    if action.get("enabled") is False:
        cmd = [0.0] * buf.n_zones
    plant._commanded[spec.machine_id] = cmd
    _drive_buffer(plant, spec.machine_id)


def _drive_buffer(plant: SimPlant, mid: str) -> None:
    """Zone speeds: commanded, times the fault scale; blocked zones and locked buffers stopped."""
    buf = plant.world.buffers[mid]
    e = plant.effects.get(mid, {})
    scale = 0.0 if e.get("locked") else float(e.get("speed_scale", 1.0))
    blocked = set(e.get("blocked_zones", ()))
    speeds = [0.0 if k in blocked else v * scale for k, v in enumerate(plant._commanded[mid])]
    if buf.set_speeds(speeds):
        plant.wake_on(mid)


@FAULT_EFFECTS.register("buffer")
def _fault_buffer(plant: SimPlant, spec: MachineSpec, effects: dict[str, Any]) -> None:
    plant._commanded.setdefault(spec.machine_id, list(plant.world.buffers[spec.machine_id].speeds))
    _drive_buffer(plant, spec.machine_id)


@OBSERVERS.register("diverter")
def _observe_diverter(plant: SimPlant, spec: MachineSpec) -> Observation:
    w = plant.world
    d = w.diverters[spec.machine_id]
    occupied = w.pool is not None and d.occupied(w.pool.positions(), w.pool.active())
    exits = {c.exit_port: running(plant, c.to_machine) for c in plant._exits.get(spec.machine_id, [])}
    return {
        "route": d.route,
        "pending": d.pending[0] if d.pending else None,
        "speed": d.speed,
        "occupied": occupied,
        "exits_open": exits,
        "interlocked": spec.machine_id in plant.interlocked,
    }


@APPLIERS.register("diverter")
def _apply_diverter(plant: SimPlant, spec: MachineSpec, action: Action) -> None:
    d = plant.world.diverters[spec.machine_id]
    e = plant.effects.get(spec.machine_id, {})
    if "route" in action and "stuck_route" not in e and not e.get("locked"):
        d.command(str(action["route"]), plant.world.time)
    if "speed" in action:
        plant._commanded[spec.machine_id] = float(action["speed"])
        _drive_diverter(plant, spec.machine_id)


def _drive_diverter(plant: SimPlant, mid: str) -> None:
    d = plant.world.diverters[mid]
    e = plant.effects.get(mid, {})
    stopped = e.get("locked") or mid in plant.interlocked
    speed = 0.0 if stopped else plant._commanded[mid] * float(e.get("speed_scale", 1.0))
    restart = d.speed == 0.0 and speed != 0.0
    d.set_speed(speed)
    if restart:
        plant.wake_on(mid)


@FAULT_EFFECTS.register("diverter")
def _fault_diverter(plant: SimPlant, spec: MachineSpec, effects: dict[str, Any]) -> None:
    d = plant.world.diverters[spec.machine_id]
    plant._commanded.setdefault(spec.machine_id, d.speed)
    if "stuck_route" in effects:  # stuck where the fault puts it, at once
        d.route, d.pending = str(effects["stuck_route"]), None
        d.set_speed(d.speed)
    _drive_diverter(plant, spec.machine_id)


@FAULT_EFFECTS.register("robot")
def _fault_robot(plant: SimPlant, spec: MachineSpec, effects: dict[str, Any]) -> None:
    r = plant.world.robots[spec.machine_id]
    n = len(r.model.arm_joints)
    lo = _limits(effects.get("joint_lower"), n)
    hi = _limits(effects.get("joint_upper"), n)
    held = plant._lock_at.setdefault(spec.machine_id, {})
    locks = set(effects.get("lock_joints", ()))
    q = r.joint_positions()
    for j in list(held):
        if j not in locks:
            del held[j]
    for j in locks:
        held.setdefault(j, float(q[j]))
    if held:
        lo = np.full(n, np.nan) if lo is None else lo
        hi = np.full(n, np.nan) if hi is None else hi
        for j, angle in held.items():
            lo[j], hi[j] = angle, angle
    r.set_fault(lo, hi, effects.get("joint_velocity_scale"), bool(effects.get("locked")))
    g = r.gripper
    if g is not None and hasattr(g, "success_probability"):
        nominal = plant._commanded.setdefault(f"{spec.machine_id}/suction", float(g.success_probability))
        g.success_probability = nominal * float(effects.get("suction_success", 1.0))  # type: ignore[attr-defined]
        if effects.get("drop"):
            if g.holding is not None:
                plant.world.record_fault_drop(g.holding, spec.machine_id)
            g.command(False)


def _limits(values: Any, n: int) -> np.ndarray | None:
    if values is None:
        return None
    return np.array([np.nan if v is None else float(v) for v in values], float)


def runtime_factory(
    layout: LayoutSpec,
    *,
    setup: Callable[[Any], None] | None = None,
    **build_kwargs: Any,
) -> Callable[[int | None], Any]:
    """``seed -> Runtime`` on a freshly built world each call (for ``envs``).

    Belts are started, then ``setup(rt)`` attaches any background controllers or supervisors.
    ``build_kwargs`` go to ``sim.builder.build``.
    """
    from isaac_cells.control.runtime import Runtime

    from .builder import build

    def make(seed: int | None) -> Runtime:
        world = build(layout, seed=seed or 0, **build_kwargs)
        world.start_belts()
        rt = Runtime(SimPlant(world))
        if setup is not None:
            setup(rt)
        return rt

    return make
