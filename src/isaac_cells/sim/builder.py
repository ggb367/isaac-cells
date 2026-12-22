"""Build a ``LayoutSpec`` into the stage: every machine at ``<root>/Layout/<machine_id>`` (root ``/World``).

Each machine kind has a builder in ``BUILDERS``; kinds without one are listed in ``World.unbuilt``. Sensors
are not prims: they cast against item poses each item update (``isaac_cells.sensors``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from isaacsim.core.simulation_manager import SimulationManager
from pxr import Usd, UsdGeom

from isaac_cells.items.sampler import ItemSampler
from isaac_cells.layout.geometry import Pose
from isaac_cells.layout.rails import layout_rails
from isaac_cells.layout.spec import LayoutSpec, MachineSpec
from isaac_cells.registry import Registry
from isaac_cells.sensors import make_sensor

from .config import SimConfig
from .items.dump import Dump
from .items.pool import ItemPool
from .items.sink import Sink
from .items.source import Source
from .machines.bins import build_bin
from .machines.buffers import build_buffer
from .machines.conveyors import build_belt
from .machines.diverters import build_diverter
from .machines.robots import build_robot
from .stage import WORLD, box_collider, env_root, new_stage, physics_material, play
from .world import World

MachineBuilder = Callable[[World, MachineSpec, str], None]
BUILDERS: Registry[MachineBuilder] = Registry("machine builder")


@BUILDERS.register("conveyor")
def _belt(world: World, spec: MachineSpec, path: str) -> None:
    world.belts[spec.machine_id] = build_belt(world.stage, spec, path, world.cfg)


@BUILDERS.register("buffer")
def _buffer(world: World, spec: MachineSpec, path: str) -> None:
    world.buffers[spec.machine_id] = build_buffer(world.stage, spec, path, world.cfg)


@BUILDERS.register("bin")
def _bin(world: World, spec: MachineSpec, path: str) -> None:
    world.bins[spec.machine_id] = build_bin(world.stage, spec, path, world.cfg)


@BUILDERS.register("diverter")
def _diverter(world: World, spec: MachineSpec, path: str) -> None:
    world.diverters[spec.machine_id] = build_diverter(world.stage, spec, path, world.cfg)


@BUILDERS.register("robot")
def _robot(world: World, spec: MachineSpec, path: str) -> None:
    seed = world.seed * 1000 + 500 + len(world.robots)  # disjoint from source seeds
    world.robots[spec.machine_id] = build_robot(
        world.stage, spec, path, world.cfg, seed=seed, origin=world.origin
    )


@BUILDERS.register("sink")
def _sink(world: World, spec: MachineSpec, path: str) -> None:
    world.sinks[spec.machine_id] = Sink(spec, top_z=float(spec.params.get("top_z", world.cfg.belt_top_z)))


@BUILDERS.register("sensor")
def _sensor(world: World, spec: MachineSpec, path: str) -> None:
    world.sensors[spec.machine_id] = make_sensor(spec)


@BUILDERS.register("source")
def _source(world: World, spec: MachineSpec, path: str) -> None:
    pass  # sources need the item pool; built after it


def author(
    stage: Usd.Stage,
    layout: LayoutSpec,
    cfg: SimConfig,
    *,
    seed: int = 0,
    root: str = WORLD,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    item_mix: Mapping[str, float] | None = None,
    sources: Mapping[str, Mapping[str, Any]] | None = None,
    dumps: Mapping[str, Mapping[str, Any]] | None = None,
) -> World:
    """Author ``layout`` under ``root`` (placed at ``origin``) on an existing stage, before play.

    Returns a ``World`` whose physics handles are created by ``start`` once the timeline plays.
    """
    env_root(stage, root, origin)
    world = World(stage, layout, cfg, seed=seed, root=root, origin=origin)
    UsdGeom.Xform.Define(stage, world.layout_root)
    for spec in layout.machines:
        if spec.kind in BUILDERS:
            BUILDERS[spec.kind](world, spec, world.machine_path(spec.machine_id))
        else:
            world.unbuilt.append(spec.machine_id)
    if cfg.rails:
        _rails(world)
    source_specs = [m for m in layout.machines if m.kind == "source"]
    settings = {m.machine_id: {**m.params, **(sources or {}).get(m.machine_id, {})} for m in source_specs}
    world.source_settings = settings
    mixes = {sid: s.get("mix", item_mix) for sid, s in settings.items()}
    world.source_mixes = mixes
    world.dump_settings = {name: {"mix": item_mix, **d} for name, d in (dumps or {}).items()}
    dump_mixes = [d["mix"] for d in world.dump_settings.values()]
    variants = sorted({v for mix in [*mixes.values(), *dump_mixes] for v in (mix or ItemSampler().variants)})
    has_items = bool(source_specs or world.dump_settings)
    world.pool = ItemPool(stage, variants, cfg, root=root, origin=origin) if has_items else None
    return world


def _rails(world: World) -> None:
    """Static side rails (``layout.rails``) at ``<root>/Rails/<machine_id>/rail_<k>``."""
    cfg, stage = world.cfg, world.stage
    material = physics_material(stage, "rail", cfg.rail_friction)
    below = 0.02  # reach a little below the belt top, so no gap opens under the rail
    UsdGeom.Xform.Define(stage, f"{world.root}/Rails")
    for mid, rails in layout_rails(world.layout, cfg.rail_thickness, cfg.curve_segments_per_rad).items():
        top = float(world.layout.machine(mid).params.get("top_z", cfg.belt_top_z))
        height = cfg.rail_height + below
        UsdGeom.Xform.Define(stage, f"{world.root}/Rails/{mid}")
        for k, r in enumerate(rails):
            pose = Pose(r.pose.x, r.pose.y, top - below + height / 2, r.pose.yaw)
            path = f"{world.root}/Rails/{mid}/rail_{k:02d}"
            box_collider(stage, path, (r.length, cfg.rail_thickness, height), pose, material)


def start(world: World) -> World:
    """Create physics views and sources once the timeline plays."""
    world.steps_at_start = SimulationManager.get_num_physics_steps()
    if world.pool is not None:
        world.pool.start()
    for robot in world.robots.values():
        robot.start()
    layout, cfg, seed = world.layout, world.cfg, world.seed
    downstream = {c.from_machine: c.to_machine for c in layout.connections if c.by_ports}
    for index, (sid, s) in enumerate(world.source_settings.items()):
        spec = layout.machine(sid)
        nxt = layout.machine(downstream[sid])
        assert world.pool is not None
        world.sources[sid] = Source(
            spec,
            world.pool,
            ItemSampler(world.source_mixes[sid], seed=seed * 1000 + index),
            top_z=float(nxt.params.get("top_z", cfg.belt_top_z)),
            rate=float(s.get("rate", 20.0)),
            arrival=str(s.get("arrival", "interval")),
            seed=seed * 1000 + index,
            gap=cfg.spawn_gap,
            limit=s.get("limit"),
            burst=int(s.get("burst", 1)),
        )
    for index, (name, d) in enumerate(world.dump_settings.items()):
        assert world.pool is not None
        dseed = seed * 1000 + 900 + index  # disjoint from source and robot seeds
        world.dumps[name] = Dump(
            name,
            world.bins[str(d["bin"])],
            world.pool,
            ItemSampler(d.get("mix"), seed=dseed),
            count=int(d["count"]),
            at=float(d.get("at", 0.0)),
            interval=float(d.get("interval", 0.15)),
            seed=dseed,
        )
    return world


def build(
    layout: LayoutSpec,
    cfg: SimConfig | None = None,
    *,
    seed: int = 0,
    item_mix: Mapping[str, float] | None = None,
    sources: Mapping[str, Mapping[str, Any]] | None = None,
    dumps: Mapping[str, Mapping[str, Any]] | None = None,
) -> World:
    """Build ``layout`` on a new stage, start physics, and return the ``World``.

    Each source spawns from its own ``ItemSampler`` seeded from ``seed`` and its index. ``sources`` overrides
    a source's ``rate`` (items/min), ``arrival``, ``limit`` or ``mix`` by machine id; defaults come from the
    source's ``params``.
    """
    cfg = cfg or SimConfig()
    stage = new_stage(cfg)
    world = author(stage, layout, cfg, seed=seed, item_mix=item_mix, sources=sources, dumps=dumps)
    play()
    return start(world)
