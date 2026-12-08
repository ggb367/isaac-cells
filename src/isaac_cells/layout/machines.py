"""Factories for machine specs with their ports and footprints.

Each factory places the machine at the origin; ``LayoutBuilder`` moves it into place. Conventions:
belts run along local +x with the origin at their centre; port yaw is the direction items flow.
"""

from __future__ import annotations

import math
from typing import Any

from .geometry import Footprint, Pose
from .spec import MachineSpec, PortSpec

ENTRY, EXIT = "in", "out"


def conveyor(
    machine_id: str,
    length: float,
    width: float,
    *,
    asset: str = "conveyor/straight",
    speed: float = 0.3,
    max_speed: float = 0.6,
    fed: bool = True,
    **params: Any,
) -> MachineSpec:
    """A straight belt with an exit at its downstream end and, if ``fed``, an entry at its upstream end.

    A belt that receives items only from robots placing onto it is not ``fed``.
    """
    ports = [PortSpec(ENTRY, "entry", Pose(-length / 2, 0.0))] if fed else []
    ports.append(PortSpec(EXIT, "exit", Pose(length / 2, 0.0)))
    return MachineSpec(
        machine_id,
        "conveyor",
        asset,
        Pose(),
        params={"length": length, "width": width, "speed": speed, "max_speed": max_speed, **params},
        ports=ports,
        footprint=Footprint(length, width),
    )


def curve(
    machine_id: str,
    radius: float,
    angle: float,
    width: float,
    *,
    asset: str = "conveyor/curve",
    speed: float = 0.3,
    max_speed: float = 0.6,
    **params: Any,
) -> MachineSpec:
    """A belt turning through ``angle`` (rad, positive = left) at centreline ``radius``.

    The origin is the centre of the arc; items enter heading local +x and leave heading ``angle``.
    """
    if not 0 < abs(angle) <= math.pi:
        raise ValueError("curve angle must be in (0, pi] in magnitude")
    side = math.copysign(radius, angle)
    entry = Pose(0.0, -side, 0.0, 0.0)
    exit_ = Pose(0.0, 0.0, 0.0, angle) @ entry
    xs, ys = [], []
    for k in range(33):  # the band's extent, sampled along the arc
        a = angle * k / 32
        for r in (radius - width / 2, radius + width / 2):
            p = Pose(0.0, 0.0, 0.0, a) @ Pose(0.0, -math.copysign(r, angle))
            xs.append(p.x)
            ys.append(p.y)
    return MachineSpec(
        machine_id,
        "conveyor",
        asset,
        Pose(),
        params={
            "radius": radius,
            "angle": angle,
            "width": width,
            "speed": speed,
            "max_speed": max_speed,
            **params,
        },
        ports=[PortSpec(ENTRY, "entry", entry), PortSpec(EXIT, "exit", Pose(exit_.x, exit_.y, 0.0, angle))],
        footprint=Footprint(
            max(xs) - min(xs), max(ys) - min(ys), (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        ),
    )


def buffer(
    machine_id: str,
    n_zones: int,
    zone_length: float,
    width: float,
    *,
    asset: str = "conveyor/accumulation",
    speed: float = 0.3,
    **params: Any,
) -> MachineSpec:
    """An accumulation conveyor of ``n_zones`` zones; geometrically a straight belt."""
    m = conveyor(machine_id, n_zones * zone_length, width, asset=asset, speed=speed, **params)
    m.kind = "buffer"
    m.params.update(n_zones=n_zones, zone_length=zone_length, release="fifo")
    return m


def diverter(
    machine_id: str,
    width: float,
    *,
    branches: tuple[float, ...] = (math.pi / 2,),
    asset: str = "conveyor/diverter",
    switch_time: float = 0.5,
    **params: Any,
) -> MachineSpec:
    """A square junction: one entry, a ``straight`` exit, and one exit per branch angle (``branch_0``, ...).

    A branch at +pi/2 leaves to the left of the flow, at -pi/2 to the right.
    """
    half = width / 2
    ports = [PortSpec(ENTRY, "entry", Pose(-half, 0.0)), PortSpec("straight", "exit", Pose(half, 0.0))]
    for i, angle in enumerate(branches):
        side = math.copysign(half, math.sin(angle))
        ports.append(PortSpec(f"branch_{i}", "exit", Pose(0.0, side, 0.0, angle)))
    return MachineSpec(
        machine_id,
        "diverter",
        asset,
        Pose(),
        params={"width": width, "switch_time": switch_time, **params},
        ports=ports,
        footprint=Footprint(width, width),
    )


def source(machine_id: str, width: float, *, depth: float = 0.2, **params: Any) -> MachineSpec:
    """Where items enter the layout; one exit."""
    return MachineSpec(
        machine_id,
        "source",
        "source",
        Pose(),
        params=dict(params),
        ports=[PortSpec(EXIT, "exit", Pose(depth / 2, 0.0))],
        footprint=Footprint(depth, width),
    )


def sink(machine_id: str, width: float, *, depth: float = 0.2, **params: Any) -> MachineSpec:
    """Where items leave the layout and are counted; one entry."""
    return MachineSpec(
        machine_id,
        "sink",
        "sink",
        Pose(),
        params=dict(params),
        ports=[PortSpec(ENTRY, "entry", Pose(-depth / 2, 0.0))],
        footprint=Footprint(depth, width),
    )


def robot(
    machine_id: str,
    asset: str,
    *,
    reach: float,
    base_size: float = 0.5,
    cycle_time: float = 3.3,
    **params: Any,
) -> MachineSpec:
    """A robot on a square base. It picks and places by reach, so it has no ports."""
    return MachineSpec(
        machine_id,
        "robot",
        asset,
        Pose(),
        params={"reach": reach, "cycle_time": cycle_time, **params},
        footprint=Footprint(base_size, base_size),
    )
