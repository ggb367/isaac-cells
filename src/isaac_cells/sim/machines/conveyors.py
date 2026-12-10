"""Belts: straight and curved conveyors as kinematic bodies with a driven surface.

How a belt's surface is driven sits behind ``BeltDrive``, chosen by name from ``BELT_DRIVES``:

- ``surface_velocity`` (default) writes ``PhysxSurfaceVelocityAPI`` directly. It works under raw physics
  stepping, which is what headless data generation uses.
- ``omnigraph`` wires Isaac Sim's ``IsaacConveyor`` node (``create_conveyor_belt``). It only ticks when
  the Kit app loop runs (``SimConfig.step_mode="app"``), and ``enabled=False`` alone leaves the last
  velocity on the belt, so stopping also zeroes the surface velocity.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import omni.graph.core as og
from pxr import Gf, PhysxSchema, Usd

from isaac_cells.layout.geometry import Pose
from isaac_cells.layout.spec import MachineSpec
from isaac_cells.registry import Registry

from ..config import SimConfig
from ..stage import box_collider, kinematic_body, physics_material
from .belt_visuals import BELT_VISUALS


@dataclass(frozen=True)
class SurfaceMotion:
    """What a speed of 1 m/s means on this body: a linear direction, or an angular rate (rad/s per m/s).

    For a curve the body origin is the arc centre, so a rate of 1/radius moves the centreline at 1 m/s.
    """

    linear: tuple[float, float, float] = (1.0, 0.0, 0.0)
    angular_z: float = 0.0


class BeltDrive:
    """Sets the speed (m/s along the belt's centreline) of one kinematic body's surface."""

    def __init__(self, body: Usd.Prim, motion: SurfaceMotion) -> None:
        self.body = body
        self.motion = motion
        self._api = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(body)
        self._speed = 0.0
        self.write(0.0)

    @property
    def speed(self) -> float:
        """The commanded speed (m/s)."""
        return self._speed

    def set_speed(self, speed: float) -> None:
        """Run the surface at ``speed`` m/s (0 stops it; negative runs it backwards)."""
        self._speed = float(speed)
        self.write(self._speed)

    def write(self, speed: float) -> None:
        """Author the surface velocity for ``speed``."""
        lx, ly, lz = self.motion.linear
        # Create*Attr returns the attribute when it already exists.
        self._api.CreateSurfaceVelocityAttr().Set(Gf.Vec3f(lx * speed, ly * speed, lz * speed))
        # USD Physics angular velocities are in degrees per second.
        w = math.degrees(self.motion.angular_z * speed)
        self._api.CreateSurfaceAngularVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, w))


class OmniGraphBeltDrive(BeltDrive):
    """Drives the belt through Isaac Sim's ``IsaacConveyor`` OmniGraph node (needs ``step_mode="app"``)."""

    def __init__(self, body: Usd.Prim, motion: SurfaceMotion) -> None:
        from isaacsim.core.experimental.utils.app import enable_extension

        enable_extension("isaacsim.asset.gen.conveyor")
        from isaacsim.asset.gen.conveyor import create_conveyor_belt

        super().__init__(body, motion)
        node = create_conveyor_belt(body.GetStage(), body)
        self._graph = str(node.GetPath().GetParentPath())
        node_path = str(node.GetPath())
        curved = motion.angular_z != 0.0
        direction = [0.0, 0.0, motion.angular_z] if curved else list(motion.linear)
        og.Controller.set(og.Controller.attribute(f"{node_path}.inputs:direction"), direction)
        og.Controller.set(og.Controller.attribute(f"{node_path}.inputs:curved"), curved)
        self._enabled = og.Controller.attribute(f"{node_path}.inputs:enabled")

    def set_speed(self, speed: float) -> None:
        """Set the graph's ``Velocity`` variable; at 0 also disable the node and zero the surface."""
        self._speed = float(speed)
        graph = og.get_graph_by_path(self._graph)
        graph.find_variable("Velocity").set(graph.get_default_graph_context(), self._speed)
        og.Controller.set(self._enabled, self._speed != 0.0)
        if self._speed == 0.0:  # the node returns early when disabled and leaves the old velocity authored
            self.write(0.0)


BELT_DRIVES: Registry[Callable[[Usd.Prim, SurfaceMotion], BeltDrive]] = Registry("belt drive")
BELT_DRIVES.add("surface_velocity", BeltDrive)
BELT_DRIVES.add("omnigraph", OmniGraphBeltDrive)


@dataclass
class Belt:
    """A built belt: its spec, its body prim, and its drive."""

    spec: MachineSpec
    body: Usd.Prim
    drive: BeltDrive
    top_z: float

    @property
    def nominal_speed(self) -> float:
        """The speed in the spec's ``params`` (m/s), 0 if none."""
        return float(self.spec.params.get("speed", 0.0))


def build_belt(stage: Usd.Stage, spec: MachineSpec, path: str, cfg: SimConfig) -> Belt:
    """A straight belt or a curve (``params["radius"]``), at its layout pose, stopped."""
    top = float(spec.params.get("top_z", cfg.belt_top_z))
    t = cfg.belt_thickness
    width = float(spec.params["width"])
    body = kinematic_body(stage, path, spec.pose, z=top - t / 2)
    material = physics_material(stage, "belt", cfg.belt_friction)
    if "radius" in spec.params:
        radius, angle = float(spec.params["radius"]), float(spec.params["angle"])
        n = max(4, math.ceil(abs(angle) * cfg.curve_segments_per_rad))
        side = math.copysign(radius, angle)
        chord = 2 * (radius + width / 2) * math.sin(abs(angle) / n / 2) * 1.02  # small overlap, no gaps
        for k in range(n):
            a = angle * (k + 0.5) / n
            seg = Pose(0.0, 0.0, 0.0, a) @ Pose(0.0, -side)
            box_collider(stage, f"{path}/segment_{k:02d}", (chord, width, t), seg, material)
        motion = SurfaceMotion(linear=(0.0, 0.0, 0.0), angular_z=1.0 / side)
    else:
        length = float(spec.params["length"])
        surface = box_collider(stage, f"{path}/surface", (length, width, t), material=material)
        BELT_VISUALS[cfg.belt_visual](stage, path, length, width, t / 2, [surface], cfg)
        motion = SurfaceMotion()
    return Belt(spec, body, BELT_DRIVES[cfg.belt_drive](body, motion), top)
