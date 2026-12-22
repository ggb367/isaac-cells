"""Diverters as switchable split belts.

The junction is one kinematic surface. Each exit port has its own surface motion (toward that exit), and
``route`` selects which one runs; the change takes effect ``switch_time`` seconds after it is commanded and
only while no item is on the junction (switching under an item would throw it off), as a real switch would.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from pxr import Usd

from isaac_cells.layout.spec import MachineSpec

from ..config import SimConfig
from ..stage import box_collider, kinematic_body, physics_material
from .belt_visuals import BELT_VISUALS
from .conveyors import BeltDrive, SurfaceMotion


@dataclass
class Diverter:
    """A built diverter. ``route`` is the exit in effect; ``pending`` a commanded change not yet applied."""

    spec: MachineSpec
    body: Usd.Prim
    drive: BeltDrive
    speed: float
    switch_time: float
    route: str = "straight"
    pending: tuple[str, float] | None = None
    motions: dict[str, SurfaceMotion] = field(default_factory=dict)
    held: bool = False  # an item waits on the junction for a stopped exit (set by the plant's interlock)

    @property
    def exits(self) -> list[str]:
        """Exit port names."""
        return list(self.motions)

    def command(self, exit_port: str, now: float) -> None:
        """Route to ``exit_port`` from ``now + switch_time`` on (no-op if already routed or pending there)."""
        if exit_port not in self.motions:
            raise KeyError(f"{self.spec.machine_id} has no exit {exit_port!r}; exits: {self.exits}")
        target = self.pending[0] if self.pending else self.route
        if exit_port != target:
            self.pending = (exit_port, now + self.switch_time)

    def occupied(self, positions: np.ndarray, active: list[int], margin: float = 0.15) -> bool:
        """Whether any active item's centre is over the junction (plus ``margin``)."""
        if not active:
            return False
        to_local = self.spec.pose.inverse()
        half = float(self.spec.params["width"]) / 2 + margin
        for slot in active:
            x, y = to_local.point(float(positions[slot, 0]), float(positions[slot, 1]))
            if abs(x) <= half and abs(y) <= half:
                return True
        return False

    def update(
        self, now: float, positions: np.ndarray | None = None, active: list[int] | None = None
    ) -> None:
        """Apply a pending route change once its switch time has passed and the junction is clear.

        A held diverter switches with the item still on it: that item waits for a stopped exit, and the switch
        sends it out the new one instead of stopping everything behind it.
        """
        if self.pending and now >= self.pending[1] - 1e-9:
            if positions is not None and not self.held and self.occupied(positions, active or []):
                return
            self.route, self.pending = self.pending[0], None
            self._apply()

    def set_speed(self, speed: float) -> None:
        """Surface speed (m/s) toward the routed exit."""
        self.speed = speed
        self._apply()

    def _apply(self) -> None:
        self.drive.motion = self.motions[self.route]
        self.drive.set_speed(self.speed)


def exit_motion(yaw: float, half: float) -> SurfaceMotion:
    """Junction motion toward an exit at ``yaw`` for items entering at ``(-half, 0)`` heading +x.

    Straight on is linear. A turn is a rotation about a pivot ``(-half, +-R)``, ``R = half / tan(|yaw| / 2)``,
    so the arc is tangent to the entry line and to the exit line: items are carried round to the exit's
    centreline instead of being pushed sideways off the trunk edge. With the body origin at the junction
    centre that rotation is ``angular_z = +-1/R`` plus a linear term ``(1, +-half/R)``.
    """
    if abs(math.sin(yaw)) < 1e-9:
        return SurfaceMotion(linear=(math.cos(yaw), 0.0, 0.0))
    side = math.copysign(1.0, yaw)
    radius = half / math.tan(abs(yaw) / 2)
    return SurfaceMotion(linear=(1.0, side * half / radius, 0.0), angular_z=side / radius)


def build_diverter(stage: Usd.Stage, spec: MachineSpec, path: str, cfg: SimConfig) -> Diverter:
    """A square junction at the diverter's pose, routed ``straight`` and running at ``params["speed"]``."""
    top = float(spec.params.get("top_z", cfg.belt_top_z))
    width = float(spec.params["width"])
    body = kinematic_body(stage, path, spec.pose, z=top - cfg.belt_thickness / 2)
    surface = box_collider(
        stage,
        f"{path}/surface",
        (width, width, cfg.belt_thickness),
        material=physics_material(stage, "belt", cfg.belt_friction),
    )
    BELT_VISUALS[cfg.belt_visual](stage, path, width, width, cfg.belt_thickness / 2, [surface], cfg)
    motions = {p.name: exit_motion(p.pose.yaw, width / 2) for p in spec.ports_of("exit")}
    first = "straight" if "straight" in motions else next(iter(motions))
    drive = BeltDrive(body, motions[first])
    speed = float(spec.params.get("speed", 0.3))
    d = Diverter(spec, body, drive, speed, float(spec.params.get("switch_time", 0.5)), first, motions=motions)
    d.set_speed(speed)
    return d
