"""Diverters as switchable split belts.

The junction is one kinematic surface. Each exit port has its own surface motion (toward that exit), and
``route`` selects which one runs; the change takes effect ``switch_time`` seconds after it is commanded,
as a real gate or belt switch would.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pxr import Usd

from isaac_cells.layout.spec import MachineSpec

from ..config import SimConfig
from ..stage import box_collider, kinematic_body, physics_material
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

    def update(self, now: float) -> None:
        """Apply a pending route change once its switch time has passed."""
        if self.pending and now >= self.pending[1] - 1e-9:
            self.route, self.pending = self.pending[0], None
            self._apply()

    def set_speed(self, speed: float) -> None:
        """Surface speed (m/s) toward the routed exit."""
        self.speed = speed
        self._apply()

    def _apply(self) -> None:
        self.drive.motion = self.motions[self.route]
        self.drive.set_speed(self.speed)


def build_diverter(stage: Usd.Stage, spec: MachineSpec, path: str, cfg: SimConfig) -> Diverter:
    """A square junction at the diverter's pose, routed ``straight`` and running at ``params["speed"]``."""
    top = float(spec.params.get("top_z", cfg.belt_top_z))
    width = float(spec.params["width"])
    body = kinematic_body(stage, path, spec.pose, z=top - cfg.belt_thickness / 2)
    box_collider(
        stage,
        f"{path}/surface",
        (width, width, cfg.belt_thickness),
        material=physics_material(stage, "belt", cfg.belt_friction),
    )
    motions = {
        p.name: SurfaceMotion(linear=(math.cos(p.pose.yaw), math.sin(p.pose.yaw), 0.0))
        for p in spec.ports_of("exit")
    }
    first = "straight" if "straight" in motions else next(iter(motions))
    drive = BeltDrive(body, motions[first])
    speed = float(spec.params.get("speed", 0.3))
    d = Diverter(spec, body, drive, speed, float(spec.params.get("switch_time", 0.5)), first, motions=motions)
    d.set_speed(speed)
    return d
