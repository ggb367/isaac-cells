"""Buffers: accumulation conveyors split into zones, each its own belt drive with a photo eye at its end.

A buffer machine (``layout.machines.buffer``) is built as ``n_zones`` straight belts end to end under the
machine prim (``<path>/zone_<k>``). Each zone has a photo eye ``eye_margin`` before its downstream end and a
zone sensor over its length (both pure Python, fed item poses with the world's sensors), so a controller
(``control.accumulation.ZeroPressureAccumulation``) can queue items one per zone without touching.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pxr import Usd

from isaac_cells.layout.geometry import Pose
from isaac_cells.layout.machines import conveyor, zone
from isaac_cells.layout.spec import MachineSpec
from isaac_cells.sensors import ItemPoses, PhotoEye, Zone

from ..config import SimConfig
from .conveyors import Belt, build_belt

ZONE_SKIP = ("length", "width", "n_zones", "zone_length", "top_z")  # buffer params a zone belt does not take


@dataclass
class Buffer:
    """A built buffer: zone belts (upstream first), their end photo eyes and zone sensors."""

    spec: MachineSpec
    zones: list[Belt]
    eyes: list[PhotoEye]
    areas: list[Zone]
    speeds: list[float] = field(default_factory=list)

    @property
    def n_zones(self) -> int:
        """Zone count (the buffer's capacity)."""
        return len(self.zones)

    @property
    def top_z(self) -> float:
        """Belt top height."""
        return self.zones[0].top_z

    def update(self, now: float, items: ItemPoses) -> None:
        """Update every zone's eye and zone sensor."""
        for eye, area in zip(self.eyes, self.areas, strict=True):
            eye.update(now, items)
            area.update(now, items)

    def set_speeds(self, speeds: list[float]) -> list[int]:
        """Drive each zone; returns the zones that restarted."""
        restarted = []
        for k, (z, v) in enumerate(zip(self.zones, speeds, strict=True)):
            if z.drive.speed == 0.0 and v != 0.0:
                restarted.append(k)
            z.drive.set_speed(float(v))
        self.speeds = [float(v) for v in speeds]
        return restarted

    def items(self) -> list[list[int]]:
        """Item ids inside each zone."""
        return [list(a.items) for a in self.areas]


def build_buffer(
    stage: Usd.Stage, spec: MachineSpec, path: str, cfg: SimConfig, eye_margin: float = 0.03
) -> Buffer:
    """``n_zones`` zone belts along the buffer's length, stopped, with an eye and a zone sensor each."""
    n = int(spec.params["n_zones"])
    length = float(spec.params["length"])
    width = float(spec.params["width"])
    zl = length / n
    top = float(spec.params.get("top_z", cfg.belt_top_z))
    zones, eyes, areas = [], [], []
    for k in range(n):
        centre = spec.pose @ Pose(-length / 2 + (k + 0.5) * zl, 0.0)
        params = {
            key: v
            for key, v in spec.params.items()
            if key not in ("length", "width", "n_zones", "zone_length", "top_z")
        }
        zspec = conveyor(f"{spec.machine_id}/zone_{k}", zl, width, **{"top_z": top, **params})
        zspec.pose = Pose(centre.x, centre.y, spec.pose.z, spec.pose.yaw)
        zones.append(build_belt(stage, zspec, f"{path}/zone_{k}", cfg))
        zspec.params["top_z"] = top
        eyes.append(PhotoEye(_eye(zspec, zl, eye_margin)))
        areas.append(Zone(zone(f"{spec.machine_id}/area_{k}", zspec.pose, zl, width + 0.2)))
    return Buffer(spec, zones, eyes, areas, [0.0] * n)


def _eye(zspec: MachineSpec, zl: float, margin: float) -> MachineSpec:
    from isaac_cells.layout.machines import photo_eye

    return photo_eye(f"{zspec.machine_id}/eye", zspec, at=(zl - margin) / zl)
