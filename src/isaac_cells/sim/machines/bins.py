"""Bins: a static floor and walls that hold a pile (``layout.machines.bin_``).

The floor sits ``depth`` below the belt top. The entry wall (upstream end) has an opening the feeding belt's
width (``entry_width``) at the belt top, so items leave the belt over it and fall in; the side walls rise
``wall_height`` above the belt top (above the robot mounts beside it, so nothing comes to rest on them),
and the far end wall ``end_wall_height``. Nothing moves: items leave only when robots pick them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pxr import Usd

from isaac_cells.layout.geometry import Pose
from isaac_cells.layout.spec import MachineSpec

from ..config import SimConfig
from ..stage import box_collider, physics_material

WALL = 0.05  # wall thickness (m)


@dataclass
class Bin:
    """A built bin: its spec, floor height, and how full it is (updated each item update)."""

    spec: MachineSpec
    floor_z: float
    top_z: float  # the feeding belt's top
    wall_top: float = 0.0  # top of the side and far walls
    pile_top: float = 0.0  # highest a dump heaps the pile
    n_items: int = 0
    entry_height: float = 0.0  # highest item top near the entry, above the belt top

    @property
    def capacity(self) -> int:
        """Most items it holds."""
        return int(self.spec.params.get("capacity", 150))

    def inside(self, positions: np.ndarray) -> np.ndarray:
        """Which rows of ``positions`` (layout frame) are inside the bin's walls."""
        inv = self.spec.pose.inverse()
        c, s = np.cos(inv.yaw), np.sin(inv.yaw)
        lx = c * positions[:, 0] - s * positions[:, 1] + inv.x
        ly = s * positions[:, 0] + c * positions[:, 1] + inv.y
        hl, hw = float(self.spec.params["length"]) / 2, float(self.spec.params["width"]) / 2
        return (np.abs(lx) <= hl) & (np.abs(ly) <= hw) & (positions[:, 2] >= self.floor_z - 0.05)

    def update(self, positions: np.ndarray, sizes: np.ndarray) -> None:
        """Count items inside, and the pile's height by the entry (rows: active items' centres and sizes)."""
        if len(positions) == 0:
            self.n_items, self.entry_height = 0, 0.0
            return
        mask = self.inside(positions)
        self.n_items = int(mask.sum())
        inv = self.spec.pose.inverse()
        c, s = np.cos(inv.yaw), np.sin(inv.yaw)
        lx = c * positions[:, 0] - s * positions[:, 1] + inv.x
        near = mask & (lx <= -float(self.spec.params["length"]) / 2 + 0.6)
        tops = positions[:, 2] + sizes.max(axis=1) / 2
        self.entry_height = float(tops[near].max() - self.top_z) if near.any() else 0.0

    def accepts(self, entry_clearance: float = 0.05) -> bool:
        """Whether an item from the feeding belt can drop in: not full, and the pile by the entry is low.

        A pile at the entry above the belt top would push the next item back up the belt.
        """
        return self.n_items < self.capacity and self.entry_height < -entry_clearance


def build_bin(stage: Usd.Stage, spec: MachineSpec, path: str, cfg: SimConfig) -> Bin:
    """Floor and walls as static colliders under ``path``."""
    from pxr import UsdGeom

    top = float(spec.params.get("top_z", cfg.belt_top_z))
    length, width = float(spec.params["length"]), float(spec.params["width"])
    floor = top - float(spec.params.get("depth", 0.3))
    wall_top = top + float(spec.params["wall_height"])
    material = physics_material(stage, "bin", (0.5, 0.4))
    UsdGeom.Xform.Define(stage, path)
    p = spec.pose

    def box(name: str, x: float, y: float, z0: float, z1: float, size_x: float, size_y: float) -> None:
        local = p @ Pose(x, y)
        box_collider(
            stage,
            f"{path}/{name}",
            (size_x, size_y, z1 - z0),
            Pose(local.x, local.y, (z0 + z1) / 2, local.yaw),
            material,
        )

    box("floor", 0.0, 0.0, floor - 0.05, floor, length, width)
    side = width / 2 + WALL / 2
    box("wall_left", 0.0, side, floor, wall_top, length + 2 * WALL, WALL)
    box("wall_right", 0.0, -side, floor, wall_top, length + 2 * WALL, WALL)
    end = length / 2 + WALL / 2
    fed = bool(spec.ports_of("entry"))
    if fed:  # an opening the feeding belt's width at the belt top; full walls either side of it
        opening = min(float(spec.params.get("entry_width", 0.9)), width)
        cheek = (width - opening) / 2
        box("wall_entry", -end, 0.0, floor, top, WALL, opening)
        if cheek > 0:
            for k, sgn in (("left", 1.0), ("right", -1.0)):
                box(f"wall_entry_{k}", -end, sgn * (opening + cheek) / 2, floor, wall_top, WALL, cheek)
    else:
        box("wall_entry", -end, 0.0, floor, wall_top, WALL, width)
    end_top = top + float(spec.params["end_wall_height"])  # arms reach over the sides, not the end
    box("wall_end", end, 0.0, floor, end_top, WALL, width)
    return Bin(
        spec, floor, top, wall_top=wall_top, pile_top=floor + float(spec.params.get("pile_height", 0.6))
    )
