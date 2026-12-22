"""A fixed pool of item bodies, built before play and reused.

Rigid prims are never deleted or deactivated mid-run (that invalidates the shared PhysX view every
tensor view depends on), and bodies are never disabled. An idle item is parked far from the layout on
the ground; spawning teleports it, despawning parks it again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from isaacsim.core.experimental.prims import RigidPrim
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

from isaac_cells.items.catalog import CATALOG
from isaac_cells.items.spec import ItemSpec
from isaac_cells.layout.geometry import Pose

from ..assets import resolve
from ..config import SimConfig
from ..stage import WORLD, box_collider, physics_material, set_pose


@dataclass
class ItemRecord:
    """What occupies an active slot."""

    item_id: int
    spec: ItemSpec
    source: str
    spawned_at: float


MATERIAL_COLORS = {
    "cardboard": (0.62, 0.45, 0.28),
    "kraft": (0.76, 0.6, 0.4),
    "polyethylene": (0.85, 0.85, 0.9),
}


class ItemPool:
    """``cfg.item_pool_size`` bodies per catalog variant, addressed by slot index.

    Poses in and out are in the layout frame: world pose minus ``origin`` (the layout copy's offset).
    """

    def __init__(
        self,
        stage: Usd.Stage,
        variants: list[str],
        cfg: SimConfig,
        root: str = WORLD,
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.cfg = cfg
        self.origin = np.array(origin, float)
        self.paths: list[str] = []
        self.slot_variant: list[str] = []
        self.half_height: list[float] = []
        self.size_m: list[tuple[float, float, float]] = []
        self.records: list[ItemRecord | None] = []
        self._next_id = 0
        self._view: RigidPrim | None = None
        self._cache: tuple[np.ndarray, np.ndarray] | None = None
        for v_index, name in enumerate(variants):
            variant = CATALOG[name]
            material = physics_material(stage, f"item_{name}", variant.friction)
            for k in range(cfg.item_pool_size):
                path = f"{root}/Items/{name}/item_{k:03d}"
                prim = self._build_slot(stage, path, name, material)
                self.paths.append(path)
                self.slot_variant.append(name)
                self.half_height.append(variant.size_m[2] / 2)
                self.size_m.append(variant.size_m)
                self.records.append(None)
                set_pose(prim, self._park_pose(v_index, k, variant.size_m[2] / 2))
        self._variant_index = {n: i for i, n in enumerate(variants)}
        self.max_half_length = max(max(CATALOG[n].size_m[:2]) / 2 for n in variants)

    def _build_slot(self, stage: Usd.Stage, path: str, name: str, material: UsdShade.Material) -> Usd.Prim:
        variant = CATALOG[name]
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(sum(variant.mass_kg) / 2)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateMaxDepenetrationVelocityAttr(
            self.cfg.item_max_depenetration
        )
        collider = box_collider(stage, f"{path}/collider", variant.size_m, material=material)
        UsdGeom.Imageable(collider).CreatePurposeAttr(
            UsdGeom.Tokens.guide if variant.mesh and self.cfg.item_visuals else UsdGeom.Tokens.default_
        )
        if not variant.mesh:  # a plain box shows its material's colour
            rgb = MATERIAL_COLORS.get(variant.material or "", MATERIAL_COLORS["cardboard"])
            UsdGeom.Gprim(collider).CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
        if variant.mesh and self.cfg.item_visuals and variant.mesh_size:
            visual = UsdGeom.Xform.Define(stage, f"{path}/visual").GetPrim()
            # mesh units -> metres, then stretched to the collider size
            (sx, sy, sz), (mx, my, mz) = variant.size_m, variant.mesh_size
            scale = (sx / mx, sy / my, sz / mz)
            set_pose(visual, Pose(), z=-variant.size_m[2] / 2, scale=scale)  # mesh origin is its bottom face
            stage.DefinePrim(f"{path}/visual/asset", "Xform").GetReferences().AddReference(
                resolve(variant.mesh)
            )
        return prim

    def _park_pose(self, variant_index: int, k: int, half_height: float) -> Pose:
        ox, oy = self.cfg.item_park_origin
        s = self.cfg.item_park_spacing
        return Pose(ox + k * s, oy + variant_index * s, half_height)

    def start(self) -> None:
        """Create the batched physics view; call after the timeline plays."""
        self._view = RigidPrim(self.paths)

    @property
    def view(self) -> RigidPrim:
        """The batched rigid-body view over every slot."""
        if self._view is None:
            raise RuntimeError("ItemPool.start() must run after play()")
        return self._view

    def invalidate(self) -> None:
        """Forget cached poses (after a physics step or a teleport)."""
        self._cache = None

    def positions(self) -> np.ndarray:
        """Positions of every slot in the layout frame, shape (N, 3)."""
        return self.poses()[0]

    def poses(self) -> tuple[np.ndarray, np.ndarray]:
        """Positions (N, 3, layout frame) and orientations (N, 4, wxyz) of every slot; cached per step."""
        if self._cache is None:
            pos, quat = self.view.get_world_poses()
            self._cache = (pos.numpy() - self.origin, quat.numpy())
        return self._cache

    def wake(self, slot: int, linear: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        """Set a slot's velocity, which also wakes a sleeping body (a released item would hang otherwise)."""
        self.view.set_velocities([list(linear)], [[0.0, 0.0, 0.0]], indices=[slot])

    def wake_all(self, slots: list[int]) -> None:
        """Wake several slots at rest (zero velocity); items asleep on a belt ignore a restarted surface."""
        if slots:
            n = len(slots)
            self.view.set_velocities([[0.0, 0.0, 0.0]] * n, [[0.0, 0.0, 0.0]] * n, indices=slots)

    def active(self) -> list[int]:
        """Slots holding an item."""
        return [i for i, r in enumerate(self.records) if r is not None]

    def spawn(
        self, spec: ItemSpec, pose: Pose, source: str, now: float, tilt: float = 0.0
    ) -> ItemRecord | None:
        """Place an item of ``spec.variant`` at ``pose`` (centre, yaw); None if no slot of it is free.

        ``tilt`` tips it about its own x axis (rad), for items dropped onto a pile.
        """
        slot = next(
            (
                i
                for i, (v, r) in enumerate(zip(self.slot_variant, self.records, strict=True))
                if v == spec.variant and r is None
            ),
            None,
        )
        if slot is None:
            return None
        self._teleport(slot, pose, tilt)
        self.view.set_masses([spec.mass_kg], indices=[slot])
        record = ItemRecord(self._next_id, spec, source, now)
        self._next_id += 1
        self.records[slot] = record
        return record

    def despawn(self, slot: int) -> ItemRecord | None:
        """Park the item in ``slot`` and free the slot."""
        record = self.records[slot]
        self.records[slot] = None
        name = self.slot_variant[slot]
        k = int(self.paths[slot].rsplit("_", 1)[1])
        self._teleport(slot, self._park_pose(self._variant_index[name], k, self.half_height[slot]))
        return record

    def _teleport(self, slot: int, pose: Pose, tilt: float = 0.0) -> None:
        self._cache = None
        cy, sy, ct, st = (
            math.cos(pose.yaw / 2),
            math.sin(pose.yaw / 2),
            math.cos(tilt / 2),
            math.sin(tilt / 2),
        )
        quat = [cy * ct, cy * st, sy * st, sy * ct]  # yaw about z, then tilt about the item's x (w, x, y, z)
        self.view.set_world_poses(
            [list(np.array([pose.x, pose.y, pose.z]) + self.origin)], [quat], indices=[slot]
        )
        self.view.set_velocities([[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]], indices=[slot])
