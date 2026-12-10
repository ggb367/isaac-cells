"""How belts look. Purely visual: colliders and surface drives are always the procedural boxes.

Chosen by name from ``BELT_VISUALS`` through ``SimConfig.belt_visual``:

- ``box`` (default): the collider boxes themselves are what you see. Nothing to load, fastest.
- ``track``: Isaac Sim conveyor pieces (``SimConfig.belt_track_asset``, by default the straight
  ``ConveyorBelt_A06``) tiled along the belt and stretched to its exact length and width. The piece is
  sunk so its belt surface sits at the belt's top; the ground hides the legs below the floor. Faces wholly
  more than ``SimConfig.belt_track_post_cut`` above the belt (the frame's upright posts, which arms would
  pass through) are hidden as mesh holes. The pieces' own colliders are switched off and the collider
  boxes are hidden.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

from isaac_cells.registry import Registry

from ..assets import resolve
from ..config import SimConfig

BeltVisual = Callable[[Usd.Stage, str, float, float, float, list[Usd.Prim], SimConfig], None]
"""(stage, body path, length, width, belt top in the body frame, collider prims, config)."""

BELT_VISUALS: Registry[BeltVisual] = Registry("belt visual")


def box_visual(
    stage: Usd.Stage,
    path: str,
    length: float,
    width: float,
    top: float,
    colliders: list[Usd.Prim],
    cfg: SimConfig,
) -> None:
    """The collider boxes are the visual: nothing to add."""


@cache
def _piece_bounds(url: str, belt: str) -> tuple[float, float, float, float]:
    """(x start, length, width, belt top z) of a track piece's ``belt`` surface, in the piece frame."""
    stage = Usd.Stage.Open(url)
    if stage is None:
        raise FileNotFoundError(f"conveyor piece not found: {url}")
    root = stage.GetDefaultPrim()
    surface = root.GetChild(belt)
    if not surface.IsValid():
        raise ValueError(f"{url} has no '{belt}' prim under {root.GetPath()}")
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeRelativeBound(surface, root)
    lo, hi = box.ComputeAlignedRange().GetMin(), box.ComputeAlignedRange().GetMax()
    return float(lo[0]), float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2])


@cache
def _post_holes(url: str, belt: str, cut: float) -> dict[str, tuple[int, ...]]:
    """Per mesh (path relative to the piece root): faces whose vertices all lie ``cut`` above the belt."""
    stage = Usd.Stage.Open(url)
    root = stage.GetDefaultPrim()
    top = _piece_bounds(url, belt)[3] + cut
    to_root = np.array(
        UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    )
    holes: dict[str, tuple[int, ...]] = {}
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts, counts = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get()
        if not pts or not counts:
            continue
        local = (
            np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) @ to_root
        )
        z = (np.c_[np.asarray(pts, float), np.ones(len(pts))] @ local)[:, 2]
        counts_a = np.asarray(counts)
        face = np.repeat(np.arange(len(counts_a)), counts_a)
        low = np.zeros(len(counts_a), bool)
        np.logical_or.at(low, face, z[np.asarray(mesh.GetFaceVertexIndicesAttr().Get())] <= top)
        if (~low).any():
            holes[str(prim.GetPath().MakeRelativePath(root.GetPath()))] = tuple(np.nonzero(~low)[0].tolist())
    return holes


def _no_physics(prim: Usd.Prim) -> None:
    """Switch off every collider a referenced piece brings, so only the procedural boxes collide."""
    for p in Usd.PrimRange(prim):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)


def track_visual(
    stage: Usd.Stage,
    path: str,
    length: float,
    width: float,
    top: float,
    colliders: list[Usd.Prim],
    cfg: SimConfig,
) -> None:
    """Tile conveyor pieces along x (flow direction), centred on the body, belt surface at ``top``."""
    url = resolve(cfg.belt_track_asset)
    x0, piece_len, piece_width, piece_top = _piece_bounds(url, cfg.belt_track_surface)
    n = max(1 if length < 1.0 else 2, round(length / piece_len))  # two or more: legs at both ends
    step = length / n
    for k in range(n):
        prim = UsdGeom.Xform.Define(stage, f"{path}/track/piece_{k:02d}").GetPrim()
        prim.GetReferences().AddReference(url)
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        sx = step / piece_len
        z = top - piece_top
        if (
            k == 0 and n > 1
        ):  # turned round, so the belt stands on legs at both ends (a piece has them at one)
            xf.AddTranslateOp().Set(Gf.Vec3d(-length / 2 + step + x0 * sx, 0.0, z))
            xf.AddRotateZOp().Set(180.0)
        else:
            xf.AddTranslateOp().Set(Gf.Vec3d(-length / 2 + k * step - x0 * sx, 0.0, z))
        xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(sx, width / piece_width, 1.0))
        _no_physics(prim)
        if cfg.belt_track_post_cut is not None:
            for rel, faces in _post_holes(url, cfg.belt_track_surface, cfg.belt_track_post_cut).items():
                UsdGeom.Mesh(prim.GetPrimAtPath(rel)).GetHoleIndicesAttr().Set(Vt.IntArray(list(faces)))
    for c in colliders:
        UsdGeom.Imageable(c).MakeInvisible()


BELT_VISUALS.add("box", box_visual)
BELT_VISUALS.add("track", track_visual)

__all__ = ["BELT_VISUALS", "BeltVisual", "box_visual", "track_visual"]
