"""Stage setup and small USD helpers shared by the machine and item builders."""

from __future__ import annotations

import math
from typing import cast

import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

from isaac_cells.layout.geometry import Pose

from .app import get_app
from .config import SimConfig

WORLD = "/World"
LAYOUT_ROOT = "/World/Layout"
MATERIALS_ROOT = "/World/PhysicsMaterials"


def new_stage(cfg: SimConfig) -> Usd.Stage:
    """A fresh stage in metres, z up, with a physics scene at ``cfg.physics_dt`` and a ground plane."""
    omni.timeline.get_timeline_interface().stop()
    ctx = omni.usd.get_context()
    ctx.new_stage()
    get_app().update()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, WORLD).GetPrim())
    UsdGeom.Xform.Define(stage, LAYOUT_ROOT)
    scene = UsdPhysics.Scene.Define(stage, f"{WORLD}/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateEnableGPUDynamicsAttr(cfg.gpu_dynamics)
    SimulationManager.setup_simulation(dt=cfg.physics_dt)
    if cfg.ground:
        ground = UsdGeom.Plane.Define(stage, f"{WORLD}/Ground")
        ground.CreateAxisAttr(UsdGeom.Tokens.z)
        ground.CreateWidthAttr(2000.0)
        ground.CreateLengthAttr(2000.0)
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    return stage


def play() -> None:
    """Start the timeline and initialise physics, so tensor views can be created."""
    omni.timeline.get_timeline_interface().play()
    get_app().update()


def set_pose(
    prim: Usd.Prim, pose: Pose, z: float | None = None, scale: tuple[float, float, float] | None = None
) -> None:
    """Author translate, yaw (orient) and optional scale ops on a prim, replacing any it has."""
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(pose.x, pose.y, pose.z if z is None else z))
    half = pose.yaw / 2
    x.AddOrientOp().Set(Gf.Quatf(math.cos(half), 0.0, 0.0, math.sin(half)))
    if scale is not None:
        x.AddScaleOp().Set(Gf.Vec3f(*scale))


def physics_material(
    stage: Usd.Stage, name: str, friction: tuple[float, float], restitution: float = 0.0
) -> UsdShade.Material:
    """A shared physics material (created once per name)."""
    path = f"{MATERIALS_ROOT}/{name}"
    prim = stage.GetPrimAtPath(path)
    if prim:
        return UsdShade.Material(prim)
    material = cast(UsdShade.Material, UsdShade.Material.Define(stage, path))
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(friction[0])
    api.CreateDynamicFrictionAttr(friction[1])
    api.CreateRestitutionAttr(restitution)
    return material


def bind_physics_material(prim: Usd.Prim, material: UsdShade.Material) -> None:
    """Bind a physics material to a collider prim."""
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def kinematic_body(stage: Usd.Stage, path: str, pose: Pose, z: float) -> Usd.Prim:
    """An unscaled kinematic rigid body; colliders go in children so surface velocity stays in metres."""
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    set_pose(prim, pose, z=z)
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
    return prim


def box_collider(
    stage: Usd.Stage,
    path: str,
    size: tuple[float, float, float],
    local: Pose | None = None,
    material: UsdShade.Material | None = None,
) -> Usd.Prim:
    """A box collider (a unit cube scaled to ``size``), optionally offset within its body."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    set_pose(cube.GetPrim(), local or Pose(), scale=size)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if material is not None:
        bind_physics_material(cube.GetPrim(), material)
    return cube.GetPrim()
