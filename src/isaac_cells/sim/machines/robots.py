"""Robots in the simulator.

Load a ``RobotSpec`` (USD or URDF) onto a mount, read joint state, and command joints, the end effector
(through a swappable IK backend) and the gripper.

Layout: ``<machine prim>`` sits at the machine pose; ``mount`` is a static pedestal of ``mount_height``;
``robot`` (the referenced asset) sits on top of it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, cast

import numpy as np
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from isaac_cells.layout.geometry import Pose
from isaac_cells.layout.spec import MachineSpec
from isaac_cells.robots import ROBOTS, KinematicState, RobotSpec
from isaac_cells.robots.ik import IKBackend, make_ik, shift_jacobian
from isaac_cells.spatial import Transform

from ..assets import resolve
from ..config import SimConfig
from ..stage import box_collider, set_pose
from .grippers import GRIPPERS, Gripper


def import_urdf(model: RobotSpec, cfg: SimConfig) -> str:
    """Convert a URDF robot to USD once; later calls reuse the cache (keyed by URDF text and options)."""
    from isaacsim.core.experimental.utils.app import enable_extension

    enable_extension("isaacsim.asset.importer.urdf")
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    urdf = Path(model.asset)
    key = hashlib.sha256(urdf.read_bytes() + repr(sorted(model.urdf.items())).encode()).hexdigest()[:12]
    out = Path(cfg.robot_cache_dir).expanduser() / f"{model.name}-{key}"
    done = out / "usd_path.txt"
    if done.exists():
        return done.read_text().strip()
    out.mkdir(parents=True, exist_ok=True)
    usd = URDFImporter().import_urdf(URDFImporterConfig(urdf_path=str(urdf), usd_path=str(out), **model.urdf))
    done.write_text(usd)
    return usd


def _find_link(root: Usd.Prim, name: str) -> Usd.Prim:
    for prim in Usd.PrimRange(root):
        if prim.GetName() == name and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return prim
    raise KeyError(f"no rigid link named {name!r} under {root.GetPath()}")


def _relative(child: Usd.Prim, parent: Usd.Prim) -> Transform:
    """``child``'s frame in ``parent``'s frame, scale removed."""
    result = cast(tuple[Gf.Matrix4d, bool], UsdGeom.XformCache().ComputeRelativeTransform(child, parent))
    matrix = result[0]
    rot = matrix.RemoveScaleShear().ExtractRotationQuat()
    pos = cast(Gf.Vec3d, matrix.ExtractTranslation())
    return Transform.of((pos[0], pos[1], pos[2]), (rot.GetReal(), *rot.GetImaginary()))


def _fix_articulation_root(robot: Usd.Prim) -> None:
    """Make a world-anchored base a fixed-base articulation.

    URDF imports put ``ArticulationRootAPI`` on the base link and anchor it with a separate fixed joint to the
    world; PhysX then simulates a floating base held by a joint, which sags. Moving the root API to the robot
    prim (an ancestor) makes PhysX use the fixed joint as the articulation's base.
    """
    stage = robot.GetStage()
    for prim in Usd.PrimRange(robot):
        if not prim.IsA(UsdPhysics.FixedJoint):
            continue
        joint = UsdPhysics.FixedJoint(prim)
        body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        anchored = not body0 or not stage.GetPrimAtPath(body0[0]).HasAPI(UsdPhysics.RigidBodyAPI)
        base = stage.GetPrimAtPath(body1[0]) if body1 else None
        if anchored and base and base.HasAPI(UsdPhysics.ArticulationRootAPI):
            base.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            UsdPhysics.ArticulationRootAPI.Apply(robot)
            return


@dataclass
class Robot:
    """One robot machine. Joint vectors cover ``model.arm_joints`` in that order."""

    spec: MachineSpec
    model: RobotSpec
    path: str
    link_path: str
    tool_in_link: Transform
    ik: IKBackend
    gripper: Gripper | None = None
    ee_target: Transform | None = None
    mode: Literal["position", "velocity"] = "position"
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    _art: Articulation | None = field(default=None, repr=False)
    _link: RigidPrim | None = field(default=None, repr=False)
    _arm: np.ndarray = field(default_factory=lambda: np.zeros(0, int), repr=False)
    _jac_row: int = 0
    _link_cache: Transform | None = field(default=None, repr=False)
    _limits: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    _jac_cols: np.ndarray = field(default_factory=lambda: np.zeros(0, int), repr=False)
    fault_lower: np.ndarray | None = None
    fault_upper: np.ndarray | None = None
    frozen: bool = False
    _max_vel: np.ndarray | None = field(default=None, repr=False)
    _vel_scale: np.ndarray | None = field(default=None, repr=False)

    @property
    def robot_path(self) -> str:
        """Path of the referenced robot asset."""
        return f"{self.path}/robot"

    @property
    def articulation(self) -> Articulation:
        """The physics view (exists after ``start``)."""
        if self._art is None:
            raise RuntimeError(f"robot {self.spec.machine_id}: start() must run after play()")
        return self._art

    def start(self) -> None:
        """Create physics views, apply drive overrides and put the arm at home. Call after play."""
        art = self._art = Articulation(self.robot_path)
        self._link = RigidPrim(self.link_path)
        names = art.dof_names
        self._arm = np.array([names.index(j) for j in self.model.arm_joints])
        link_index = art.link_names.index(self.model.tool_link)
        fixed = art.jacobian_matrix_shape[0] == art.num_links - 1
        self._jac_row = link_index - 1 if fixed else link_index
        self._jac_cols = self._arm if fixed else self._arm + 6
        if self.model.drive:
            art.set_dof_gains(
                self.model.drive.get("stiffness"), self.model.drive.get("damping"), dof_indices=self._arm
            )
        home = np.array(self.model.home)
        art.set_dof_positions(home[None], dof_indices=self._arm)
        art.set_dof_position_targets(home[None], dof_indices=self._arm)
        art.set_dof_velocities(np.zeros((1, len(home))), dof_indices=self._arm)
        if self.gripper is not None:
            self.gripper.start(self)

    # state
    def joint_positions(self) -> np.ndarray:
        """Arm joint positions (rad or m)."""
        return self.articulation.get_dof_positions(dof_indices=self._arm).numpy()[0]

    def joint_velocities(self) -> np.ndarray:
        """Arm joint velocities."""
        return self.articulation.get_dof_velocities(dof_indices=self._arm).numpy()[0]

    def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper arm joint limits."""
        if self._limits is None:  # static: read once
            lo, hi = self.articulation.get_dof_limits(dof_indices=self._arm)
            self._limits = (lo.numpy()[0].copy(), hi.numpy()[0].copy())
        return self._limits

    def link_pose(self) -> Transform:
        """Pose of the tool link in the layout frame."""
        assert self._link is not None
        if self._link_cache is None:
            pos, quat = self._link.get_world_poses()
            self._link_cache = Transform.of(pos.numpy()[0] - self.origin, quat.numpy()[0])
        return self._link_cache

    def invalidate(self) -> None:
        """Forget the cached link pose (after a physics step)."""
        self._link_cache = None

    def tool_pose(self) -> Transform:
        """Pose of the tool frame (``tool_frame`` plus ``tool_offset``) in the layout frame."""
        return self.link_pose() @ self.tool_in_link

    def effective_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Joint limits narrowed by active faults."""
        lo, hi = self.joint_limits()
        if self.fault_lower is not None:
            lo = np.fmax(lo, self.fault_lower)
        if self.fault_upper is not None:
            hi = np.fmin(hi, self.fault_upper)
        return lo, np.maximum(hi, lo)

    def max_velocities(self) -> np.ndarray:
        """Arm joint speed limits, a fault's velocity scale included."""
        if self._max_vel is None:
            self._max_vel = self.articulation.get_dof_max_velocities(dof_indices=self._arm).numpy()[0].copy()
        return self._max_vel if self._vel_scale is None else self._max_vel * self._vel_scale

    def _clip(self, q: np.ndarray) -> np.ndarray:
        if self.fault_lower is None and self.fault_upper is None:
            return q
        lo, hi = self.effective_limits()
        return np.clip(q, lo, hi)

    def set_fault(
        self,
        lower: np.ndarray | None,
        upper: np.ndarray | None,
        velocity_scale: float | Sequence[float] | None,
        frozen: bool,
    ) -> None:
        """Apply fault effects: position limits (NaN = none), velocity scales (one or per joint), a lockout.

        Limits clip every joint target and bound the IK; the velocity scale changes the joints' physical
        maximum velocities; a lockout holds the arm where it is and ignores commands.
        """
        self.fault_lower, self.fault_upper = lower, upper
        arm = self._arm
        if self._max_vel is None:
            self._max_vel = self.articulation.get_dof_max_velocities(dof_indices=arm).numpy()[0].copy()
        scale = np.maximum(np.asarray(1.0 if velocity_scale is None else velocity_scale, float), 1e-6)
        max_vel = self._max_vel
        assert max_vel is not None
        self.articulation.set_dof_max_velocities((max_vel * scale)[None], dof_indices=arm)
        self._vel_scale = np.broadcast_to(scale, max_vel.shape).copy()
        self.frozen = frozen
        if frozen:
            self.ee_target = None
            self._set_mode("position")
            hold = self.joint_positions()
            self.articulation.set_dof_position_targets(hold[None], dof_indices=arm)
        elif lower is not None or upper is not None:
            q = self.articulation.get_dof_position_targets(dof_indices=arm).numpy()[0]
            self.articulation.set_dof_position_targets(self._clip(q)[None], dof_indices=arm)

    def kinematic_state(self) -> KinematicState:
        """Joint state, limits, tool pose and the tool Jacobian, for IK backends."""
        link = self.link_pose()
        tool = link @ self.tool_in_link
        jac = self.articulation.get_jacobian_matrices().numpy()[0][self._jac_row][:, self._jac_cols]
        lo, hi = self.effective_limits()
        rest = np.asarray(self.model.home, float)
        jac = shift_jacobian(jac, tool.p - link.p)
        return KinematicState(self.joint_positions(), lo, hi, tool, jac, rest)

    # commands
    def _set_mode(self, mode: Literal["position", "velocity"]) -> None:
        if mode != self.mode:
            self.articulation.switch_dof_control_mode(mode, dof_indices=self._arm)
            self.mode = mode

    def set_joint_positions(self, q: np.ndarray) -> None:
        """Arm joint position targets (clipped to fault limits); cancels any end-effector target."""
        if self.frozen:
            return
        self.ee_target = None
        self._set_mode("position")
        q = self._clip(np.asarray(q, float))
        self.articulation.set_dof_position_targets(q[None], dof_indices=self._arm)

    def set_joint_velocities(self, qd: np.ndarray) -> None:
        """Arm joint velocity targets (switches the arm drives to velocity control).

        A joint at a fault limit gets no velocity past it.
        """
        if self.frozen:
            return
        self.ee_target = None
        qd = np.asarray(qd, float).copy()
        if self.fault_lower is not None or self.fault_upper is not None:
            lo, hi = self.effective_limits()
            q = self.joint_positions()
            qd[(q <= lo + 1e-4) & (qd < 0)] = 0.0
            qd[(q >= hi - 1e-4) & (qd > 0)] = 0.0
        self._set_mode("velocity")
        self.articulation.set_dof_velocity_targets(qd[None], dof_indices=self._arm)

    def set_ee_pose(self, target: Transform) -> None:
        """Track a tool pose (layout frame); the IK backend runs on every ``update``."""
        if self.frozen:
            return
        self._set_mode("position")
        self.ee_target = target

    def set_gripper(self, close: bool) -> None:
        """Close (grip) or open the gripper; no-op for robots without one."""
        if self.gripper is not None:
            self.gripper.command(close)

    def update(self, now: float) -> None:
        """One IK step toward the end-effector target, if any."""
        if self.ee_target is not None:
            q = self._clip(self.ik(self.kinematic_state(), self.ee_target))
            self.articulation.set_dof_position_targets(q[None], dof_indices=self._arm)


def build_robot(
    stage: Usd.Stage,
    spec: MachineSpec,
    path: str,
    cfg: SimConfig,
    seed: int = 0,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Robot:
    """Reference the robot asset on a mount at the machine pose. Physics views come later, in ``start``."""
    model = ROBOTS[spec.asset]
    if "home_pan" in spec.params:  # turn the home pose about the base, e.g. to park clear of a bin
        model = replace(model, home=(model.home[0] + float(spec.params["home_pan"]), *model.home[1:]))
    mount = float(spec.params.get("mount_height", model.mount_height))
    base = UsdGeom.Xform.Define(stage, path).GetPrim()
    set_pose(base, spec.pose)
    if mount > 0:
        size = spec.footprint.length if spec.footprint else 0.5
        width = spec.footprint.width if spec.footprint else 0.5
        box_collider(stage, f"{path}/mount", (size, width, mount), local=Pose(0, 0, mount / 2))
    robot = UsdGeom.Xform.Define(stage, f"{path}/robot").GetPrim()
    set_pose(robot, Pose(0, 0, mount))
    asset = import_urdf(model, cfg) if model.is_urdf else resolve(model.asset)
    robot.GetReferences().AddReference(asset)
    variants = robot.GetVariantSets()
    if "Physics" in variants.GetNames():  # multiphysics assets and URDF imports keep physics in a variant
        variants.GetVariantSet("Physics").SetVariantSelection(cfg.robot_physics_variant)
    _fix_articulation_root(robot)
    link = _find_link(robot, model.tool_link)
    frame = link
    if "/" in model.tool_frame:
        frame = stage.GetPrimAtPath(f"{link.GetPath()}/{model.tool_frame.split('/', 1)[1]}")
        if not frame:
            raise KeyError(f"robot {model.name}: no tool frame {model.tool_frame!r}")
    tool_in_link = _relative(frame, link) @ Transform.of(model.tool_offset)
    ik_params = dict(spec.params.get("ik", {}))
    ik = make_ik(str(ik_params.pop("backend", cfg.ik_backend)), **ik_params)
    gripper = None
    if model.gripper != "none":
        gripper = GRIPPERS[model.gripper](**dict(spec.params.get("gripper", {})), seed=seed)
    return Robot(
        spec, model, path, str(link.GetPath()), tool_in_link, ik, gripper, origin=np.array(origin, float)
    )
