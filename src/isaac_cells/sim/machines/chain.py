"""Read a robot's arm as a ``Chain`` from its USD joints, for reach tests without moving the robot."""

from __future__ import annotations

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from isaac_cells.robots.chain import Chain, ChainJoint
from isaac_cells.sim.machines.robots import Robot
from isaac_cells.spatial import quat_to_matrix

_AXES = {"X": np.array([1.0, 0.0, 0.0]), "Y": np.array([0.0, 1.0, 0.0]), "Z": np.array([0.0, 0.0, 1.0])}


def _frame(pos: object, rot: object) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = quat_to_matrix([rot.GetReal(), *rot.GetImaginary()])  # type: ignore[attr-defined]
    t[:3, 3] = np.asarray(pos, float)
    return t


def _world(prim: Usd.Prim) -> np.ndarray:
    return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float).T


def read_chain(robot: Robot, stage: Usd.Stage) -> Chain:
    """The arm joints of ``robot`` in order, its base in the layout frame and its tool frame.

    Each revolute joint gives ``body0 * T(localPos0, localRot0) * R(axis, q) = body1 * T(localPos1,
    localRot1)``. Unit scale is assumed to be metres; ``check`` it against the simulated tool pose.
    """
    joints: dict[str, UsdPhysics.RevoluteJoint] = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot.robot_path)):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            joints[prim.GetName()] = UsdPhysics.RevoluteJoint(prim)
    out: list[ChainJoint] = []
    after = np.eye(4)  # body1 -> joint frame of the previous joint, inverted
    base = None
    for name in robot.model.arm_joints:
        j = joints[name]
        t0 = _frame(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
        t1 = _frame(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
        if base is None:
            parent = stage.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0])
            assert parent is not None and parent.IsValid()
            base = _world(parent)
            base[:3, 3] -= robot.origin
        out.append(ChainJoint(after @ t0, _AXES[str(j.GetAxisAttr().Get())]))
        after = np.linalg.inv(t1)
    tool = robot.tool_in_link
    t_tool = np.eye(4)
    t_tool[:3, :3] = quat_to_matrix(tool.q)
    t_tool[:3, 3] = tool.p
    assert base is not None
    return Chain(base, out, after @ t_tool)


def check(chain: Chain, robot: Robot) -> float:
    """Distance (m) between the chain's tool position at the robot's joint angles and the simulated one."""
    return float(np.linalg.norm(chain.fk(robot.joint_positions())[:3, 3] - robot.tool_pose().p))
