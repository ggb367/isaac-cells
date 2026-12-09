"""Robot specs, the catalog, 3D transforms and the default IK backend, without the simulator."""

import math

import numpy as np
import pytest

from isaac_cells.layout.geometry import Pose
from isaac_cells.robots import ROBOTS, DampedLeastSquares, KinematicState, RobotSpec, load_robots
from isaac_cells.robots.ik import shift_jacobian
from isaac_cells.spatial import Transform, quat_from_axis_angle, rotation_error


def test_transform_compose_inverse_and_layout_pose():
    a = Transform.of((1, 2, 3), quat_from_axis_angle((1, 1, 0), 0.7))
    b = Transform.of((-0.5, 0.2, 0.1), quat_from_axis_angle((0, 0, 1), -1.2))
    assert (a @ a.inverse()).close_to(Transform())
    assert np.allclose((a @ b).apply((0.3, 0, 0)), a.apply(b.apply((0.3, 0, 0))))
    t = Transform.from_pose(Pose(1, 0, 0.5, math.pi / 2))
    assert np.allclose(t.apply((1, 0, 0)), (1, 1, 0.5))
    assert np.allclose(rotation_error(quat_from_axis_angle((0, 0, 1), 0.3), Transform().q), (0, 0, 0.3))


def _planar(q, lengths=(0.5, 0.4, 0.3)):
    """Tool pose of a planar arm rotating about z, and its Jacobian."""
    angles = np.cumsum(q)
    pts = np.cumsum(
        [[li * math.cos(a), li * math.sin(a), 0] for li, a in zip(lengths, angles, strict=True)], axis=0
    )
    tip = pts[-1]
    joints = np.vstack([[0, 0, 0], pts[:-1]])
    jac = np.zeros((6, len(q)))
    for i, j in enumerate(joints):
        jac[:3, i] = np.cross((0, 0, 1), tip - j)
        jac[5, i] = 1.0
    return Transform.of(tip, quat_from_axis_angle((0, 0, 1), angles[-1])), jac


def test_damped_least_squares_converges_and_respects_limits():
    ik = DampedLeastSquares()
    target, _ = _planar(np.array([0.4, 0.6, -0.5]))
    q = np.zeros(3)
    lo, hi = -np.full(3, 2.0), np.full(3, 2.0)
    for _ in range(200):
        tool, jac = _planar(q)
        q = ik(KinematicState(q, lo, hi, tool, jac), target)
    tool, _ = _planar(q)
    assert np.linalg.norm(tool.p - target.p) < 1e-4
    assert np.linalg.norm(rotation_error(target.q, tool.q)) < 1e-4
    q = ik(KinematicState(np.full(3, 1.95), lo, hi, *_planar(np.full(3, 1.95))), Transform.of((5, 5, 0)))
    assert np.all(q <= hi)


def test_shift_jacobian_matches_finite_difference():
    q = np.array([0.3, -0.2, 0.5])
    tool, jac = _planar(q, (0.5, 0.4, 0.0))  # last link of zero length: the "link origin"
    offset = tool.apply((0.3, 0, 0)) - tool.p
    shifted = shift_jacobian(jac, offset)
    exact = _planar(q, (0.5, 0.4, 0.3))[1]
    assert np.allclose(shifted, exact)


def test_catalog_and_yaml_registration(tmp_path):
    for name in ("ur20", "ur10e", "franka"):
        spec = ROBOTS[name]
        assert RobotSpec.from_dict(spec.to_dict()) == spec
    (tmp_path / "arm.urdf").write_text("<robot name='arm'/>")
    (tmp_path / "robots.yaml").write_text(
        "robots:\n  - {name: yaml_arm, asset: arm.urdf, arm_joints: [j1], home: [0.0],"
        " tool_frame: link1, reach: 0.5, gripper: none}\n"
    )
    assert load_robots(tmp_path / "robots.yaml", replace=True) == ["yaml_arm"]
    assert ROBOTS["yaml_arm"].asset == str(tmp_path / "arm.urdf")
    assert ROBOTS["yaml_arm"].is_urdf
    with pytest.raises(ValueError, match="home"):
        RobotSpec("bad", "x.usd", ("a", "b"), (0.0,), "l", reach=1.0)
