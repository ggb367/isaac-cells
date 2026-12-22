"""Kinematic chain: forward kinematics and the multi-start reach test (no GPU)."""

import numpy as np

from isaac_cells.robots.chain import Chain, ChainJoint


def _offset(x: float = 0.0, z: float = 0.0) -> np.ndarray:
    t = np.eye(4)
    t[0, 3], t[2, 3] = x, z
    return t


def _arm() -> Chain:
    """Yaw at the base, then two pitch joints with 1 m links along x."""
    y, z = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    return Chain(
        np.eye(4),
        [ChainJoint(_offset(), z), ChainJoint(_offset(), y), ChainJoint(_offset(1.0), y)],
        _offset(1.0),
    )


def test_fk_of_a_straight_and_a_bent_arm():
    arm = _arm()
    assert np.allclose(arm.fk([0, 0, 0])[:3, 3], [2, 0, 0])
    assert np.allclose(arm.fk([np.pi / 2, 0, 0])[:3, 3], [0, 2, 0])
    assert np.allclose(arm.fk([0, 0, -np.pi / 2])[:3, 3], [1, 0, 1])  # elbow up: +z for a negative pitch


def test_reach_inside_and_outside_the_workspace_and_limits():
    arm = _arm()
    lo, hi, seeds = [-np.pi] * 3, [np.pi] * 3, [[0, 0, 0], [0.5, -0.5, 1.0]]
    r = arm.reach([1.0, 1.0, 0.5], None, lo, hi, seeds)
    assert r.q is not None and np.allclose(arm.fk(r.q)[:3, 3], [1.0, 1.0, 0.5], atol=0.005)
    assert arm.reach([2.5, 0.0, 0.0], None, lo, hi, seeds).q is None  # beyond 2 m
    locked = [0.0, -np.pi, -np.pi], [0.0, np.pi, np.pi]  # base locked at 0: nothing off the x-z plane
    assert arm.reach([1.0, 1.0, 0.5], None, *locked, seeds).q is None
