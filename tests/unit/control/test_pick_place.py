"""Base turn rules of the scripted pick-and-place."""

import numpy as np

from isaac_cells.control.followers.pick_place import TURNS


def test_turn_rules_keep_the_base_inside_its_joint_limits():
    home, lo, hi = np.pi / 2, np.pi / 2 - 1.5 * np.pi, np.pi / 2 + 1.5 * np.pi
    a = TURNS["shortest"](3 * np.pi, 3 * np.pi + 0.8, home, lo, hi)  # nearest is past hi: go the other way
    assert lo <= a <= hi and np.isclose(np.cos(a), np.cos(0.8 + np.pi))
    assert np.isclose(TURNS["shortest"](0.0, 0.3, home, lo, hi), 0.3)
    assert abs(TURNS["via_home"](0.0, -np.pi / 2 - 0.1, home, -np.inf, np.inf) - home) <= np.pi


def test_approach_moves_in_joint_space_inside_the_limits_then_hands_over():
    from types import SimpleNamespace

    from isaac_cells.control.followers.pick_place import APPROACH, ScriptedPickPlace, _Arm

    q_sol = np.array([0.5, -1.0, -1.5, 0.0, 0.0, 0.0])  # the other elbow branch: past q0's side of zero

    class Chain:
        def reach(self, position, z_axis, lower, upper, seeds, **kw):
            return SimpleNamespace(q=q_sol)

    f = ScriptedPickPlace(reach_chains={"r": (Chain(), 0)})
    arm = _Arm(q_home=np.zeros(6), phase=APPROACH)
    lo, hi = np.array([-3, -3, -2.6, -3, -3, -3.0]), np.array([3, 3, 0.35, 3, 3, 3.0])
    o = {"q": np.zeros(6), "q_lower": lo, "q_upper": hi, "qd_max": np.full(6, 2.0)}
    goal, tool = np.array([1.0, 0.0, 1.0]), np.zeros(3)
    cmd = f._joint_move("r", arm, o, goal, tool, 0.0, 0.1)
    assert cmd is not None and np.all(cmd >= lo) and np.all(cmd <= hi)
    step = cmd - o["q"]
    assert np.allclose(step / np.linalg.norm(step), q_sol / np.linalg.norm(q_sol))  # a line in joint space
    assert np.isclose(np.max(np.abs(step) / 2.0), 0.1 * f.joint_speed_frac)  # slowest joint at its limit
    assert f._joint_move("r", arm, o, goal, goal + 0.01, 0.1, 0.1) is None and arm.joint_done


def test_a_tool_that_cannot_point_straight_down_tilts_and_keeps_that_orientation():
    from types import SimpleNamespace

    from isaac_cells.control.followers.pick_place import APPROACH, ScriptedPickPlace, _Arm

    class Chain:  # only a tilted tool reaches (a locked wrist)
        def reach(self, position, z_axis, lower, upper, seeds, axis_tol=0.0, **kw):
            return SimpleNamespace(q=np.full(6, 0.3) if axis_tol > 0.01 else None)

    f = ScriptedPickPlace(reach_chains={"r": (Chain(), 0)})
    arm = _Arm(q_home=np.zeros(6), phase=APPROACH, base=np.zeros(3), home_angle=0.0)
    arm.orientation, arm.target = (1.0, 0.0, 0.0, 0.0), np.array([1.0, 0.0, 1.0])
    tilt = (0.98, 0.0, 0.2, 0.0)
    o = {"q": np.zeros(6), "q_lower": -np.ones(6), "q_upper": np.ones(6), "tool_orientation": tilt}
    goal = np.array([1.0, 0.0, 1.0])
    assert f._joint_move("r", arm, o, goal, np.zeros(3), 0.0, 0.1) is not None and arm.tilted
    assert f._joint_move("r", arm, {**o, "q": np.full(6, 0.3)}, goal, goal, 0.2, 0.1) is None
    assert arm.hold == tilt and np.allclose(f._orientation(arm), tilt)


def test_joint_goal_skips_solutions_that_drop_the_elbow_below_the_wall_top():
    from types import SimpleNamespace

    from isaac_cells.control.followers.pick_place import ScriptedPickPlace

    class Chain:  # the seed is the solution; frame heights: elbow at q[2]
        def reach(self, position, z_axis, lower, upper, seeds, **kw):
            return SimpleNamespace(q=np.asarray(seeds[0], float))

        def frames(self, q):
            f = np.eye(4)
            f[2, 3] = q[2]
            return [np.eye(4), np.eye(4), f, f, f, f, f]

    near_low, far_high = np.array([0.1, 0, 1.3, 0, 0, 0]), np.array([2.0, 0, 2.4, 0, 0, 0])
    args = (Chain(), 0, np.zeros(3), np.array([0, 0, -1.0]), 0.01, -np.full(6, 9), np.full(6, 9))
    pick = ScriptedPickPlace._solve(*args, [near_low, far_high], np.zeros(6), np.ones(6), 1.55)
    assert pick is not None and np.allclose(pick, far_high)  # the nearer one puts the elbow into the bin
    pick = ScriptedPickPlace._solve(*args, [near_low, far_high], np.zeros(6), np.ones(6), -np.inf)
    assert pick is not None and np.allclose(pick, near_low)  # no wall: the quickest
