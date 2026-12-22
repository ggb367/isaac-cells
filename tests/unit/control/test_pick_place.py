"""Base turn rules of the scripted pick-and-place."""

import numpy as np

from isaac_cells.control.followers.pick_place import TURNS


def test_turn_rules_keep_the_base_inside_its_joint_limits():
    home, lo, hi = np.pi / 2, np.pi / 2 - 1.5 * np.pi, np.pi / 2 + 1.5 * np.pi
    a = TURNS["shortest"](3 * np.pi, 3 * np.pi + 0.8, home, lo, hi)  # nearest is past hi: go the other way
    assert lo <= a <= hi and np.isclose(np.cos(a), np.cos(0.8 + np.pi))
    assert np.isclose(TURNS["shortest"](0.0, 0.3, home, lo, hi), 0.3)
    assert abs(TURNS["via_home"](0.0, -np.pi / 2 - 0.1, home, -np.inf, np.inf) - home) <= np.pi
