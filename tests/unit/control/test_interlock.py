"""Back-pressure interlock geometry (no GPU)."""

import math

import numpy as np

from isaac_cells.control.interlock import exit_occupied
from isaac_cells.layout.geometry import Pose

EXIT = Pose(5.0, 1.0, 0.0, math.pi / 2)  # flow along +y, exit plane at y = 1


def test_exit_zone():
    def occ(x, y, z=0.9):
        return exit_occupied(EXIT, 0.45, 0.3, np.array([[x, y, z]]), max_z=1.2)

    assert occ(5.0, 0.8)  # just before the exit
    assert not occ(5.0, 0.5)  # further back on the belt
    assert not occ(5.0, 1.1)  # already past the exit, on the next machine
    assert not occ(5.6, 0.8)  # beside the belt
    assert not occ(5.0, 0.8, z=1.5)  # lifted over it by a robot
    assert not exit_occupied(EXIT, 0.45, 0.3, np.zeros((0, 3)), max_z=1.2)
