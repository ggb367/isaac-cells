import math

import pytest

from isaac_cells.layout.geometry import Footprint, Pose, chord, penetration


def test_compose_and_inverse() -> None:
    p = Pose(1.0, 2.0, 0.5, math.pi / 3)
    q = Pose(-0.4, 0.7, 0.1, -1.2)
    assert (p @ p.inverse()).close_to(Pose(), 1e-12, 1e-12)
    assert (p.inverse() @ (p @ q)).close_to(q, 1e-12, 1e-12)
    assert (Pose(0, 0, 0, math.pi / 2) @ Pose(1, 0)).close_to(Pose(0, 1, 0, math.pi / 2), 1e-12, 1e-12)


def test_penetration_touching_vs_overlapping() -> None:
    a = Footprint(2, 1).corners(Pose())
    touching = Footprint(2, 1).corners(Pose(2, 0))
    overlapping = Footprint(2, 1).corners(Pose(1.5, 0, 0, 0.3))
    assert penetration(a, touching) <= 1e-12
    assert penetration(a, overlapping) > 0.1


def test_chord() -> None:
    assert chord((0, 1), 2.0, (-5, 0), (5, 0)) == pytest.approx((5 - math.sqrt(3), 5 + math.sqrt(3)))
    assert chord((0, 3), 2.0, (-5, 0), (5, 0)) is None
