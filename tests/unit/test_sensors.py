"""Photo eye and zone sensors on synthetic item poses (no GPU)."""

import math

import numpy as np

from isaac_cells.layout.geometry import Pose
from isaac_cells.layout.machines import conveyor, photo_eye, zone
from isaac_cells.sensors import ItemPoses, beam_hits, make_sensor

UP = np.array([1.0, 0, 0, 0])


def poses(*xs: float, y: float = 0.0, z: float = 0.9, size: float = 0.2) -> ItemPoses:
    n = len(xs)
    return ItemPoses(
        np.arange(n),
        np.array([[x, y, z] for x in xs], float),
        np.tile(UP, (n, 1)),
        np.full((n, 3), size),
    )


def test_beam_hits_rotated_box():
    yaw45 = np.array([math.cos(math.pi / 8), 0, 0, math.sin(math.pi / 8)])
    c, s = np.zeros(3), np.full(3, 0.2)
    assert beam_hits(np.array([-1, 0.13, 0]), np.array([1, 0.13, 0]), c, yaw45, s)  # corner sticks out
    assert not beam_hits(np.array([-1, 0.13, 0]), np.array([1, 0.13, 0]), c, UP, s)
    assert not beam_hits(np.array([-1, 0, 0.2]), np.array([1, 0, 0.2]), c, UP, s)  # passes above


def test_photo_eye_counts_each_item_once():
    belt = conveyor("b", 4.0, 0.6)
    belt.pose = Pose(2.0, 0.0, 0.0, 0.0)
    eye = make_sensor(photo_eye("eye", belt, at=0.5))  # beam at x = 2
    t = 0.0
    for _ in range(50):  # 50 boxes 0.4 m apart pass at 0.5 m/s, sampled every 0.05 s
        for x in np.arange(1.5, 2.5, 0.025):
            eye.update(t, poses(x))
            t += 0.05
        eye.update(t, poses())
    assert eye.observe()["count"] == 50
    eye.update(t, poses(2.0, 2.15))  # two touching boxes read as one blocked stretch
    assert eye.observe()["blocked"]


def test_zone_reports_items_inside():
    z = make_sensor(zone("z", Pose(1.0, 0.0, 0.0, math.pi / 2), 1.0, 0.4))  # long in y after the yaw
    z.update(0.0, poses(1.0, 1.15, 1.3, y=0.4))
    assert z.observe() == {"occupied": True, "n_items": 2}
