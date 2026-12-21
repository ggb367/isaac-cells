"""Side rails along belts and diverters (no GPU)."""

import math

import pytest

from isaac_cells.layout import machines as mk
from isaac_cells.layout.generators import branched
from isaac_cells.layout.geometry import Pose
from isaac_cells.layout.rails import layout_rails, machine_rails

T = 0.03


def test_straight_belt_has_one_rail_per_side_outside_its_width():
    belt = mk.conveyor("b", 4.0, 0.9)
    belt.pose = Pose(10.0, 2.0, 0.0, math.pi / 2)
    rails = machine_rails(belt, T)
    assert [r.length for r in rails] == [4.0, 4.0]
    xs = sorted(r.pose.x for r in rails)
    assert xs == pytest.approx(
        [10.0 - 0.465, 10.0 + 0.465]
    )  # rotated: the sides are at x = 10 -+ (w/2 + t/2)
    assert all(r.pose.y == pytest.approx(2.0) for r in rails)


def test_diverter_rails_only_where_no_port():
    left = machine_rails(mk.diverter("d", 0.9, branches=(math.pi / 2,)), T)
    assert len(left) == 1 and left[0].pose.y == pytest.approx(-0.465)  # the side away from the branch
    right = machine_rails(mk.diverter("d", 0.9, branches=(-math.pi / 2,)), T)
    assert len(right) == 1 and right[0].pose.y == pytest.approx(0.465)


def test_curve_rails_follow_both_edges():
    c = mk.curve("c", 1.5, math.pi / 2, 0.9)
    radii = sorted({round(math.hypot(r.pose.x, r.pose.y), 3) for r in machine_rails(c, T)})
    assert radii[0] < 1.5 - 0.45 and radii[-1] > 1.5 + 0.45


def test_branched_layout_rails_every_belt_and_diverter():
    layout = branched(2)
    rails = layout_rails(layout, T)
    carriers = {m.machine_id for m in layout.machines if m.kind in ("conveyor", "buffer", "diverter")}
    assert set(rails) == carriers
