"""The flow solver against hand-computed optima on a two-cell layout (two diverters, two two-robot cells)."""

import pytest

from isaac_cells.control.flow import FlowParams, solve
from isaac_cells.layout.cells import pick_cell
from isaac_cells.layout.generators import branched

P = FlowParams(bin_s=2.0, horizon_s=120.0)
WINDOW = {"start": 40, "bins": 15}  # steady state: items reach every robot by bin 35; horizon at 60


@pytest.fixture(scope="module")
def layout():
    return branched(2, pick_cell(belt_speed=0.6))


def _robots(layout):
    return [m.machine_id for m in layout.machines if m.kind == "robot"]


def test_all_items_picked_below_capacity(layout):
    plan = solve(layout, {}, {"source": 0.4}, capacity=dict.fromkeys(_robots(layout), 0.3), params=P)
    total = sum(plan.robot_rate(r, **WINDOW) for r in _robots(layout))
    assert total == pytest.approx(0.4, abs=0.02)


def test_picks_capped_by_robot_capacity(layout):
    plan = solve(layout, {}, {"source": 2.0}, capacity=dict.fromkeys(_robots(layout), 0.3), params=P)
    total = sum(plan.robot_rate(r, **WINDOW) for r in _robots(layout))
    assert total == pytest.approx(4 * 0.3, abs=0.02)


def test_routes_around_a_cell_without_capacity(layout):
    caps = {r: (0.0 if r.startswith("c0_") else 0.3) for r in _robots(layout)}
    plan = solve(layout, {}, {"source": 0.5}, capacity=caps, params=P)
    assert sum(plan.robot_rate(r, **WINDOW) for r in _robots(layout) if r.startswith("c0_")) == 0
    assert sum(plan.robot_rate(r, **WINDOW) for r in _robots(layout) if r.startswith("c1_")) == pytest.approx(
        0.5,
        abs=0.05,  # held items (overflow costs) catch up inside the window
    )
    out = plan.out_flow("div_0", start=10, bins=15)  # items that can still reach a robot in the horizon
    assert out.get("c0_link", 0.0) < 0.05 * sum(out.values())


def test_items_already_on_belts_are_planned(layout):
    plan = solve(layout, {"c1_feed_1": [0.1, 0.4, 0.7]}, {}, params=P)
    assert plan.picks == pytest.approx(3.0)
