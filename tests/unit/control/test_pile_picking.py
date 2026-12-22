"""Robots picking from a bin: which pile items they choose, and the wall-clearing setpoint (no GPU)."""

from isaac_cells.control.followers.setpoints import LocalPickPlace
from isaac_cells.control.interface import ControlContext
from isaac_cells.layout.cells import pile_cell
from isaac_cells.layout.generators import line
from isaac_cells.layout.graph import layout_graph


def _ctx(layout) -> ControlContext:
    return ControlContext(0.0, layout, layout_graph(layout))


def _item(x: float, y: float, top: float, size=(0.3, 0.2, 0.15), flat: float = 1.0) -> dict:
    return {
        "position": (x, y, top - size[2] / 2),
        "size": size,
        "top": (x, y, top),
        "height": size[2],
        "flat": flat,
    }


def _setup():
    layout = line(1, pile_cell())
    picker = LocalPickPlace()
    picker.reset(_ctx(layout))
    return layout, picker, layout.machine("c0_robot_1")


def test_takes_the_top_of_the_pile_and_skips_tilted_or_covered_items():
    layout, picker, robot = _setup()
    b = layout.machine("c0_bin").pose
    items = {
        1: _item(b.x, b.y + 0.3, 1.0),
        2: _item(b.x + 0.4, b.y + 0.3, 1.2, flat=0.5),  # tipped: no level face for the cup
        3: _item(b.x - 0.4, b.y + 0.3, 1.1),
        4: _item(b.x - 0.45, b.y + 0.32, 1.3, size=(0.5, 0.4, 0.3)),  # overhangs item 3
    }
    assert picker._choose(robot, items, layout) == 4
    del items[4]
    assert picker._choose(robot, items, layout) == 3
    items[4] = _item(
        b.x - 0.45, b.y + 0.32, 1.3, size=(0.5, 0.4, 0.3), flat=0.5
    )  # still over 3, not pickable
    assert picker._choose(robot, items, layout) == 1


def test_out_of_reach_in_3d():
    layout, picker, robot = _setup()
    b = layout.machine("c0_bin").pose
    near = _item(b.x, b.y + 0.3, 1.0)
    far_side = _item(b.x, b.y - 0.75, 0.6)  # the far wall of the bin, low down
    assert picker._key(robot, near, layout) is not None
    assert picker._key(robot, far_side, layout) is None


def test_bin_pick_carries_a_transit_height_above_the_walls():
    layout, picker, _ = _setup()
    b = layout.machine("c0_bin")
    items = {1: _item(b.pose.x, b.pose.y + 0.3, 1.0)}
    ctx = _ctx(layout)
    obs = {"c0_robot_1": {"items": items, "tool_position": (4.0, 1.4, 1.9), "tool_orientation": (0, 1, 0, 0)}}
    picker.act(obs, ctx)
    sp = picker.arms["c0_robot_1"].transit
    wall = picker.top_z + float(b.params["wall_height"])
    assert sp == wall + picker.wall_clearance
