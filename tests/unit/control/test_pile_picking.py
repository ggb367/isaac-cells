"""Robots picking from a bin: which pile items they choose, and the wall-clearing setpoint (no GPU)."""

import numpy as np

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
        4: _item(b.x - 0.45, b.y + 0.32, 1.4, size=(0.5, 0.4, 0.3)),  # overhangs item 3
    }
    assert picker._choose(robot, items, layout) == 4
    del items[4]
    assert picker._choose(robot, items, layout) == 3
    items[4] = _item(
        b.x - 0.45, b.y + 0.32, 1.4, size=(0.5, 0.4, 0.3), flat=0.5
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


def test_an_item_lying_on_the_edge_covers_it_but_a_side_neighbour_does_not():
    import math

    from isaac_cells.control.followers.pick_place import rests_on
    from isaac_cells.spatial import quat_from_yaw

    big = _item(0.0, 0.0, 1.0, size=(0.5, 0.4, 0.3))
    on_edge = _item(0.06, 0.17, 1.1, size=(0.2, 0.15, 0.1))  # the seed-2 loss: off the centre, on the edge
    beside = _item(0.0, 0.35, 1.2, size=(0.4, 0.3, 0.4))  # taller, touching the side
    assert rests_on(on_edge, big)
    assert not rests_on(beside, big)
    assert not rests_on(big, on_edge)
    turned = dict(beside, orientation=tuple(quat_from_yaw(math.pi / 4)))  # a turned neighbour reaches over
    assert rests_on(dict(turned, position=(0.0, 0.3, 1.0 + 0.2 - 0.01)), big)


def test_a_tilted_flat_pack_leaning_on_a_box_edge_covers_it():
    from isaac_cells.control.followers.pick_place import rests_on
    from isaac_cells.spatial import quat_from_axis_angle

    box = _item(0.0, 0.0, 1.0)  # 0.3 x 0.2, top at 1.0
    pack = {  # the seed-1 loss: a 38 x 28 cm flat pack on the box's edge, dipping away from it
        "position": (0.2, 0.0, 1.0027),
        "size": (0.38, 0.28, 0.03),
        "orientation": tuple(quat_from_axis_angle((0.0, 1.0, 0.0), 0.15)),
    }
    assert rests_on(pack, box)


def test_a_box_resting_on_the_high_side_of_a_tilted_box_covers_it():
    from isaac_cells.control.followers.pick_place import rests_on
    from isaac_cells.spatial import quat_from_axis_angle, quat_to_matrix

    q = tuple(quat_from_axis_angle((1.0, 0.0, 0.0), 0.3))
    n = quat_to_matrix(q)[:, 2]
    low = {"position": (0.0, 0.0, 0.925), "size": (0.3, 0.2, 0.15), "orientation": q, "normal": tuple(n)}
    low["top"] = tuple(np.asarray(low["position"]) + n * 0.075)
    rise = 0.09 * np.tan(0.3)  # the face is this much higher 9 cm toward +y than at its centre
    upper = _item(0.0, 0.22, float(low["top"][2]) + rise + 0.02 + 0.2, size=(0.35, 0.25, 0.2))
    assert rests_on(upper, low)


def test_explain_gives_the_reason_the_choice_skipped_each_item():
    layout, picker, robot = _setup()
    b = layout.machine("c0_bin").pose
    items = {
        1: _item(b.x, b.y + 0.3, 1.0),
        2: _item(b.x + 0.4, b.y + 0.3, 1.2, flat=0.5),
        3: _item(b.x - 0.4, b.y + 0.3, 1.1),
        4: _item(b.x - 0.45, b.y + 0.32, 1.4, size=(0.5, 0.4, 0.3)),
        5: _item(b.x, b.y - 0.75, 0.6),
        6: _item(b.x + 5.0, b.y, 1.0),  # not on anything the robot picks from
    }
    picker._claims["c0_robot_2"] = 1
    why = picker.explain(robot.machine_id, {"items": items}, layout)
    assert why == {
        1: "taken",
        2: "tilted",
        3: "covered",
        4: "pickable",
        5: "outside_reach",
        6: "not_on_pick_machine",
    }
    assert picker._choose(robot, items, layout) == 4


def test_cup_leans_off_a_near_wall_and_stays_upright_mid_bin():
    layout, picker, _ = _setup()
    b = layout.machine("c0_bin")
    y_wall = b.pose.y + b.params["width"] / 2
    mid = picker._lean(b, np.array([b.pose.x, b.pose.y, 1.2]))
    at_wall = picker._lean(b, np.array([b.pose.x, y_wall, 1.2]))
    assert mid is None and at_wall is not None
    assert at_wall[1] < 0 and np.isclose(np.degrees(np.arccos(at_wall[2])), picker.lean_deg)


def test_items_the_arm_cannot_reach_within_its_limits_are_not_chosen():
    from types import SimpleNamespace

    layout, picker, robot = _setup()
    b = layout.machine("c0_bin").pose

    class Chain:  # reaches only spots with x below the bin centre
        def reach(self, position, z_axis, lower, upper, seeds, **kw):
            return SimpleNamespace(q=np.zeros(6) if position[0] < b.x else None)

    picker.reach_chains = {robot.machine_id: (Chain(), 0)}
    items = {1: _item(b.x - 0.3, b.y + 0.2, 1.3), 2: _item(b.x + 0.3, b.y + 0.2, 1.4)}
    obs = {"items": items, "q": np.zeros(6), "q_lower": -np.ones(6), "q_upper": np.ones(6)}
    assert picker.explain(robot.machine_id, obs, layout) == {1: "pickable", 2: "kinematically_out"}
    assert picker._choose(robot, items, layout) == 1  # the higher item 2 would come first without the check
