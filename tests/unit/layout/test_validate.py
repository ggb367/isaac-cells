import dataclasses

import pytest

from isaac_cells.layout import ConnectionSpec, LayoutError, Pose, check, line, validate
from isaac_cells.layout import machines as mk
from isaac_cells.layout.builder import LayoutBuilder


def codes(layout, **kw) -> set[str]:
    return {i.code for i in validate(layout, **kw)}


def belt_line(n: int = 2):
    b = LayoutBuilder()
    b.add(mk.source("src", 0.9))
    up = "src"
    for i in range(n):
        up = b.attach(mk.conveyor(f"belt_{i}", 2.0, 0.9), mk.ENTRY, up, mk.EXIT).machine_id
    b.attach(mk.sink("sink", 0.9), mk.ENTRY, up, mk.EXIT)
    return b


def test_minimal_line_is_valid() -> None:
    check(belt_line().build())


def test_rejects_overlapping_footprints() -> None:
    layout = belt_line().build()
    layout.machines.append(dataclasses.replace(mk.robot("r", "ur20", reach=1.0), pose=Pose(1.2, 0.1)))
    assert "overlap" in codes(layout)


def test_rejects_dangling_port() -> None:
    layout = belt_line().build()
    layout.connections = [c for c in layout.connections if c.to_machine != "sink"]
    assert "dangling_port" in codes(layout)


def test_rejects_diverter_with_one_exit() -> None:
    b = belt_line(1)
    b.attach(mk.diverter("div", 0.9, branches=()), mk.ENTRY, "belt_0", mk.EXIT)
    layout = b.build()
    layout.connections = [c for c in layout.connections if c.to_machine != "sink"]
    sink = layout.machine("sink")
    sink.pose = layout.machine("div").port_pose("straight") @ sink.port(mk.ENTRY).pose.inverse()
    layout.connections.append(ConnectionSpec("div", "sink", "straight", mk.ENTRY))
    assert "ports" in codes(layout)
    assert any("diverter" in i.message and "exit ports" in i.message for i in validate(layout))


def test_rejects_cycles_unless_allowed() -> None:
    layout = line(1)
    layout.connections.append(ConnectionSpec("c0_robot_1", "c0_link"))  # a robot placing back upstream
    assert "cycles" in codes(layout, skip=("reach_flows",))
    assert "cycles" not in codes(layout, allow_cycles=True, skip=("reach_flows",))


def test_rejects_unreachable_belt_and_port_mismatch() -> None:
    layout = line(1)
    layout.connections.append(ConnectionSpec("c0_link", "c0_robot_1"))
    layout.machine("c0_sink").pose = Pose(100, 100)
    found = codes(layout, skip=("overlap",))
    assert {"reach", "port_mismatch"} <= found


def test_spare_must_cover_same_kind_and_be_on_standby() -> None:
    layout = line(1)
    layout.machine("c0_robot_2").covers = ["c0_link"]
    assert "spares" in codes(layout)


def test_error_lists_every_issue() -> None:
    layout = belt_line().build()
    layout.connections.clear()
    with pytest.raises(LayoutError) as err:
        check(layout)
    assert len(err.value.issues) >= 4


def test_curve_ports_and_snapping() -> None:
    import math

    b = belt_line(1)
    b.attach(mk.curve("turn", 1.0, math.pi / 2, 0.9), mk.ENTRY, "belt_0", mk.EXIT)
    layout = b.build()
    layout.connections = [c for c in layout.connections if c.to_machine != "sink"]
    sink = layout.machine("sink")
    sink.pose = layout.machine("turn").port_pose(mk.EXIT) @ sink.port(mk.ENTRY).pose.inverse()
    layout.connections.append(ConnectionSpec("turn", "sink", mk.EXIT, mk.ENTRY))
    assert validate(layout) == []
    out = layout.machine("turn").port_pose(mk.EXIT)
    assert abs(out.yaw - math.pi / 2) < 1e-9
