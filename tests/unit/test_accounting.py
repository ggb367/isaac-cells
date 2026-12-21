"""Item accounting: sink acceptance, loss causes and the balance (no GPU)."""

from isaac_cells.items.accounting import Loss, balance, sink_accepts
from isaac_cells.layout.generators import line

SINK = {"depth": 0.2, "half_width": 0.75, "max_z": 1.0}


def test_sink_takes_resting_items_only():
    assert sink_accepts(0.1, 0.0, 0.9, held=False, **SINK)
    assert not sink_accepts(0.1, 0.0, 0.9, held=True, **SINK)  # a robot carries it over the sink
    assert not sink_accepts(0.1, 0.0, 1.3, held=False, **SINK)  # above the belt
    assert not sink_accepts(-0.01, 0.0, 0.9, held=False, **SINK)  # before the entry plane
    assert not sink_accepts(0.1, 0.8, 0.9, held=False, **SINK)  # beside it


def test_balance_counts_and_flags_unexplained_losses():
    drop = Loss(1, 5.0, (0.0, 0.0, 0.2), "fault_drop", by="robot_1")
    ok = balance(10, 3, {"sink": 5, "overflow": 1}, [drop])
    assert ok.ok and ok.accounted == 10 and ok.lost == {"fault_drop": 1}
    fell = balance(10, 3, {"sink": 5}, [drop, Loss(2, 6.0, (0.0, 0.0, 0.2), "fell")])
    assert not fell.ok and fell.accounted == 10  # balanced, but one item fell with no fault behind it
    assert not balance(10, 2, {"sink": 5}, [drop]).ok  # one item unaccounted for


def test_nearest_machine_and_overflow_sinks():
    layout = line(1)
    feed = layout.machine("c0_feed_1")
    x, y = feed.pose.point(0.0, 0.0)
    assert layout.nearest_machine(x, y + 0.5) == "c0_feed_1"  # just off its edge
    assert layout.nearest_machine(x, y + 50.0) is None
    overflow = {m.machine_id for m in layout.machines if m.kind == "sink" and m.params.get("overflow")}
    assert overflow == {"overflow"} and "c0_sink" not in overflow
