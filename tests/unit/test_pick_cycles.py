"""Pick cycles: phase times and outcomes from a robot's phase sequence and counters."""

from pytest import approx

from isaac_cells.metrics import PickCycleLog


def _feed(log, robot, seq):
    for t, phase, item, picks, placed, aborts in seq:
        log.update(t, robot, phase, item, picks, placed, aborts)


def test_placed_grip_failed_and_dropped_cycles():
    log = PickCycleLog()
    _feed(
        log,
        "r",
        [
            (0.0, "idle", None, 0, 0, 0),
            (1.0, "approach", 7, 0, 0, 0),
            (2.0, "descend", 7, 0, 0, 0),
            (2.5, "lift", 7, 1, 0, 0),
            (3.5, "move", 7, 1, 0, 0),
            (5.0, "release", 7, 1, 1, 0),
            (5.2, "idle", None, 1, 1, 0),  # placed
            (6.0, "approach", 8, 1, 1, 0),
            (7.0, "descend", 8, 1, 1, 0),
            (8.0, "retreat", 8, 1, 1, 1),
            (9.0, "idle", None, 1, 1, 1),  # grip failed, then backs off
            (10.0, "approach", 9, 1, 1, 1),
            (10.5, "lift", 9, 2, 1, 1),
            (11.0, "idle", None, 2, 1, 2),  # dropped
            (12.0, "approach", 3, 2, 1, 2),
        ],
    )
    log.finish(13.0)
    c = log.cycles
    assert [x.outcome for x in c] == ["placed", "grip_failed", "dropped", "open"]
    assert c[0].item == 7 and c[0].duration == approx(4.2)
    assert c[0].phases == approx({"approach": 1.0, "descend": 0.5, "lift": 1.0, "move": 1.5, "release": 0.2})
    assert c[1].gave_up_in == "descend" and c[2].gave_up_in == "lift"
    s = log.summary()
    assert s["attempts"] == 3 and s["outcomes"] == {"placed": 1, "grip_failed": 1, "dropped": 1}
    assert s["placed_seconds"]["total"]["mean"] == approx(4.2)
    assert s["grip_failure_share"] == approx(1 / 3)
