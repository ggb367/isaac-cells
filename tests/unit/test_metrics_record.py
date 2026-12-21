"""Metrics and the episode recorder on fake state and a fake plant (no GPU)."""

import numpy as np
import pytest

from isaac_cells.control import ItemState, PlantState, RandomActions, Runtime
from isaac_cells.control.events import Event
from isaac_cells.layout.generators import line
from isaac_cells.metrics import Metrics

zarr = pytest.importorskip("zarr")
from isaac_cells.record import Episode, EpisodeRecorder, Replay, jsonable  # noqa: E402

from .control.test_runtime import FakePlant  # noqa: E402


def item(i: int, machine: str | None, held: str | None = None) -> ItemState:
    return ItemState(i, (0.0, 0.0, 0.9), (1, 0, 0, 0), (0.2, 0.2, 0.2), 1.0, machine, held)


def test_metrics_status_throughput_dwell():
    layout = line(1)
    belt, robot = "c0_feed_1", layout.select(kind="robot")[0]
    sink = layout.select(kind="sink")[0]
    m = Metrics(layout, period=1.0)
    for t in range(11):
        stopped = t >= 5  # belt carries an item; stopped for the second half
        arrivals = [(100 + k, k * 1.0 - 4.0, k * 1.0) for k in range(t)]  # one per second, dwell 4 s
        m.update(
            PlantState(
                float(t),
                {1: item(1, belt)},
                {belt: {"speed": 0.0 if stopped else 0.3}, sink: {"count": t, "arrivals": arrivals}},
            )
        )
    s = m.summary()
    assert s["throughput_per_min"][sink] == pytest.approx(60.0)
    assert s["dwell_mean_s"][sink] == pytest.approx(4.0)
    assert s["machines"][belt] == {"working": 0.5, "blocked": 0.5}
    assert s["machines"][robot] == {"working": 1.0}  # an item waits on a belt it picks from
    rows = m.rows(seed=0)
    assert {"machine_id", "kind", "seed"} <= set(rows[0])


def test_record_reload_replay_same_actions(tmp_path):
    layout = line(1)
    robots = layout.select(kind="robot")

    plant = FakePlant(layout)
    rt = Runtime(plant)
    rt.attach(RandomActions(seed=3), robots)
    rec = EpisodeRecorder(tmp_path / "ep", meta={"seed": 3})
    rt.run(1.0, recorder=rec)
    rt.ctx.events.publish(Event(rt.plant.time, "fault", robots[0], {"model": "test"}))
    rec.close({"note": "done"})

    ep = Episode.load(tmp_path / "ep")
    assert ep.layout is not None and ep.layout.select(kind="robot") == robots
    assert ep.meta == {"seed": 3} and ep.summary == {"note": "done"}
    assert ep.events[0]["kind"] == "fault"
    assert len(ep.obs(robots[0], "time")) > 0
    assert ep.obs(robots[0], "items").dtype == object

    replayed = FakePlant(layout)
    rt2 = Runtime(replayed)
    replay = Replay(ep, period=replayed.tick)
    rt2.attach(replay, replay.machines())
    rt2.run(1.0)
    a = [(round(t, 6), m, jsonable(x)) for t, m, x in plant.applied]
    b = [(round(t, 6), m, jsonable(x)) for t, m, x in replayed.applied]
    assert len(a) > 0 and a == b
    assert np.allclose(ep.sample("time"), [0.05])  # one sample a second, after the first tick


def test_delivered_and_overflow_reported_apart():
    layout = line(1)
    out, over = "c0_sink", "overflow"
    m = Metrics(layout, period=1.0)
    for t in range(11):
        sinks = {out: {"count": t, "arrivals": []}, over: {"count": 2 * t, "arrivals": []}}
        m.update(PlantState(float(t), {}, sinks))
    s = m.summary()
    assert s["delivered_per_min"] == pytest.approx(60.0)
    assert s["overflow_per_min"] == pytest.approx(120.0)
