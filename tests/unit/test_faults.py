"""Fault models, schedules, the injector and fault visibility on a fake plant (no GPU)."""

from dataclasses import dataclass, field

import pytest

from isaac_cells.control import ControllerSpec, Runtime
from isaac_cells.control.events import Event
from isaac_cells.faults import At, Fault, FaultInjector, OnEvent, Random, merge, sample_repair
from isaac_cells.layout.generators import line

from .control.test_runtime import FakePlant


@dataclass
class FaultyFake(FakePlant):
    effects: dict = field(default_factory=dict)

    def set_faults(self, mid: str, effects: dict) -> None:
        self.effects[mid] = effects


@dataclass
class Keys:
    seen: list = field(default_factory=list)
    sees: bool = False

    def spec(self) -> ControllerSpec:
        return ControllerSpec(period=0.1, sees_faults=self.sees)

    def reset(self, ctx) -> None:
        pass

    def act(self, obs, ctx):
        self.seen.append({m: sorted(o) for m, o in obs.items()})


def test_merge_effects():
    e = merge(
        [{"speed_scale": 0.5, "lock_joints": [1]}, {"speed_scale": 0.5, "lock_joints": [2], "locked": True}]
    )
    assert e == {"speed_scale": 0.25, "lock_joints": [1, 2], "locked": True}
    lim = merge([{"joint_lower": [None, -1.0]}, {"joint_lower": [0.5, -2.0]}])
    assert lim == {"joint_lower": [0.5, -1.0]}


def test_scheduled_fault_repairs_and_events():
    layout = line(1)
    robot = layout.select(kind="robot")[0]
    plant = FaultyFake(layout)
    rt = Runtime(plant)
    inj = FaultInjector(
        [At(Fault("joint_lock", robot, {"joints": [0]}, repair_time=1.0, fail_mode="freeze"), 0.5)]
    )
    rt.add_faults(inj)
    rt.run(1.0)
    assert plant.effects[robot] == {"lock_joints": [0], "locked": True}
    rt.run(0.6)
    assert plant.effects[robot] == {}
    kinds = [(e.kind, round(e.time, 2)) for e in rt.ctx.events.history]
    assert kinds == [("fault", 0.5), ("lockout", 0.5), ("repair", 1.5)]


def test_hidden_faults_keep_observation_keys():
    layout = line(1)
    robots = layout.select(kind="robot")
    plant = FaultyFake(layout)
    rt = Runtime(plant)
    hidden, visible = Keys(), Keys(sees=True)
    rt.attach(hidden, robots[:1])
    rt.attach(visible, robots[1:])
    rt.add_faults(FaultInjector([At(Fault("suction_worn", r, {"success": 0.5}), 0.3) for r in robots]))
    rt.run(1.0)
    assert hidden.seen[0] == hidden.seen[-1]  # same keys before and during the fault
    assert "faults" not in hidden.seen[-1][robots[0]]
    assert "faults" in visible.seen[-1][robots[1]]


def test_event_trigger_and_random_are_seeded():
    layout = line(2)
    belts = layout.select(kind="conveyor")

    def run(seed: int) -> list[tuple]:
        plant = FaultyFake(layout)
        rt = Runtime(plant)
        inj = FaultInjector(
            [
                Random(belts, [("belt_slow", {"scale": 0.5}), ("belt_stop", {})], share=0.3, mean_repair=2.0),
                OnEvent(Fault("belt_stop", belts[0], repair_time=0.5), "fault", machine=belts[1], delay=0.2),
            ],
            seed=seed,
        )
        rt.add_faults(inj)
        rt.run(30.0)
        return [(e.kind, e.machine, round(e.time, 3), e.data.get("model")) for e in rt.ctx.events.history]

    a, b, c = run(1), run(1), run(2)
    assert a == b and a != c
    assert sum(k == "fault" for k, *_ in a) >= 4 and sum(k == "repair" for k, *_ in a) >= 3


def test_repair_distributions():
    import numpy as np

    rng = np.random.default_rng(0)
    xs = [sample_repair({"dist": "lognormal", "mean": 20.0, "sigma": 0.5}, rng) for _ in range(4000)]
    assert np.mean(xs) == pytest.approx(20.0, rel=0.05)
    assert sample_repair(3.0, rng) == 3.0 and sample_repair(None, rng) is None
    rt_event = Event(0.0, "fault", "x")
    assert rt_event.as_dict()["machine"] == "x"
