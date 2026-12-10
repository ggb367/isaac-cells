"""Plant fault handling without the simulator: max flow, the central replanner, spares, the preset."""

from dataclasses import dataclass, field

import pytest

from isaac_cells.baselines import plant_convention
from isaac_cells.control import ControllerSpec, Runtime
from isaac_cells.control.flow import max_flow
from isaac_cells.control.supervisors import CentralReplanner, SpareSwitchover
from isaac_cells.faults import At, Fault, FaultInjector, Random
from isaac_cells.layout.cells import pick_cell
from isaac_cells.layout.generators import branched

from .control.test_runtime import FakePlant

CYCLE = 4.0  # robot capacity 0.25 items/s


def one_robot_cells(**kw):
    cell = pick_cell(n_robots=1, **kw)
    for m in cell.layout.machines:
        if m.kind == "robot":
            m.params["cycle_time"] = CYCLE
    return branched(2, cell)


@dataclass
class FaultyFake(FakePlant):
    effects: dict = field(default_factory=dict)

    def set_faults(self, mid: str, effects: dict) -> None:
        self.effects[mid] = effects

    def observe(self, mid: str) -> dict:
        m = self.layout.machine(mid)
        if m.kind == "buffer":
            n = int(m.params["n_zones"])
            return {
                "zone_blocked": [False] * n,
                "zone_eye_item": [None] * n,
                "zone_items": [[]] * n,
                "release": True,
            }
        return super().observe(mid)

    def state(self):
        st = super().state()
        for mid, e in self.effects.items():
            if e.get("locked"):
                st.machines.setdefault(mid, {})["locked"] = True
        return st


@dataclass
class Spy:
    calls: list = field(default_factory=list)

    def spec(self) -> ControllerSpec:
        return ControllerSpec(period=0.5)

    def reset(self, ctx) -> None:
        pass

    def act(self, obs, ctx):
        self.calls.append((ctx.time, sorted(obs)))


def test_max_flow_known_value_and_splits():
    layout = one_robot_cells()
    plan = max_flow(layout, {"source": 1.0})
    assert plan.value == pytest.approx(0.5)  # two robots at 0.25 items/s
    sat = max_flow(layout, {"source": 1e3})
    assert sat.split(layout, "div_0") == pytest.approx({"branch_0": 0.5, "straight": 0.5})
    assert sat.split(layout, "div_1") == pytest.approx({"branch_0": 1.0, "straight": 0.0})
    r0 = layout.select(kind="robot")[0]
    cut = max_flow(layout, {"source": 1e3}, {r0: 0.0})
    assert cut.value == pytest.approx(0.25) and cut.split(layout, "div_0")["branch_0"] == 0.0
    assert max_flow(layout, {"source": 1.0}, solver="mincost").value == pytest.approx(0.5)


def test_replanner_detects_after_delay_and_removes_or_estimates():
    for mode, share in (("remove", 0.0), ("estimate", 1 / 3)):
        layout = one_robot_cells()
        r0 = layout.select(kind="robot")[0]
        plant = FaultyFake(layout)
        rt = Runtime(plant)
        rep = CentralReplanner(period=5.0, detection_delay=2.0, degraded_capacity=mode)
        rt.attach_supervisor(rep)
        rt.add_faults(FaultInjector([At(Fault("joint_lock", r0, {"joints": [0]}, repair_time=10.0), 1.0)]))
        rt.run(1.0)
        assert rt.ctx.setpoints["div_0"]["split"]["branch_0"] == pytest.approx(0.5)  # fault-free max flow
        rt.run(1.9)
        assert rt.ctx.setpoints["div_0"]["split"]["branch_0"] == pytest.approx(0.5)  # not detected yet
        rt.run(0.2)  # detected at 3.0 = fault + delay
        assert rt.ctx.setpoints["div_0"]["split"]["branch_0"] == pytest.approx(share)
        assert rt.ctx.setpoints[r0]["active"] is (mode == "estimate")
        rt.run(10.0)  # repaired at 11, detected at 13
        assert rt.ctx.setpoints["div_0"]["split"]["branch_0"] == pytest.approx(0.5)


def test_spare_switchover_and_handback():
    layout = branched(1, pick_cell(spares=(1,)))
    r1, spare = "c0_robot_1", "c0_robot_1_spare"
    plant = FaultyFake(layout)
    rt = Runtime(plant)
    spy = Spy()
    rt.attach(spy, [m.machine_id for m in layout.machines if m.kind == "robot" and not m.standby])
    sw = SpareSwitchover(mode="hot")
    rt.attach_supervisor(sw)
    rt.add_faults(
        FaultInjector(
            [At(Fault("joint_lock", r1, {"joints": [0]}, repair_time=20.0, fail_mode="freeze"), 2.0)]
        )
    )
    rt.run(30.0)
    seen = [t for t, ms in spy.calls if spare in ms]
    assert seen and min(seen) == pytest.approx(7.0, abs=0.51)  # fault 2 s + hot switchover 5 s + a period
    assert max(seen) < 22.0 + 0.51 and spare in rt.ctx.standby  # handed back at repair (22 s)
    kinds = [e.kind for e in rt.ctx.events.history]
    assert kinds == ["fault", "lockout", "switchover", "repair", "handback"]


def test_same_seed_same_sequences_and_parts_switch_off():
    def run(seed: int):
        conv = plant_convention(branched(2, pick_cell(spares=(1,))), seed=seed)
        plant = FaultyFake(conv.layout)
        rt = conv.attach(Runtime(plant))
        rt.add_faults(conv.random_faults(share=0.2, mean_repair=5.0, seed=seed))
        rt.run(60.0)
        rep = next(s for s, _ in conv.supervisors if isinstance(s, CentralReplanner))
        events = [(e.kind, e.machine, round(e.time, 3)) for e in rt.ctx.events.history]
        return events, [(round(t, 3), sp) for t, sp in rep.history]

    a, b, c = run(3), run(3), run(4)
    assert a == b and a[0] != c[0]
    assert {"fault", "repair", "switchover"} <= {k for k, *_ in a[0]}
    bare = plant_convention(branched(2), buffers=0, spares=False, replanning=False)
    assert not bare.supervisors and not any(m.kind == "buffer" for m in bare.layout.machines)
    full = plant_convention(branched(2))
    assert sum(m.kind == "buffer" for m in full.layout.machines) == 2
    assert isinstance(Random(["x"], [("belt_stop", {})]).share, float)
