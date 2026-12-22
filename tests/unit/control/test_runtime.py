"""The runtime, the pick-and-place follower and the central controller on fake plants (no GPU)."""

from dataclasses import dataclass, field

import numpy as np
import pytest

from isaac_cells.control import (
    CentralController,
    ControllerSpec,
    ItemState,
    PlantState,
    RandomActions,
    Runtime,
    ScriptedPickPlace,
)
from isaac_cells.control.central.controller import along
from isaac_cells.layout.cells import pick_cell
from isaac_cells.layout.generators import branched, line


@dataclass
class FakePlant:
    """Records actions; robots' tools jump to their targets; one item rides a belt and can be sucked up."""

    layout: object
    tick: float = 0.05
    time: float = 0.0
    applied: list[tuple[float, str, dict]] = field(default_factory=list)
    tools: dict[str, np.ndarray] = field(default_factory=dict)
    grip: dict[str, bool] = field(default_factory=dict)
    items: dict[int, ItemState] = field(default_factory=dict)
    held: dict[str, int] = field(default_factory=dict)
    belt_v: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def advance(self, seconds: float) -> None:
        self.time += seconds
        for iid, it in list(self.items.items()):
            holder = next((r for r, h in self.held.items() if h == iid), None)
            if holder is not None:
                pos = self.tools[holder] - np.array([0, 0, it.size_m[2] / 2])
            elif it.machine == "placed":
                pos = np.asarray(it.position)
            else:
                pos = np.asarray(it.position) + self.belt_v * seconds
            self.items[iid] = ItemState(iid, tuple(pos), (1, 0, 0, 0), it.size_m, 1.0, it.machine, holder)
        for rid, closed in self.grip.items():
            if closed and rid not in self.held:
                for iid, it in self.items.items():
                    d = self.tools[rid] - np.asarray(it.position)
                    on_top = abs(d[2] - it.size_m[2] / 2) <= 0.02  # same rule as the sim's suction gripper
                    if on_top and abs(d[0]) <= it.size_m[0] / 2 and abs(d[1]) <= it.size_m[1] / 2:
                        self.held[rid] = iid
            elif not closed and rid in self.held:
                iid = self.held.pop(rid)
                it = self.items[iid]
                self.items[iid] = ItemState(iid, it.position, it.orientation, it.size_m, 1.0, "placed", None)

    def observe(self, mid: str) -> dict:
        if self.layout.machine(mid).kind != "robot":
            return {"speed": 0.3}
        self.tools.setdefault(mid, np.array([0.0, 1.0, 1.5]))
        return {
            "tool_position": tuple(self.tools[mid]),
            "tool_orientation": (0.0, 1.0, 0.0, 0.0),
            "holding": self.held.get(mid),
            "items": {i: {"position": it.position, "size": it.size_m} for i, it in self.items.items()},
        }

    def apply(self, mid: str, action: dict) -> None:
        self.applied.append((self.time, mid, action))
        if "ee_pose" in action:
            self.tools[mid] = np.asarray(action["ee_pose"][0], float)
        if "gripper" in action:
            self.grip[mid] = bool(action["gripper"])

    def state(self) -> PlantState:
        return PlantState(self.time, dict(self.items), {"source": {"rate": 0.2}})


@dataclass
class Counter:
    period: float
    hold: bool = False
    calls: list[tuple[float, tuple[str, ...]]] = field(default_factory=list)
    resets: int = 0

    def spec(self) -> ControllerSpec:
        return ControllerSpec(period=self.period)

    def reset(self, ctx) -> None:
        self.resets += 1

    def act(self, obs, ctx):
        self.calls.append((ctx.time, tuple(sorted(obs))))
        return None if self.hold and len(self.calls) > 1 else {m: {"speed": len(self.calls)} for m in obs}


def test_periods_holding_and_dict_by_machine():
    layout = line(1)
    plant = FakePlant(layout)
    rt = Runtime(plant)
    fast, slow = Counter(0.1), Counter(0.5, hold=True)
    rt.attach(fast, ["c0_feed_1", "c0_feed_2"])
    rt.attach(slow, ["c0_link"])
    rt.run(1.0)
    assert len(fast.calls) == pytest.approx(10, abs=1)
    assert len(slow.calls) == pytest.approx(2, abs=1)
    assert fast.calls[0][1] == ("c0_feed_1", "c0_feed_2")
    held = [a["speed"] for t, m, a in plant.applied if m == "c0_link"]
    assert held and set(held) == {1}  # returned None after the first call: the first action is re-applied
    with pytest.raises(ValueError, match="already"):
        rt.attach(Counter(1.0), ["c0_link"])


def test_attach_mid_run_resets_once():
    rt = Runtime(FakePlant(line(1)))
    first, late = Counter(0.1), Counter(0.1)
    rt.attach(first, ["c0_link"])
    rt.run(0.5)
    rt.attach(late, ["c0_feed_1"])
    rt.run(0.5)
    assert (first.resets, late.resets) == (1, 1)
    assert late.calls


def test_setpoint_reaches_observation_and_random_swap():
    layout = line(1)
    plant = FakePlant(layout)
    rt = Runtime(plant)
    robots = layout.select(kind="robot")
    rt.attach(RandomActions(seed=1), robots)  # the one line that swaps the robots' controller
    rt.ctx.setpoints[robots[0]] = {"pick": 7}
    seen = {}
    rt.bindings[0].controller.act = lambda obs, ctx: seen.update(obs) or None  # type: ignore[method-assign]
    rt.step()
    assert seen[robots[0]]["setpoint"] == {"pick": 7}


def test_pick_place_picks_a_moving_item_and_places_it():
    layout = line(1)
    plant = FakePlant(layout, belt_v=np.array([0.2, 0.0, 0.0]))
    plant.items[1] = ItemState(1, (-0.5, 0.0, 0.93), (1, 0, 0, 0), (0.26, 0.26, 0.26), 1.0, "c0_feed_1")
    rt = Runtime(plant)
    rid = layout.select(kind="robot")[0]
    pp = ScriptedPickPlace(speed=2.0)
    rt.attach(pp, [rid])
    rt.ctx.setpoints[rid] = {"pick": 1, "place": (0.0, 2.0, 1.07)}
    rt.run(6.0)
    assert pp.arms[rid].picks == 1
    assert plant.items[1].machine == "placed"
    assert np.linalg.norm(np.asarray(plant.items[1].position[:2]) - (0.0, 2.0)) < 0.05


def test_central_assigns_items_in_reach_and_routes():
    layout = branched(2, pick_cell(belt_speed=0.6))
    plant = FakePlant(layout)
    belt = layout.machine("c0_feed_1")
    (ax, ay), (bx, by) = belt.centreline()
    robot = layout.machine("c0_robot_1")
    s = along(belt, *robot.pose.xy)
    u = np.array([bx - ax, by - ay]) / np.hypot(bx - ax, by - ay)
    x, y = np.array([ax, ay]) + u * s
    plant.items[3] = ItemState(3, (x, y, 0.93), (1, 0, 0, 0), (0.26, 0.26, 0.26), 1.0, "c0_feed_1")
    rt = Runtime(plant)
    central = CentralController()
    rt.attach(central, layout.select(kind="diverter"))
    rt.step()
    assert rt.ctx.setpoints["c0_robot_1"]["pick"] == 3
    assert {a["route"] for t, m, a in plant.applied if m == "div_0"} <= {"straight", "branch_0"}
    assert central.plan is not None and central.plan.picks > 0
