"""Phase 7b acceptance: repair and fail modes, buffers, spares, central replanning, the plant-convention
preset, determinism. One JSON line per scenario.

OMNI_KIT_ACCEPT_EULA=YES python scripts/accept/phase7b.py [--quick] [--only NAME ...]
"""

import argparse
import itertools
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

TAG = "SCENARIO "
MIX = {"cube_box_21cm": 0.4, "cube_box_26cm": 0.4, "cube_box_42cm": 0.2}


@dataclass
class Sweep:
    """Swings every arm joint about home: the controller keeps commanding motion."""

    home: dict
    amp: float = 0.5
    freq: float = 4.0

    def spec(self):
        from isaac_cells.control import ControllerSpec

        return ControllerSpec(period=0.05)

    def reset(self, ctx) -> None:
        pass

    def act(self, obs, ctx):
        s = self.amp * math.sin(ctx.time * self.freq)
        return {m: {"joint_position": np.asarray(self.home[m]) + s} for m in obs}


def sim(layout, rate: float = 0.0, seed: int = 0, **sources):
    from isaac_cells.control import Runtime
    from isaac_cells.sim.builder import build
    from isaac_cells.sim.plant import SimPlant

    world = build(layout, seed=seed, item_mix=MIX, sources={"source": {"rate": rate, **sources}})
    world.start_belts()
    plant = SimPlant(world)
    return world, plant, Runtime(plant)


def repair() -> dict:
    """A frozen robot is locked out and restored on time; an active fault keeps the robot working."""
    from isaac_cells.faults import At, Fault, FaultInjector
    from isaac_cells.layout.generators import line

    world, plant, rt = sim(line(1))
    r1, r2 = world.select(kind="robot")
    rt.attach(Sweep({r: world.robots[r].model.home for r in (r1, r2)}), [r1, r2])
    faults = [
        At(Fault("joint_lock", r1, {"joints": [0]}, repair_time=3.0, fail_mode="freeze"), 1.0),
        At(Fault("joint_velocity_limit", r2, {"scale": 0.2}, repair_time=3.0, fail_mode="active"), 1.0),
    ]
    rt.add_faults(FaultInjector(faults))
    rt.run(1.0)
    hold = world.robots[r1].joint_positions().copy()
    rows: list[tuple[float, np.ndarray, np.ndarray, bool]] = []

    def log(r) -> None:
        rows.append(
            (
                world.time,
                world.robots[r1].joint_positions().copy(),
                world.robots[r2].joint_velocities().copy(),
                plant.locked(r1),
            )
        )

    rt.run(4.0, on_tick=log)
    stopping = float(np.max(np.abs(np.array([q for t, q, _, _ in rows if t < 1.5]) - hold)))
    settled = np.array([q for t, q, _, _ in rows if 1.5 <= t < 4.0 - 1e-6])  # after the arm has stopped
    motion = float(np.max(np.abs(settled - settled[0])))
    restored = min(t for t, _, _, locked in rows if not locked)
    moved = [t for t, q, _, _ in rows if t >= 4.0 and np.max(np.abs(q - hold)) > 0.02]
    limit = world.robots[r2]._max_vel * 0.2  # type: ignore[operator]
    qd = np.array([v for t, _, v, _ in rows if 1.2 <= t < 4.0])
    over = float(np.max(np.abs(qd) / limit))
    return {
        "stopping_excursion_rad": round(stopping, 4),
        "frozen_motion_rad": round(motion, 5),
        "restored_at_s": round(restored, 3),
        "moving_again_at_s": round(moved[0], 3) if moved else None,
        "active_peak_speed_over_limit": round(over, 3),
        "active_moved": bool(np.ptp(qd, axis=0).max() > 0.05),
        "pass": motion < 0.01 and restored <= 4.0 + 0.05 + 1e-6 and over <= 1.1 and bool(moved),
    }


def buffer(stop_s: float) -> dict:
    """Downstream stopped ``stop_s``: the 6-zone buffer fills to 6 without contact, blocks its feeder, and
    releases FIFO with nothing lost."""
    from isaac_cells.control import Runtime
    from isaac_cells.control.accumulation import ZeroPressureAccumulation
    from isaac_cells.faults import At, Fault, FaultInjector
    from isaac_cells.layout import machines as mk
    from isaac_cells.layout.builder import LayoutBuilder
    from isaac_cells.metrics import Metrics
    from isaac_cells.sim.builder import build
    from isaac_cells.sim.plant import SimPlant

    b = LayoutBuilder()
    b.add(mk.source("source", 0.9))
    b.attach(mk.conveyor("feed", 3.0, 0.9, speed=0.5), mk.ENTRY, "source", mk.EXIT)
    b.attach(mk.buffer("buf", 6, 0.6, 0.9, speed=0.5), mk.ENTRY, "feed", mk.EXIT)
    b.attach(mk.conveyor("out", 2.0, 0.9, speed=0.5), mk.ENTRY, "buf", mk.EXIT)
    b.attach(mk.sink("sink", 0.9), mk.ENTRY, "out", mk.EXIT)
    layout = b.build()
    world = build(layout, item_mix={"cube_box_26cm": 1.0}, sources={"source": {"rate": 20.0, "limit": 14}})
    world.start_belts()
    plant = SimPlant(world)
    rt = Runtime(plant)
    rt.attach(ZeroPressureAccumulation(), ["buf", "feed"])
    t_stop = 10.0
    rt.add_faults(FaultInjector([At(Fault("belt_stop", "out", repair_time=stop_s), t_stop)]))
    metrics = Metrics(layout, period=0.25)
    rt.run(t_stop + stop_s - 0.5, on_tick=lambda r: metrics.sample(plant))
    state = plant.state()
    on_buf = sorted((it for it in state.items.values() if it.machine == "buf"), key=lambda it: it.position[0])
    gaps = [
        b_.position[0] - a.position[0] - (a.size_m[0] + b_.size_m[0]) / 2
        for a, b_ in itertools.pairwise(on_buf)
    ]
    feed_waiting = any(it.machine == "feed" for it in state.items.values())
    feed_speed = world.belts["feed"].drive.speed
    rt.run(60.0, on_tick=lambda r: metrics.sample(plant))
    order = [a.record.item_id for a in world.sinks["sink"].arrivals]
    blocked = metrics.summary()["machines"].get("feed", {}).get("blocked", 0.0)
    return {
        "in_buffer": len(on_buf),
        "min_gap_m": round(min(gaps), 3) if gaps else None,
        "feeder_blocked": feed_waiting and feed_speed == 0.0,
        "feed_blocked_share": blocked,
        "sink": len(order),
        "spawned": world.sources["source"].spawned,
        "fifo": order == sorted(order),
        "lost": len(world.lost),
        "pass": len(on_buf) == 6
        and bool(gaps)
        and min(gaps) > 0.0
        and feed_waiting
        and feed_speed == 0.0
        and order == sorted(order)
        and len(order) == world.sources["source"].spawned
        and not world.lost
        and blocked > 0,
    }


def spare_run(fault: bool, t_fault: float, window: float, seed: int = 1) -> dict:
    from isaac_cells.baselines import plant_convention
    from isaac_cells.faults import At, Fault, FaultInjector
    from isaac_cells.layout.cells import pick_cell
    from isaac_cells.layout.generators import branched

    conv = plant_convention(branched(1, pick_cell(belt_speed=0.4, spares=(1,)), trunk_length=3.0), buffers=0)
    world, _, rt = sim(conv.layout, rate=10.0, seed=seed)
    conv.attach(rt)
    robot, spare = "c0_robot_1", "c0_robot_1_spare"
    repair_at = t_fault + 60.0 + window
    if fault:
        rt.add_faults(
            FaultInjector(
                [
                    At(
                        Fault(
                            "joint_lock",
                            robot,
                            {"joints": [0]},
                            repair_time=repair_at - t_fault,
                            fail_mode="freeze",
                        ),
                        t_fault,
                    )
                ]
            )
        )
    pp = conv.controllers[3][0]
    first_seen: list[float] = []

    def tick(r) -> None:
        if not first_seen and spare in pp.arms:  # type: ignore[attr-defined]
            first_seen.append(world.time)

    def placed() -> int:
        return sum(s.count for k, s in world.sinks.items() if "overflow" not in k)

    rt.run(t_fault + 60.0, on_tick=tick)
    before = placed()
    rt.run(window, on_tick=tick)
    rate = (placed() - before) / window
    rt.run(15.0, on_tick=tick)
    sw = next(s for s, _ in conv.supervisors if type(s).__name__ == "SpareSwitchover")
    return {
        "rate": rate,
        "first_seen": first_seen[0] if first_seen else None,
        "standby_at_end": spare in rt.ctx.standby,
        "log": [(round(t, 2), k) for t, k, _, _ in sw.log],  # type: ignore[attr-defined]
        "spare_picks": pp.arms[spare].picks if spare in pp.arms else 0,  # type: ignore[attr-defined]
    }


def spare(window: float) -> dict:
    """A covered robot freezes; the hot spare (5 s) takes over and throughput recovers."""
    t_fault = 40.0
    base = spare_run(False, t_fault, window)
    hit = spare_run(True, t_fault, window)
    ratio = hit["rate"] / base["rate"] if base["rate"] else 0.0
    switch_by = t_fault + 5.0 + 1.0 / 60.0 + 0.02
    return {
        "fault_free_per_min": round(base["rate"] * 60, 2),
        "with_spare_per_min": round(hit["rate"] * 60, 2),
        "ratio": round(ratio, 3),
        "spare_first_called_s": hit["first_seen"],
        "spare_never_called_fault_free": base["first_seen"] is None,
        "spare_picks": hit["spare_picks"],
        "switch_log": hit["log"],
        "standby_after_repair": hit["standby_at_end"],
        "pass": ratio >= 0.9
        and hit["first_seen"] is not None
        and hit["first_seen"] <= switch_by
        and base["first_seen"] is None
        and hit["standby_at_end"],
    }


def replanning() -> dict:
    """Fault-free splits are the max-flow splits; after a robot fault every affected setpoint changes within
    the detection delay plus a period, and the removed cell receives no items until repair."""
    from isaac_cells.baselines import plant_convention
    from isaac_cells.control.flow import max_flow
    from isaac_cells.control.supervisors import CentralReplanner
    from isaac_cells.faults import At, Fault, FaultInjector
    from isaac_cells.layout.cells import pick_cell
    from isaac_cells.layout.generators import branched

    conv = plant_convention(branched(2, pick_cell(n_robots=1, belt_speed=0.4), trunk_length=3.0), buffers=0)
    world, plant, rt = sim(conv.layout, rate=10.0)
    conv.attach(rt)
    rep = next(s for s, _ in conv.supervisors if isinstance(s, CentralReplanner))
    t_fault, repair_s, delay, period = 30.0, 60.0, rep.detection_delay, rep.period
    robot = "c0_robot_1"
    rt.add_faults(
        FaultInjector(
            [
                At(
                    Fault("joint_lock", robot, {"joints": [0]}, repair_time=repair_s, fail_mode="freeze"),
                    t_fault,
                )
            ]
        )
    )
    entered: dict[int, float] = {}

    def tick(r) -> None:
        if round(world.time * 60) % 15:
            return
        for it in plant.state().items.values():
            if it.machine == "c0_link" and it.item_id not in entered:
                entered[it.item_id] = world.time

    rt.run(t_fault + repair_s + 10.0, on_tick=tick)
    sat = max_flow(conv.layout, {"source": 1e3})
    expect = {d: sat.split(conv.layout, d) for d in world.diverters}
    fault_free = next(sp for t, sp in rep.history if t < t_fault)
    splits_ok = all(
        all(abs(fault_free[d]["split"][e] - v) < 1e-9 for e, v in expect[d].items()) for d in expect
    )
    first_after = {}
    for t, sp in rep.history:
        if t >= t_fault:
            for mid, v in sp.items():
                if mid not in first_after and v != fault_free.get(mid):
                    first_after[mid] = t
    changed_by = max(first_after.values()) if first_after else math.inf
    detect = t_fault + delay
    settle = detect + 4.0  # items past div_0 when the split changed still arrive
    leaked = [t for t in entered.values() if settle <= t < t_fault + repair_s]
    return {
        "fault_free_splits_match": splits_ok,
        "changed": sorted(first_after),
        "changed_by_s": round(changed_by, 2),
        "deadline_s": t_fault + delay + period,
        "items_into_removed_cell": len(leaked),
        "items_into_cell_after_repair": len([t for t in entered.values() if t >= t_fault + repair_s]),
        "pass": splits_ok
        and {"div_0", robot} <= set(first_after)
        and changed_by <= t_fault + delay + period
        and not leaked,
    }


def preset(n_branches: int, seconds: float, ablate_s: float) -> dict:
    """plant_convention with random faults and repairs; then every part switched off in turn."""
    from isaac_cells.baselines import plant_convention
    from isaac_cells.layout.cells import pick_cell
    from isaac_cells.layout.generators import branched
    from isaac_cells.metrics import Metrics

    def run(seconds: float, **parts) -> dict:
        conv = plant_convention(
            branched(n_branches, pick_cell(belt_speed=0.4, spares=(1,)), trunk_length=3.0), **parts
        )
        world, plant, rt = sim(conv.layout, rate=8.0 * n_branches, seed=7)
        conv.attach(rt)
        rt.add_faults(conv.random_faults(share=0.1, mean_repair=30.0, seed=7, kinds=("robot", "conveyor")))
        metrics = Metrics(conv.layout, period=1.0)
        t0 = time.perf_counter()
        rt.run(seconds, on_tick=lambda r: metrics.sample(plant))
        kinds = [e.kind for e in rt.ctx.events.history]
        s = metrics.summary()
        return {
            "sim_s": seconds,
            "rtf": round(seconds / (time.perf_counter() - t0), 2),
            "per_min": s["delivered_per_min"],
            "overflow_per_min": s["overflow_per_min"],
            "faults": kinds.count("fault"),
            "repairs": kinds.count("repair"),
            "switchovers": kinds.count("switchover"),
            "lost": len(world.lost),
            "spawned": world.sources["source"].spawned,
            "balance": world.balance().as_dict(),
            "lost_near": dict(Counter(loss.near for loss in world.lost)),
        }

    full = run(seconds)
    ablations = {
        name: run(ablate_s, **parts)
        for name, parts in {
            "no_buffers": {"buffers": 0},
            "no_spares": {"spares": False},
            "no_replanning": {"replanning": False},
            "active_mode": {"fail_mode": "active"},
        }.items()
    }
    return {
        "branches": n_branches,
        "full": full,
        "ablations": ablations,
        "pass": full["faults"] > 0
        and full["repairs"] > 0
        and full["per_min"] > 0
        and all(a["spawned"] > 0 for a in ablations.values())
        and all(r["balance"]["ok"] for r in (full, *ablations.values())),
    }


def determinism(seconds: float) -> dict:
    """Same seed: same fault, repair, switchover and setpoint sequence."""
    from isaac_cells.baselines import plant_convention
    from isaac_cells.control.supervisors import CentralReplanner
    from isaac_cells.layout.cells import pick_cell
    from isaac_cells.layout.generators import branched

    def run() -> tuple:
        conv = plant_convention(branched(2, pick_cell(belt_speed=0.4, spares=(1,)), trunk_length=3.0), seed=5)
        _, _, rt = sim(conv.layout, rate=12.0, seed=5)
        conv.attach(rt)
        rt.add_faults(conv.random_faults(share=0.3, mean_repair=8.0, seed=5))
        rt.run(seconds)
        rep = next(s for s, _ in conv.supervisors if isinstance(s, CentralReplanner))
        events = [(e.kind, e.machine, round(e.time, 4)) for e in rt.ctx.events.history]
        return events, json.dumps(rep.history, sort_keys=True, default=str)

    (ea, pa), (eb, pb) = run(), run()
    return {
        "events": len(ea),
        "kinds": sorted({k for k, *_ in ea}),
        "same_events": ea == eb,
        "same_setpoints": pa == pb,
        "pass": ea == eb and pa == pb and len(ea) > 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    from isaac_cells.sim import launch

    launch(headless=True)
    q = args.quick
    scenarios: dict[str, Callable[[], dict]] = {
        "repair": repair,
        "buffer": lambda: buffer(30.0),
        "spare": lambda: spare(60.0 if q else 120.0),
        "replanning": replanning,
        "preset": lambda: preset(2, 150.0, 15.0) if q else preset(8, 600.0, 60.0),
        "determinism": lambda: determinism(30.0 if q else 60.0),
    }
    ok = True
    for name, fn in scenarios.items():
        if args.only and name not in args.only:
            continue
        t0 = time.perf_counter()
        try:
            out = fn()
        except Exception as e:  # report and keep going
            import traceback

            traceback.print_exc()
            out = {"error": f"{type(e).__name__}: {e}", "pass": False}
        out = {"name": name, **out, "wall_s_total": round(time.perf_counter() - t0, 1)}
        ok &= bool(out["pass"])
        print(TAG + json.dumps(out, default=str), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
