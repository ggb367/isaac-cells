"""Measure pick cycles in Isaac Sim: seconds per phase, grip failures, joint speeds and accelerations reached.

    python scripts/measure_picks.py --cell pile --out out/picks/pile.jsonl [--seconds 300] [--seed 0]
        [--tool-speed 1.2] [--joint-speed 120,120,150,210,210,210]   (deg/s; default: the asset's limits)

``--cell pile`` dumps ``--count`` parcels into a pile cell's bin and lets both robots pick from it;
``--cell belt`` feeds a pick cell's belt at ``--rate`` items/s, more than the robots take, so they never
wait for supply.
Writes one row per pick cycle (``kind: cycle``), one per robot with joint speed and acceleration peaks
(``kind: joints``), and a summary row with every setting (``kind: summary``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
ap.add_argument("--cell", choices=("pile", "belt"), required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seconds", type=float, default=300.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--count", type=int, default=100, help="pile: parcels dumped")
ap.add_argument("--settle", type=float, default=25.0, help="pile: seconds the dump runs before picking")
ap.add_argument("--rate", type=float, default=1.0, help="belt: items per second")
ap.add_argument("--tool-speed", type=float, default=None, help="tool speed limit, m/s (default: follower's)")
ap.add_argument("--descend-speed", type=float, default=None, help="m/s (default: follower's)")
ap.add_argument("--joint-speed", default=None, help="arm joint speed limits, deg/s, comma separated")
ap.add_argument("--pool", type=int, default=32)
ap.add_argument("--diagnose-every", type=float, default=0.5, help="seconds between idle diagnoses (0: off)")
a = ap.parse_args()
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)

from isaac_cells.sim import launch  # noqa: E402

launch(headless=True)

from isaac_cells.control import Runtime  # noqa: E402
from isaac_cells.control.followers.setpoints import LocalPickPlace  # noqa: E402
from isaac_cells.items.catalog import PARCEL_MIX  # noqa: E402
from isaac_cells.layout.cells import pick_cell, pile_cell  # noqa: E402
from isaac_cells.layout.generators import line  # noqa: E402
from isaac_cells.metrics import PickCycleLog  # noqa: E402
from isaac_cells.sim.builder import build  # noqa: E402
from isaac_cells.sim.config import SimConfig  # noqa: E402
from isaac_cells.sim.machines.chain import check, read_chain  # noqa: E402
from isaac_cells.sim.plant import SimPlant  # noqa: E402

cfg = SimConfig(item_pool_size=a.pool)
if a.cell == "pile":
    layout = line(1, pile_cell())
    world = build(layout, cfg, seed=a.seed, item_mix=PARCEL_MIX, sources={"source": {"rate": 0.0}},
                  dumps={"pile": {"bin": "c0_bin", "count": a.count, "mix": PARCEL_MIX}})
else:
    layout = line(1, pick_cell())
    world = build(layout, cfg, seed=a.seed, item_mix=PARCEL_MIX, sources={"source": {"rate": a.rate}})
world.start_belts()
pool = world.pool
assert pool is not None
plant = SimPlant(world)
rt = Runtime(plant)
robots = world.select(kind="robot")
if a.cell == "pile":
    rt.run(a.settle)

picker = LocalPickPlace()
if a.tool_speed is not None:
    picker.speed = a.tool_speed
if a.descend_speed is not None:
    picker.descend_speed = a.descend_speed
rt.attach(picker, robots)
rt.run(0.1)  # robots started: their physics views exist
def max_vel(r: str) -> np.ndarray:
    rb = world.robots[r]
    return rb.articulation.get_dof_max_velocities(dof_indices=rb._arm).numpy()[0]


asset_vel = {r: max_vel(r) for r in robots}
if a.joint_speed is not None:
    v = np.radians([float(x) for x in a.joint_speed.split(",")])
    for r in robots:
        world.robots[r].articulation.set_dof_max_velocities(v[None], dof_indices=world.robots[r]._arm)
limit = {r: max_vel(r) for r in robots}

chains = {r: read_chain(world.robots[r], world.stage) for r in robots}
fk_error = {r: check(chains[r], world.robots[r]) for r in robots}
home = {r: np.array(world.robots[r].model.home) for r in robots}
# idle diagnosis: each sample of an idle robot is charged to one cause, the best for any item it could really
# reach (a kinematic solution with the cup along the face normal, inside the joint limits; collisions ignored)
PRIORITY = ("pickable", "covered", "skipped", "taken", "tilted", "outside_reach", "short_window", "placed",
            "not_on_pick_machine")
idle_s: dict[str, dict[str, float]] = {r: {} for r in robots}
reach_cache: dict[tuple, bool] = {}
seen: dict[int, set[tuple[str, str]]] = {}  # item -> (robot, reason), while reachable and the robot idle
reach_vs_rule: dict[str, int] = {}  # the robot's own reach rule against the kinematic test
next_diag = [0.0]


def really_reachable(r: str, iid: int, it: dict) -> bool:
    top, n = np.asarray(it["top"], float), np.asarray(it.get("normal", (0.0, 0.0, 1.0)), float)
    key = (r, iid, *np.round(top, 2), *np.round(n, 1))
    if key not in reach_cache:
        rb = world.robots[r]
        lo, hi = rb.effective_limits()
        h = home[r]
        seeds = [rb.joint_positions(), h, h * [1, 1, -1, 1, 1, 1], h + np.array([0, 0.6, -0.9, 0.3, 0, 0])]
        reach_cache[key] = chains[r].reach(top, -n, lo, hi, seeds, iters=120).q is not None
    return reach_cache[key]


observed: set[int] = set()


def diagnose(t: float) -> None:
    for r in robots:
        obs = plant.observe(r)
        observed.update(int(i) for i in obs.get("items", {}))
        if picker.arms[r].phase != "idle":
            continue
        why = picker.explain(r, obs, layout)
        best = "no_item_observed" if not why else "nothing_really_reachable"
        for iid, reason in why.items():
            if reason in ("placed", "not_on_pick_machine"):
                continue
            ok = really_reachable(r, iid, obs["items"][iid])
            k = f"rule_{'in' if reason != 'outside_reach' else 'out'}_kinematic_{'in' if ok else 'out'}"
            reach_vs_rule[k] = reach_vs_rule.get(k, 0) + 1
            if not ok:
                continue
            seen.setdefault(iid, set()).add((r, reason))
            if best in PRIORITY and PRIORITY.index(best) <= PRIORITY.index(reason):
                continue
            best = reason
        idle_s[r][best] = idle_s[r].get(best, 0.0) + a.diagnose_every


log = PickCycleLog()
peak_v = {r: np.zeros(len(limit[r])) for r in robots}
peak_a = {r: np.zeros(len(limit[r])) for r in robots}
at_limit = {r: np.zeros(len(limit[r])) for r in robots}
prev: dict[str, tuple[float, np.ndarray]] = {}
ticks = [0]
masses: dict[int, float] = {}


def tick(_rt: object) -> None:
    t = world.time
    ticks[0] += 1
    for r in robots:
        arm = picker.arms[r]
        log.update(t, r, arm.phase, arm.item, arm.picks, len(arm.placed), arm.aborts)
        if arm.item is not None and arm.item not in masses:
            assert pool is not None
            for s in pool.active():
                rec = pool.records[s]
                if rec is not None and rec.item_id == arm.item:
                    masses[arm.item] = float(rec.spec.mass_kg)
        qd = world.robots[r].joint_velocities()
        peak_v[r] = np.maximum(peak_v[r], np.abs(qd))
        at_limit[r] += np.abs(qd) > 0.95 * limit[r]
        if r in prev and t > prev[r][0]:
            peak_a[r] = np.maximum(peak_a[r], np.abs(qd - prev[r][1]) / (t - prev[r][0]))
        prev[r] = (t, qd)
        if ticks[0] % 600 == 0:
            fk_error[r] = max(fk_error[r], check(chains[r], world.robots[r]))
    if a.diagnose_every > 0 and t >= next_diag[0]:
        next_diag[0] = t + a.diagnose_every
        diagnose(t)


wall = time.perf_counter()
start = world.time
rt.run(a.seconds, on_tick=tick)
log.finish(world.time)
with out.open("w") as f:
    for row in log.rows():
        f.write(json.dumps({"kind": "cycle", **row, "mass_kg": masses.get(row["item"])}) + "\n")
    for r in robots:
        f.write(json.dumps({"kind": "joints", "robot": r,
                            "asset_limit_deg_s": np.degrees(asset_vel[r]).round(1).tolist(),
                            "limit_deg_s": np.degrees(limit[r]).round(1).tolist(),
                            "peak_deg_s": np.degrees(peak_v[r]).round(1).tolist(),
                            "share_of_time_at_limit": (at_limit[r] / max(ticks[0], 1)).round(3).tolist(),
                            "peak_accel_deg_s2": np.degrees(peak_a[r]).round(0).tolist()}) + "\n")
    for r in robots:
        busy = sum((c.end if c.end is not None else world.time) - max(c.start, start) for c in log.cycles
                   if c.robot == r)
        gave_up: dict[str, int] = {}
        for c in log.cycles:
            if c.robot == r and c.outcome in ("grip_failed", "dropped"):
                k = f"{c.outcome}_in_{c.gave_up_in}"
                gave_up[k] = gave_up.get(k, 0) + 1
        f.write(json.dumps({"kind": "idle", "robot": r, "busy_s": busy, "idle_s": a.seconds - busy,
                            "failed_cycles": gave_up, "sampled_idle_s_by_cause": idle_s[r],
                            "fk_check_max_m": fk_error[r]}) + "\n")
    left = {int(rec.item_id) for s in pool.active() if (rec := pool.records[s]) is not None}
    for iid in sorted(observed):
        causes = sorted({c for _, c in seen.get(iid, set())})
        f.write(json.dumps({"kind": "item", "item": iid, "still_in_cell": iid in left,
                            "placed": any(iid in x.placed for x in picker.arms.values()),
                            "reachable_while_a_robot_idle_refused_because": causes}) + "\n")
    f.write(json.dumps({"kind": "summary", "cell": a.cell, "seed": a.seed, "seconds": a.seconds,
                        "count": a.count, "rate": a.rate, "tool_speed": picker.speed,
                        "descend_speed": picker.descend_speed, "settle": picker.settle,
                        "timeout": picker.timeout,
                        "physics_dt": cfg.physics_dt, "control_period": picker.period,
                        "placed_per_min": sum(len(x.placed) for x in picker.arms.values()) / (a.seconds / 60),
                        "wall_s": round(time.perf_counter() - wall, 1), "sim_start": start,
                        "balance": world.balance().as_dict(), "reach_rule_vs_kinematic": reach_vs_rule,
                        "longest_phase_s": max((max(c.phases.values(), default=0.0) for c in log.cycles),
                                                default=0.0),
                        **log.summary()}) + "\n")
print("MEASURE_DONE", out, flush=True)
