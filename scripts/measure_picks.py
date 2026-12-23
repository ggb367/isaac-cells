"""Measure pick cycles in Isaac Sim: seconds per phase, grip failures, joint speeds and accelerations reached.

    python scripts/measure_picks.py --cell pile --out out/picks/pile.jsonl [--seconds 300] [--seed 0]
        [--tool-speed 1.2] [--joint-speed 120,120,150,210,210,210]   (deg/s; default: the asset's limits)

``--cell pile`` dumps ``--count`` parcels into a pile cell's bin and lets both robots pick from it;
``--cell belt`` feeds a pick cell's belt at ``--rate`` items/min, more than the robots take, so they never
wait for supply.
Writes one row per pick cycle (``kind: cycle``), one per robot with joint speed and acceleration peaks
(``kind: joints``), and a summary row with every setting (``kind: summary``).
"""

from __future__ import annotations

import argparse
import dataclasses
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
ap.add_argument("--rate", type=float, default=40.0, help="belt: items per minute")
ap.add_argument("--tool-speed", type=float, default=None, help="tool speed limit, m/s (default: follower's)")
ap.add_argument("--descend-speed", type=float, default=None, help="m/s (default: follower's)")
ap.add_argument("--joint-speed", default=None, help="arm joint speed limits, deg/s, comma separated")
ap.add_argument("--pool", type=int, default=32)
ap.add_argument("--snap", action="store_true", help="save a picture of each stalled or failed pick")
ap.add_argument("--turn", default=None, help="base swing rule, a key of TURNS (default: the follower's)")
ap.add_argument(
    "--tool-offset",
    type=float,
    default=None,
    help="suction tool length (m) past the flange, along its outward axis (default: the robot's)",
)
ap.add_argument("--robot-gap", type=float, default=None, help="pile cell: bin wall to robot base (m)")
ap.add_argument("--contacts", action="store_true", help="record what each robot link touches")
ap.add_argument("--lean-deg", type=float, default=None, help="bins: most the cup leans off a wall (deg)")
ap.add_argument("--lean-within", type=float, default=None, help="bins: wall distance that starts a lean (m)")
ap.add_argument(
    "--fault",
    default="none",
    choices=["none", "reduced_1", "locked_1", "deft"],
    help="joint fault at the start, as in DEFT: one joint range+velocity reduced, one locked, or DEFT's mix",
)
ap.add_argument("--fault-robots", type=int, default=1, help="how many robots get the fault (first ones)")
ap.add_argument("--fault-seed", type=int, default=0, help="seed of the sampled fault")
ap.add_argument("--kinematic-choice", action="store_true", help="robots skip items their arm cannot reach")
ap.add_argument("--mount", type=float, default=None, help="robot pedestal height (m)")
ap.add_argument("--diagnose-every", type=float, default=0.5, help="seconds between idle diagnoses (0: off)")
a = ap.parse_args()
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)

from isaac_cells.sim import launch  # noqa: E402

launch(headless=True)

from isaac_cells.control import Runtime  # noqa: E402
from isaac_cells.control.followers.setpoints import LocalPickPlace  # noqa: E402
from isaac_cells.items.catalog import PARCEL_MIX  # noqa: E402
from isaac_cells.layout.cells import PickCellGeometry, PileCellGeometry, pick_cell, pile_cell  # noqa: E402
from isaac_cells.layout.generators import line  # noqa: E402
from isaac_cells.metrics import PickCycleLog  # noqa: E402
from isaac_cells.sim.builder import build  # noqa: E402
from isaac_cells.sim.config import SimConfig  # noqa: E402
from isaac_cells.sim.machines.chain import check, read_chain  # noqa: E402
from isaac_cells.sim.plant import SimPlant  # noqa: E402
from isaac_cells.spatial import quat_to_matrix  # noqa: E402

robot = "ur20"
if a.tool_offset is not None:  # a cup on an extension: the flange stays this far off the face
    from isaac_cells.robots import ROBOTS

    robot = f"ur20_tool_{a.tool_offset:g}"
    ROBOTS.add(robot, dataclasses.replace(ROBOTS["ur20"], name=robot, tool_offset=(a.tool_offset, 0.0, 0.0)))
cfg = SimConfig(item_pool_size=a.pool)
if a.cell == "pile":
    pg = PileCellGeometry()
    pg = dataclasses.replace(
        pg,
        robot_mount=pg.robot_mount if a.mount is None else a.mount,
        robot_gap=pg.robot_gap if a.robot_gap is None else a.robot_gap,
    )
    layout = line(1, pile_cell(robot=robot, geometry=pg))
    world = build(
        layout,
        cfg,
        seed=a.seed,
        item_mix=PARCEL_MIX,
        sources={"source": {"rate": 0.0}},
        dumps={"pile": {"bin": "c0_bin", "count": a.count, "mix": PARCEL_MIX}},
    )
else:
    layout = line(1, pick_cell(robot=robot, geometry=PickCellGeometry(robot_mount=a.mount)))
    world = build(layout, cfg, seed=a.seed, item_mix=PARCEL_MIX, sources={"source": {"rate": a.rate}})
contact_hits: dict[str, dict[tuple[str, str], float]] = {}  # robot: (link, other collider): last time
link_owner: dict[str, str] = {}
if a.contacts:  # PhysX contact reports on every robot link (omni.physx immediate contact report API)
    from pxr import PhysxSchema, Usd, UsdPhysics

    for rid, rb in world.robots.items():
        contact_hits[rid] = {}
        for prim in Usd.PrimRange(world.stage.GetPrimAtPath(rb.path)):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
                link_owner[str(prim.GetPath())] = rid
world.start_belts()
pool = world.pool
assert pool is not None
plant = SimPlant(world)
rt = Runtime(plant)
robots = world.select(kind="robot")
if a.cell == "pile":
    rt.run(a.settle)

cams: dict = {}
if a.snap:
    import dataclasses as _dc

    from isaac_cells.sim.render import VideoCamera, add_lights

    add_lights(world.stage)
    world.cfg = _dc.replace(world.cfg, step_mode="app")
    cams["cam"] = VideoCamera(world.stage, (0, 0, 3), (0, 0, 0), resolution=(960, 720), name="Snap")

picker = LocalPickPlace()
if a.tool_speed is not None:
    picker.speed = a.tool_speed
if a.descend_speed is not None:
    picker.descend_speed = a.descend_speed
if a.turn is not None:
    picker.turn = a.turn
if a.lean_deg is not None:
    picker.lean_deg = a.lean_deg
if a.lean_within is not None:
    picker.lean_within = a.lean_within
rt.attach(picker, robots)
rt.run(0.1)  # robots started: their physics views exist
faults: dict[str, dict] = {}
if a.fault != "none":
    from isaac_cells.faults import FAULT_MODELS, deft

    frng = np.random.default_rng(a.fault_seed)
    kw = {
        "reduced_1": {"count": 1, "kinds": ["range_velocity"]},
        "locked_1": {"count": 1, "kinds": ["locked"]},
        "deft": {"kinds": ["locked", "range", "velocity"]},
    }[a.fault]
    for r in robots[: a.fault_robots]:
        lo, hi = world.robots[r].joint_limits()
        p = {"n": len(lo), **deft.sample(frng, lo, hi, **kw)}
        faults[r] = p
        plant.set_faults(r, FAULT_MODELS["joint_fault"](p))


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
# the tool axis that points out of the flange: the one pointing down at home ("tool pointing down")
out_axis = {r: int(np.argmin(chains[r].fk(home[r])[2, :3])) for r in robots}
if a.kinematic_choice:  # the robots choose only items their arm reaches within its current (faulted) limits
    picker.reach_chains = {r: (chains[r], out_axis[r]) for r in robots}
# idle diagnosis: each sample of an idle robot is charged to one cause, the best for any item it could really
# reach (a kinematic solution with the cup along the face normal, inside the joint limits; collisions ignored)
PRIORITY = (
    "pickable",
    "covered",
    "skipped",
    "taken",
    "tilted",
    "kinematically_out",
    "outside_reach",
    "short_window",
    "placed",
    "not_on_pick_machine",
)
idle_s: dict[str, dict[str, float]] = {r: {} for r in robots}
reach_cache: dict[tuple, bool] = {}
seen: dict[int, set[tuple[str, str]]] = {}  # item -> (robot, reason), while reachable and the robot idle
reach_vs_rule: dict[str, int] = {}  # the robot's own reach rule against the kinematic test
next_diag = [0.0]


def reach_face(r: str, it: dict):
    """Kinematic reach of an item's top face, cup square on; seed 0 is the robot's current posture."""
    top, n = np.asarray(it["top"], float), np.asarray(it.get("normal", (0.0, 0.0, 1.0)), float)
    rb = world.robots[r]
    lo, hi = rb.effective_limits()
    h = home[r]
    seeds = [
        rb.joint_positions(),
        h,
        h * [1, 1, -1, 1, 1, 1],
        h + np.array([0, 0.6, -0.9, 0.3, 0, 0]),
        h + np.array([0, 0.9, -1.8, 0.9, 0, 0]),
        h + np.array([0, -0.5, 0.8, -0.3, 0, 0]),
    ]
    return chains[r].reach(top, -n, lo, hi, seeds, axis=out_axis[r], iters=120)


def really_reachable(r: str, iid: int, it: dict) -> bool:
    top, n = np.asarray(it["top"], float), np.asarray(it.get("normal", (0.0, 0.0, 1.0)), float)
    key = (r, iid, *np.round(top, 2), *np.round(n, 1))
    if key not in reach_cache:
        reach_cache[key] = reach_face(r, it).q is not None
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
# base joint per cycle: travel (rad) per phase, and the net turn from the pick to the place
base: dict[int, dict] = {}
last_q0: dict[str, float] = {}
peak_v = {r: np.zeros(len(limit[r])) for r in robots}
peak_a = {r: np.zeros(len(limit[r])) for r in robots}
at_limit = {r: np.zeros(len(limit[r])) for r in robots}
prev: dict[str, tuple[float, np.ndarray]] = {}
ticks = [0]
masses: dict[int, float] = {}


aborts_seen: dict[str, int] = {}
failures: list[dict] = []


def record_failure(r: str, phase_before: str, kind: str = "failure") -> None:
    """Where the tool was against its target and the item's top face when the robot gave up."""
    arm, rb = picker.arms[r], world.robots[r]
    it = plant.observe(r).get("items", {}).get(arm.item)
    tool = rb.tool_pose()
    touching = [
        {"link": k[0], "other": k[1]} for k, at in contact_hits.get(r, {}).items() if world.time - at < 0.5
    ]
    row: dict = {
        "kind": kind,
        "t": world.time,
        "touching": touching,
        "robot": r,
        "item": arm.item,
        "phase": phase_before,
        "tool": tool.p.round(4).tolist(),
        "tool_out_axis": quat_to_matrix(tool.q)[:, out_axis[r]].round(3).tolist(),
        "target": None if arm.target is None else np.round(arm.target, 4).tolist(),
    }
    if it is not None and arm.item is not None:
        top, n = np.asarray(it["top"], float), np.asarray(it.get("normal", (0, 0, 1)), float)
        row |= {
            "item_top": top.round(4).tolist(),
            "normal": n.round(3).tolist(),
            "flat": it.get("flat"),
            "tool_above_face_m": float((tool.p - top) @ n),
            "tool_off_centre_m": float(np.linalg.norm((tool.p - top) - ((tool.p - top) @ n) * n)),
            "half_size_m": (np.asarray(it["size"]) / 2).round(3).tolist(),
            "reached_from_seed": (res := reach_face(r, it)).seed,
            "face_reachable": res.q is not None,
            "solution_q": None if res.q is None else res.q.round(3).tolist(),
            "covered_now": picker._covered(int(arm.item), it, plant.observe(r)["items"]),
        }
    if arm.target is not None:
        row["tool_to_target_m"] = float(np.linalg.norm(tool.p - np.asarray(arm.target)))
    q, (lo, hi) = rb.joint_positions(), rb.effective_limits()
    art, ix = rb.articulation, rb._arm
    stiff, damp = (x.numpy()[0] for x in art.get_dof_gains(dof_indices=ix))
    row |= {
        "q": q.round(3).tolist(),
        "limit_margin_rad": np.minimum(q - lo, hi - q).round(3).tolist(),
        "q_target": art.get_dof_position_targets(dof_indices=ix).numpy()[0].round(3).tolist(),
        "effort": art.get_dof_projected_joint_forces(dof_indices=ix).numpy()[0].round(1).tolist(),
        "gravity_effort": art.get_dof_gravity_compensation_forces(dof_indices=ix)
        .numpy()[0]
        .round(1)
        .tolist(),
        "max_effort": art.get_dof_max_efforts(dof_indices=ix).numpy()[0].round(1).tolist(),
        "stiffness": stiff.round(1).tolist(),
        "damping": damp.round(1).tolist(),
    }
    # other items whose top lies under the tool, higher than the target: something in the way
    under = []
    for jid, o in plant.observe(r).get("items", {}).items():
        if jid == arm.item:
            continue
        top_o = np.asarray(o["top"], float)
        reach_xy = float(np.linalg.norm(np.asarray(o["size"])[:2])) / 2 + 0.05
        near = np.linalg.norm(top_o[:2] - tool.p[:2]) < reach_xy
        if near and row.get("target") and top_o[2] > row["target"][2]:
            under.append({"item": int(jid), "top_z": round(float(top_o[2]), 3)})
    row["higher_items_near_tool"] = under
    row["arm_near"] = arm_clearance(r)
    if arm.place is not None:
        row["place"] = np.round(arm.place, 4).tolist()
        row["tool_to_place_xy_m"] = float(np.linalg.norm(tool.p[:2] - np.asarray(arm.place)[:2]))
    row["held"] = plant.item_id(rb.gripper.holding) if rb.gripper is not None else None
    if cams:  # pictures are taken a few ticks later, once the camera has rendered the new view
        base_p = np.array([world.layout.machine(r).pose.x, world.layout.machine(r).pose.y, 1.4])
        side = float(np.sign(base_p[1]) or 1.0)
        views = [
            ("side", base_p + np.array([2.4, side * 1.6, 1.0])),
            ("front", base_p + np.array([0, side * 2.6, 0.6])),
        ]
        pending.append({"row": row, "r": r, "views": views, "wait": 0, "aim": tool.p.copy()})
    failures.append(row)


LINKS = ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3")


def arm_clearance(r: str) -> list[dict]:
    """Per arm segment (joint to next joint): the nearest item box, its gap (m), and the lowest point."""
    assert pool is not None
    fr = chains[r].frames(world.robots[r].joint_positions())
    pts = [f[:3, 3] for f in fr]
    pos, quat = pool.poses()
    act = list(pool.active())
    rot = [quat_to_matrix(quat[k]) for k in act]
    half = [np.asarray(pool.size_m[k], float) / 2 for k in act]
    out = []
    for i in range(len(pts) - 1):
        seg = [pts[i] + (pts[i + 1] - pts[i]) * u for u in np.linspace(0, 1, 8)]
        best = (np.inf, None)
        for k, rk, hk in zip(act, rot, half, strict=True):
            for p in seg:
                d = float(np.linalg.norm(np.maximum(np.abs(rk.T @ (p - pos[k])) - hk, 0.0)))
                if d < best[0]:
                    rec = pool.records[k]
                    best = (d, None if rec is None else int(rec.item_id))
        low = min(float(p[2]) for p in seg)
        out.append(
            {
                "segment": LINKS[i] if i < len(LINKS) else f"seg{i}",
                "nearest_item": best[1],
                "item_gap_m": round(best[0], 3),
                "lowest_z": round(low, 3),
            }
        )
    return out


prev_phase: dict[str, str] = {}
stuck_seen: set[int] = set()
pending: list[dict] = []


def take_pictures() -> None:
    """Advance the oldest picture request: aim, wait three ticks for the render, save, next view."""
    if not pending:
        return
    import cv2

    job, cam = pending[0], cams["cam"]
    name, eye = job["views"][0]
    if job["wait"] == 0:
        cam.look_at(eye, job["aim"])
    job["wait"] += 1
    if job["wait"] < 4:
        return
    img = cam.frame()
    if img is not None:
        f = out.parent / f"{out.stem}_{job['row']['kind']}_{job['row']['t']:07.2f}_{job['r']}_{name}.png"
        cv2.imwrite(str(f), img[..., ::-1])
        job["row"].setdefault("pictures", []).append(f.name)
    job["views"].pop(0)
    job["wait"] = 0
    if not job["views"]:
        pending.pop(0)


def read_contacts(t: float) -> None:
    """Remember, per robot, which collider each of its links touched last and when."""
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    headers, _ = get_physx_simulation_interface().get_contact_report()[:2]
    for h in headers:
        a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
        a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
        c0 = str(PhysicsSchemaTools.intToSdfPath(h.collider0))
        c1 = str(PhysicsSchemaTools.intToSdfPath(h.collider1))
        for mine, other in ((a0, c1), (a1, c0)):
            if mine in link_owner:
                contact_hits[link_owner[mine]][(mine.rsplit("/", 1)[-1], other)] = t


def tick(_rt: object) -> None:
    t = world.time
    if a.contacts:
        read_contacts(t)
    ticks[0] += 1
    if cams:
        take_pictures()
    for r in robots:
        arm = picker.arms[r]
        if arm.aborts > aborts_seen.get(r, arm.aborts):
            record_failure(r, prev_phase.get(r, "?"))
        aborts_seen[r], prev_phase[r] = arm.aborts, arm.phase
        cyc = log._tracks[r].cycle if r in log._tracks else None
        if cyc is not None and t - arm.since > 10.0 and id(cyc) not in stuck_seen:
            stuck_seen.add(id(cyc))
            record_failure(r, arm.phase, kind="stuck")
        log.update(t, r, arm.phase, arm.item, arm.picks, len(arm.placed), arm.aborts)
        if arm.item is not None and arm.item not in masses:
            assert pool is not None
            for s in pool.active():
                rec = pool.records[s]
                if rec is not None and rec.item_id == arm.item:
                    masses[arm.item] = float(rec.spec.mass_kg)
        q0 = float(world.robots[r].joint_positions()[0])
        cyc = log._tracks[r].cycle
        if cyc is not None and r in last_q0:
            b = base.setdefault(id(cyc), {"travel": {}, "lift_q0": None, "release_q0": None})
            b["travel"][arm.phase] = b["travel"].get(arm.phase, 0.0) + abs(q0 - last_q0[r])
            if arm.phase == "descend" and "pick_top" not in b and arm.item is not None:
                it = plant.observe(r)["items"].get(arm.item)  # where the cup goes down, once per cycle
                if it is not None:
                    top, spec = np.asarray(it["top"], float), layout.machine(r)
                    b["pick_top"] = top.round(3).tolist()
                    d = float(np.hypot(top[0] - spec.pose.x, top[1] - spec.pose.y))
                    b["pick_from_base_m"] = round(d, 3)
            if arm.phase == "lift" and b["lift_q0"] is None:
                b["lift_q0"] = q0
            if arm.phase == "release" and b["release_q0"] is None:
                b["release_q0"] = q0
        last_q0[r] = q0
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
    for c, row in zip(log.cycles, log.rows(), strict=True):
        b = base.get(id(c), {})
        turn = None
        if b.get("lift_q0") is not None and b.get("release_q0") is not None:
            turn = b["release_q0"] - b["lift_q0"]
        f.write(
            json.dumps(
                {
                    "kind": "cycle",
                    **row,
                    "mass_kg": masses.get(row["item"]),
                    "base_travel_rad": b.get("travel"),
                    "base_turn_lift_to_release_rad": turn,
                    "pick_top": b.get("pick_top"),
                    "pick_from_base_m": b.get("pick_from_base_m"),
                }
            )
            + "\n"
        )
    for r in robots:
        f.write(
            json.dumps(
                {
                    "kind": "joints",
                    "robot": r,
                    "asset_limit_deg_s": np.degrees(asset_vel[r]).round(1).tolist(),
                    "limit_deg_s": np.degrees(limit[r]).round(1).tolist(),
                    "peak_deg_s": np.degrees(peak_v[r]).round(1).tolist(),
                    "share_of_time_at_limit": (at_limit[r] / max(ticks[0], 1)).round(3).tolist(),
                    "peak_accel_deg_s2": np.degrees(peak_a[r]).round(0).tolist(),
                }
            )
            + "\n"
        )
    for row in failures:
        f.write(json.dumps(row, default=float) + "\n")
    for r in robots:
        busy = sum(
            (c.end if c.end is not None else world.time) - max(c.start, start)
            for c in log.cycles
            if c.robot == r
        )
        gave_up: dict[str, int] = {}
        for c in log.cycles:
            if c.robot == r and c.outcome in ("grip_failed", "dropped"):
                k = f"{c.outcome}_in_{c.gave_up_in}"
                gave_up[k] = gave_up.get(k, 0) + 1
        f.write(
            json.dumps(
                {
                    "kind": "idle",
                    "robot": r,
                    "busy_s": busy,
                    "idle_s": a.seconds - busy,
                    "failed_cycles": gave_up,
                    "sampled_idle_s_by_cause": idle_s[r],
                    "fk_check_max_m": fk_error[r],
                    "tool_out_axis_index": out_axis[r],
                }
            )
            + "\n"
        )
    left = {int(rec.item_id) for s in pool.active() if (rec := pool.records[s]) is not None}
    for iid in sorted(observed):
        causes = sorted({c for _, c in seen.get(iid, set())})
        f.write(
            json.dumps(
                {
                    "kind": "item",
                    "item": iid,
                    "still_in_cell": iid in left,
                    "placed": any(iid in x.placed for x in picker.arms.values()),
                    "reachable_while_a_robot_idle_refused_because": causes,
                }
            )
            + "\n"
        )
    f.write(
        json.dumps(
            {
                "kind": "summary",
                "cell": a.cell,
                "seed": a.seed,
                "seconds": a.seconds,
                "count": a.count,
                "rate": a.rate,
                "tool_speed": picker.speed,
                "descend_speed": picker.descend_speed,
                "settle": picker.settle,
                "timeout": picker.timeout,
                "robot": robot,
                "turn": picker.turn,
                "carry_timeout": picker.carry_timeout,
                "mount": a.mount,
                "robot_gap": a.robot_gap,
                "lean_deg": picker.lean_deg,
                "lean_within": picker.lean_within,
                "fault": a.fault,
                "fault_seed": a.fault_seed,
                "kinematic_choice": a.kinematic_choice,
                "faults": faults,
                "physics_dt": cfg.physics_dt,
                "control_period": picker.period,
                "placed_per_min": sum(len(x.placed) for x in picker.arms.values()) / (a.seconds / 60),
                "wall_s": round(time.perf_counter() - wall, 1),
                "sim_start": start,
                "balance": world.balance().as_dict(),
                "reach_rule_vs_kinematic": reach_vs_rule,
                "longest_phase_s": max(
                    (max(c.phases.values(), default=0.0) for c in log.cycles), default=0.0
                ),
                **log.summary(),
            }
        )
        + "\n"
    )
print("MEASURE_DONE", out, flush=True)
