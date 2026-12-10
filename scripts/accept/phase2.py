"""Phase 2 acceptance: belts, curves, diverters, items. One Kit process, one JSON line per scenario.

OMNI_KIT_ACCEPT_EULA=YES python scripts/accept/phase2.py            # full counts (50 items, 60 s)
OMNI_KIT_ACCEPT_EULA=YES python scripts/accept/phase2.py --quick    # short version used by tests/sim
"""

import argparse
import json
import math
import sys
import time

TAG = "SCENARIO "


def straight_line(belt_len: float, speed: float):
    from isaac_cells.layout import machines as mk
    from isaac_cells.layout.builder import LayoutBuilder

    b = LayoutBuilder()
    b.add(mk.source("src", 0.9))
    b.attach(mk.conveyor("belt", belt_len, 0.9, speed=speed), mk.ENTRY, "src", mk.EXIT)
    b.attach(mk.sink("sink", 0.9), mk.ENTRY, "belt", mk.EXIT)
    return b.build()


def straight(n: int) -> dict:
    from isaac_cells.sim.builder import build

    speed, length, mix = 0.5, 6.0, {"cube_box_26cm": 1.0}
    world = build(straight_line(length, speed), item_mix=mix, sources={"src": {"rate": 12, "limit": n}})
    world.start_belts()
    world.run(length / speed * 1.5 + 60.0 / 12 * n)
    arrivals = world.sinks["sink"].arrivals
    expected = (length - (0.26 / 2 + world.cfg.spawn_gap)) / speed
    times = [a.time - a.record.spawned_at for a in arrivals]
    worst = max(abs(t - expected) / expected for t in times) if times else math.inf
    return {
        "arrived": len(arrivals),
        "sent": n,
        "expected_s": round(expected, 3),
        "times_s": [round(t, 3) for t in times],
        "worst_rel_error": round(worst, 4),
        "pass": len(arrivals) == n and worst <= 0.10,
    }


def track_visual(n: int) -> dict:
    """Conveyor pieces as the belt's look: physics unchanged, pieces never collide, posts hidden."""
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaac_cells.sim.builder import build
    from isaac_cells.sim.config import SimConfig

    speed, length, mix = 0.5, 6.0, {"cube_box_26cm": 1.0}
    world = build(
        straight_line(length, speed),
        SimConfig(belt_visual="track"),
        item_mix=mix,
        sources={"src": {"rate": 12, "limit": n}},
    )
    belt = world.stage.GetPrimAtPath(world.machine_path("belt"))
    pieces = list(belt.GetChild("track").GetChildren())
    live = [
        p.GetPath()
        for piece in pieces
        for p in Usd.PrimRange(piece)
        if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
    ]
    holes = sum(
        len(UsdGeom.Mesh(p).GetHoleIndicesAttr().Get() or [])
        for piece in pieces
        for p in Usd.PrimRange(piece)
        if p.IsA(UsdGeom.Mesh)
    )
    hidden = UsdGeom.Imageable(belt.GetChild("surface")).ComputeVisibility() == UsdGeom.Tokens.invisible
    world.start_belts()
    world.run(length / speed * 1.5 + 60.0 / 12 * n)
    arrivals = world.sinks["sink"].arrivals
    expected = (length - (0.26 / 2 + world.cfg.spawn_gap)) / speed
    times = [a.time - a.record.spawned_at for a in arrivals]
    worst = max(abs(t - expected) / expected for t in times) if times else math.inf
    return {
        "pieces": len(pieces),
        "live_piece_colliders": [str(p) for p in live],
        "hidden_post_faces": holes,
        "collider_box_hidden": hidden,
        "arrived": len(arrivals),
        "worst_rel_error": round(worst, 4),
        "pass": len(pieces) == 3
        and not live
        and holes > 0
        and hidden
        and len(arrivals) == n
        and worst <= 0.10,
    }


def curve(n: int) -> dict:
    from isaac_cells.layout import machines as mk
    from isaac_cells.layout.builder import LayoutBuilder
    from isaac_cells.sim.builder import build

    b = LayoutBuilder()
    b.add(mk.source("src", 0.9))
    b.attach(mk.conveyor("in", 2.0, 0.9, speed=0.5), mk.ENTRY, "src", mk.EXIT)
    b.attach(mk.curve("turn", 1.2, math.pi / 2, 0.9, speed=0.5), mk.ENTRY, "in", mk.EXIT)
    b.attach(mk.conveyor("out", 2.0, 0.9, speed=0.5), mk.ENTRY, "turn", mk.EXIT)
    b.attach(mk.sink("sink", 0.9), mk.ENTRY, "out", mk.EXIT)
    world = build(b.build(), seed=1, sources={"src": {"rate": 30, "limit": n}})
    world.start_belts()
    world.run(n * 2.0 + 20.0)
    got = world.sinks["sink"].count
    return {
        "arrived": got,
        "sent": world.sources["src"].spawned,
        "lost": len(world.lost),
        "pass": got == n and not world.lost,
    }


def diverter(n: int) -> dict:
    from isaac_cells.layout import machines as mk
    from isaac_cells.layout.builder import LayoutBuilder
    from isaac_cells.sim.builder import build

    b = LayoutBuilder()
    b.add(mk.source("src", 0.9))
    b.attach(mk.conveyor("trunk", 3.0, 0.9, speed=0.5), mk.ENTRY, "src", mk.EXIT)
    b.attach(mk.diverter("div", 0.9, speed=0.5), mk.ENTRY, "trunk", mk.EXIT)
    for port, name in (("straight", "a"), ("branch_0", "b")):
        b.attach(mk.conveyor(f"belt_{name}", 3.0, 0.9, speed=0.5), mk.ENTRY, "div", port)
        b.attach(mk.sink(f"sink_{name}", 0.9), mk.ENTRY, f"belt_{name}", mk.EXIT)
    world = build(b.build(), seed=2, sources={"src": {"rate": 15, "limit": n}})
    world.start_belts()
    div = world.diverters["div"]
    centre = div.spec.pose
    assigned: set[int] = set()
    k = 0
    for _ in range(round((n * 4.0 + 25.0) / (world.cfg.physics_dt * 10))):
        world.step(10)
        pool = world.items
        positions = pool.positions()
        for slot in pool.active():
            rec = pool.records[slot]
            dist = centre.x - positions[slot, 0]  # along the trunk, which runs +x into the junction
            if rec is not None and rec.item_id not in assigned and 0.0 < dist < 1.2:
                div.command(div.exits[k % 2], world.time)
                assigned.add(rec.item_id)
                k += 1
    a, bb = world.sinks["sink_a"].count, world.sinks["sink_b"].count
    return {
        "straight": a,
        "branch": bb,
        "lost": len(world.lost),
        "pass": a == bb == n // 2 and not world.lost,
    }


def disabled() -> dict:
    from isaac_cells.sim.builder import build

    world = build(
        straight_line(6.0, 0.5), item_mix={"cube_box_42cm": 1.0}, sources={"src": {"rate": 30, "limit": 3}}
    )
    world.start_belts()
    world.run(6.0)
    world.belts["belt"].drive.set_speed(0.0)
    world.run(1.0)
    slots = world.items.active()
    before = world.items.positions()[slots]
    world.run(5.0)
    after = world.items.positions()[slots]
    moved = float(((after - before) ** 2).sum(axis=1).max() ** 0.5) if slots else math.inf
    return {
        "items_on_belt": len(slots),
        "max_drift_m": round(moved, 5),
        "pass": len(slots) == 3 and moved < 0.01,
    }


def realtime(seconds: float) -> dict:
    from isaac_cells.layout import branched
    from isaac_cells.sim.builder import build

    world = build(branched(5), sources={"source": {"rate": 30}})
    world.start_belts()
    world.run(2.0)
    t0 = time.perf_counter()
    world.run(seconds)
    wall = time.perf_counter() - t0
    return {
        "cells": 5,
        "sim_s": seconds,
        "wall_s": round(wall, 3),
        "rtf": round(seconds / wall, 2),
        "items_active": len(world.items.active()),
        "unbuilt": len(world.unbuilt),
        "pass": seconds / wall >= 1.0,
    }


def omnigraph_backend() -> dict:
    from isaac_cells.sim.builder import build
    from isaac_cells.sim.config import SimConfig

    out = {}
    for mode in ("physics", "app"):
        world = build(
            straight_line(6.0, 0.5),
            SimConfig(belt_drive="omnigraph", step_mode=mode),
            item_mix={"cube_box_26cm": 1.0},
            sources={"src": {"rate": 60, "limit": 1}},
        )
        world.start_belts()
        world.run(0.5)
        x0 = float(world.items.positions()[world.items.active()[0], 0])
        world.run(2.0)
        out[f"{mode}_dx_2s"] = round(float(world.items.positions()[world.items.active()[0], 0]) - x0, 3)
    out["pass"] = True  # informational: which stepping mode the OmniGraph node needs
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only", nargs="*", help="scenario names to run")
    args = parser.parse_args()
    from isaac_cells.sim import close, launch

    launch(headless=True)
    q = args.quick
    scenarios = {
        "straight": lambda: straight(2 if q else 5),
        "track_visual": lambda: track_visual(2),
        "curve_90": lambda: curve(10 if q else 50),
        "diverter_alternate": lambda: diverter(10 if q else 50),
        "belt_disabled": disabled,
        "realtime_5_cells": lambda: realtime(10.0 if q else 60.0),
    }
    if not q:
        scenarios["omnigraph_backend"] = omnigraph_backend
    if args.only:
        scenarios = {k: v for k, v in scenarios.items() if k in args.only}
    ok = True
    for name, run in scenarios.items():
        t = time.perf_counter()
        try:
            result = run()
        except Exception as err:  # report and continue with the other scenarios
            result = {"pass": False, "error": repr(err)}
        result["wall_s_total"] = round(time.perf_counter() - t, 1)
        ok &= bool(result["pass"])
        print(TAG + json.dumps({"name": name, **result}), flush=True)
    close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
