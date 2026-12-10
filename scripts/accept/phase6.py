"""Phase 6 acceptance: photo eyes, metrics, and record/replay. One JSON line per scenario.

OMNI_KIT_ACCEPT_EULA=YES python scripts/accept/phase6.py [--quick] [--only NAME ...] [--out DIR]
"""

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Callable

TAG = "SCENARIO "
MIX = {"cube_box_21cm": 0.4, "cube_box_26cm": 0.4, "cube_box_42cm": 0.2}


def photo_eye(n: int) -> dict:
    """``n`` boxes ride a belt through a photo eye at its middle; the eye must count every one."""
    from isaac_cells.layout import machines as mk
    from isaac_cells.layout.builder import LayoutBuilder
    from isaac_cells.sim.builder import build

    b = LayoutBuilder()
    b.add(mk.source("src", 0.9))
    belt = b.attach(mk.conveyor("belt", 4.0, 0.9, speed=0.5), mk.ENTRY, "src", mk.EXIT)
    b.attach(mk.sink("sink", 0.9), mk.ENTRY, "belt", mk.EXIT)
    b.add(mk.photo_eye("eye", belt, at=0.5))  # built from the placed belt: already in the layout frame
    layout = b.build()
    world = build(layout, item_mix=MIX, sources={"src": {"rate": 30, "limit": n}})
    world.start_belts()
    world.run(60.0 / 30 * n + 12.0)
    eye = world.sensors["eye"].observe()
    sink = world.sinks["sink"].count
    return {"sent": n, "eye_count": eye["count"], "sink": sink, "pass": eye["count"] == n == sink}


def run_singulation(seconds: float, seed: int, replay=None, out: str | None = None) -> dict:
    from isaac_cells.control import CentralController, Runtime, ScriptedPickPlace
    from isaac_cells.layout.cells import pick_cell
    from isaac_cells.layout.generators import branched
    from isaac_cells.metrics import Metrics
    from isaac_cells.record import EpisodeRecorder, Replay
    from isaac_cells.sim.builder import build
    from isaac_cells.sim.plant import SimPlant

    layout = branched(2, pick_cell(belt_speed=0.4), trunk_length=3.0)
    world = build(layout, seed=seed, sources={"source": {"rate": 20.0, "burst": 3}}, item_mix=MIX)
    world.start_belts()
    plant = SimPlant(world)
    runtime = Runtime(plant)
    recorder = None
    if replay is None:
        runtime.attach(CentralController(), world.select(kind="diverter") + world.select(kind="conveyor"))
        runtime.attach(ScriptedPickPlace(), world.select(kind="robot"))
        recorder = EpisodeRecorder(out or tempfile.mkdtemp(), meta={"seed": seed, "seconds": seconds})
    else:
        r = Replay(replay, period=plant.tick)
        runtime.attach(r, r.machines())
    metrics = Metrics(layout, period=0.5)
    runtime.run(seconds, on_tick=lambda rt: metrics.update(plant.state()), recorder=recorder)
    counts = {k: s.count for k, s in world.sinks.items()}
    summary = {"sinks": counts, "spawned": world.sources["source"].spawned, "lost": len(world.lost)}
    final = {i: it.position for i, it in plant.state().items.items()}
    if recorder is not None:
        summary["path"] = str(recorder.close({**summary, "metrics": metrics.summary()}))
    summary["metrics"] = metrics.summary()
    summary["final"] = final
    return summary


def replay(seconds: float, out: str | None) -> dict:
    """Record a singulation run, reload it, replay its actions on a fresh world with the same seed."""
    from isaac_cells.record import Episode

    first = run_singulation(seconds, seed=4, out=out)
    episode = Episode.load(first["path"])
    second = run_singulation(seconds, seed=4, replay=episode)
    m = first["metrics"]
    a, b = first["final"], second["final"]
    drift = max((max(abs(x - y) for x, y in zip(a[i], b[i], strict=True)) for i in a if i in b), default=0.0)
    return {
        "sim_s": seconds,
        "recorded": first["sinks"],
        "replayed": second["sinks"],
        "spawned": [first["spawned"], second["spawned"]],
        "actions": len(episode.actions),
        "same_items_in_flight": sorted(a) == sorted(b),
        "max_item_drift_m": round(drift, 6),
        "throughput_per_min": m["total_per_min"],
        "in_transit_mean": m["in_transit_mean"],
        "robot_status": {k: v for k, v in m["machines"].items() if "robot" in k},
        "pass": first["sinks"] == second["sinks"]
        and first["spawned"] == second["spawned"]
        and sorted(a) == sorted(b)
        and sum(first["sinks"].values()) > 0
        and episode.summary["sinks"] == first["sinks"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default=None, help="where to keep the recorded episode")
    args = ap.parse_args()

    from isaac_cells.sim import launch

    launch(headless=True)
    scenarios: dict[str, Callable[[], dict]] = {
        "photo_eye": lambda: photo_eye(50),
        "replay": lambda: replay(60.0 if args.quick else 120.0, args.out),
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
        print(TAG + json.dumps(out), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
