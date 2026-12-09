"""Phase 5 acceptance: the singulation example under the central controller. One JSON line per scenario.

Layout: a pile source, a trunk belt, two diverters, two two-arm cells (``branched(2)``). The central
controller routes diverters and assigns picks; ``ScriptedPickPlace`` executes them on every robot.

OMNI_KIT_ACCEPT_EULA=YES python scripts/accept/phase5.py [--quick] [--only NAME ...]
"""

import argparse
import json
import sys
import time
from collections.abc import Callable

import numpy as np

TAG = "SCENARIO "
MIX = {"cube_box_21cm": 0.4, "cube_box_26cm": 0.4, "cube_box_42cm": 0.2}


def singulation_layout():
    from isaac_cells.layout.cells import pick_cell
    from isaac_cells.layout.generators import branched

    return branched(2, pick_cell(belt_speed=0.4), trunk_length=3.0)


def run_singulation(seconds: float, rate: float, robots_controller: str = "scripted") -> dict:
    from isaac_cells.control import CentralController, RandomActions, Runtime, ScriptedPickPlace
    from isaac_cells.sim.builder import build
    from isaac_cells.sim.plant import SimPlant

    layout = singulation_layout()
    world = build(layout, sources={"source": {"rate": rate, "burst": 3}}, item_mix=MIX)
    world.start_belts()
    runtime = Runtime(SimPlant(world))
    runtime.attach(CentralController(), world.select(kind="diverter") + world.select(kind="conveyor"))
    robots = world.select(kind="robot")
    pick_place = ScriptedPickPlace()
    if robots_controller == "scripted":
        runtime.attach(pick_place, robots)
    else:
        runtime.attach(RandomActions(seed=0), robots)  # the one line that swaps the robots' controller

    outs = [m.machine_id for m in layout.machines if m.machine_id.split("_", 1)[-1].startswith("out_")]
    violations: list[tuple[float, str, float]] = []

    def check_singulated(rt: Runtime) -> None:
        if round(rt.plant.time * 60) % 15:
            return  # four checks a second
        state = rt.plant.state()  # type: ignore[attr-defined]
        for belt in outs:
            on = [it for it in state.items.values() if it.machine == belt]
            for i, a in enumerate(on):
                for b in on[i + 1 :]:
                    gap = float(np.hypot(a.position[0] - b.position[0], a.position[1] - b.position[1]))
                    need = (max(a.size_m[:2]) + max(b.size_m[:2])) / 2
                    if gap < need:
                        violations.append((rt.plant.time, belt, round(gap - need, 3)))

    t0 = time.perf_counter()
    runtime.run(seconds, on_tick=check_singulated)
    wall = time.perf_counter() - t0
    sinks = {k: s.count for k, s in world.sinks.items()}
    picked = sum(v for k, v in sinks.items() if k.endswith("_sink") and k[0] == "c")
    overflow = sum(v for k, v in sinks.items() if "overflow" in k)
    arms = {r: (a.picks, a.aborts) for r, a in pick_place.arms.items()}
    return {
        "sim_s": seconds,
        "rtf": round(seconds / wall, 2),
        "rate_per_min": rate,
        "spawned": world.sources["source"].spawned,
        "picked_to_cell_sinks": picked,
        "overflow": overflow,
        "in_flight": len(world.items.active()),
        "lost": len(world.lost),
        "picks_aborts": arms,
        "singulation_violations": len(violations),
        "first_violations": violations[:3],
        "sinks": sinks,
    }


def singulation(seconds: float) -> dict:
    out = run_singulation(seconds, rate=20.0)
    out["pass"] = (
        out["overflow"] == 0
        and out["lost"] == 0
        and out["singulation_violations"] == 0
        and out["picked_to_cell_sinks"] > 0
    )
    return out


def random_swap() -> dict:
    out = run_singulation(10.0, rate=20.0, robots_controller="random")
    return {"sim_s": out["sim_s"], "spawned": out["spawned"], "pass": out["spawned"] > 0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    from isaac_cells.sim import launch

    launch(headless=True)
    scenarios: dict[str, Callable[[], dict]] = {
        "singulation": lambda: singulation(90.0 if args.quick else 300.0),
        "random_swap": random_swap,
    }
    ok = True
    for name, fn in scenarios.items():
        if args.only and name not in args.only:
            continue
        t0 = time.perf_counter()
        try:
            out = fn()
        except Exception as e:  # report and keep going
            out = {"error": f"{type(e).__name__}: {e}", "pass": False}
        out = {"name": name, **out, "wall_s_total": round(time.perf_counter() - t0, 1)}
        ok &= bool(out["pass"])
        print(TAG + json.dumps(out), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
