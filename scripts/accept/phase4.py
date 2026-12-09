"""Phase 4 acceptance: whole layouts, YAML vs Python builds, copies. One JSON line per scenario.

OMNI_KIT_ACCEPT_EULA=YES python scripts/accept/phase4.py [--quick] [--only NAME ...]
"""

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

TAG = "SCENARIO "


def branched_8(seconds: float) -> dict:
    """``branched(8)`` builds and runs with items reaching sinks."""
    from isaac_cells.layout.cells import pick_cell
    from isaac_cells.layout.generators import branched
    from isaac_cells.sim.builder import build

    layout = branched(8, pick_cell(belt_speed=0.6))
    t0 = time.perf_counter()
    world = build(layout, sources={"source": {"rate": 30}})
    build_s = time.perf_counter() - t0
    world.start_belts()
    world.diverters["div_1"].command("branch_0", world.time)  # scripted routing; controllers come in Phase 5
    t0 = time.perf_counter()
    world.diverters["div_0"].command("branch_0", world.time)
    world.run(seconds / 2)
    world.diverters["div_0"].command("straight", world.time)
    world.run(seconds / 2)
    wall = time.perf_counter() - t0
    arrived = {sid: s.count for sid, s in world.sinks.items() if s.count}
    return {
        "machines": len(layout.machines),
        "robots": len(world.robots),
        "unbuilt": len(world.unbuilt),
        "build_s": round(build_s, 1),
        "sim_s": seconds,
        "rtf": round(seconds / wall, 2),
        "spawned": world.sources["source"].spawned,
        "arrived": arrived,
        "lost": len(world.lost),
        "pass": sum(arrived.values()) > 0 and not world.lost and not world.unbuilt,
    }


def yaml_vs_python(n_branches: int) -> dict:
    """A layout from the generator and the same layout from YAML give identical prim trees."""
    from isaac_cells.layout import io
    from isaac_cells.layout.generators import branched
    from isaac_cells.sim.builder import build
    from isaac_cells.sim.stage import describe

    layout = branched(n_branches, seed=3)
    tree_py = describe(build(layout).stage, "/World")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "layout.yaml"
        io.save(layout, path)
        tree_yaml = describe(build(io.load(path)).stage, "/World")
        # negative control: one belt moved 1 cm must change the tree
        moved = io.load(path)
        i = next(k for k, m in enumerate(moved.machines) if m.kind == "conveyor")
        m = moved.machines[i]
        moved.machines[i] = replace(m, pose=replace(m.pose, x=m.pose.x + 0.01))
        tree_moved = describe(build(moved).stage, "/World")
    diff = [a for a, b in zip(tree_py, tree_yaml, strict=False) if a != b][:3]
    detects = tree_moved != tree_py
    return {
        "prims": len(tree_py),
        "same_count": len(tree_py) == len(tree_yaml),
        "first_differences": [str(d)[:200] for d in diff],
        "detects_1cm_move": detects,
        "pass": tree_py == tree_yaml and detects,
    }


def copies_4(seconds: float) -> dict:
    """Four copies, own seeds, stay inside their own extent; item sequences differ between seeds."""
    from isaac_cells.layout.cells import pick_cell
    from isaac_cells.layout.generators import line
    from isaac_cells.sim.clone import build_copies

    layout = line(1, pick_cell(belt_speed=0.6))
    (x0, y0), (x1, y1) = layout.extent()
    margin = 1.0
    copies = build_copies(layout, 4, seeds=[0, 1, 2, 3], sources={"source": {"rate": 30}})
    for w in copies.worlds:
        w.start_belts()
    escaped = 0
    checks = 0
    for _ in range(int(seconds)):
        copies.run(1.0)
        for w in copies.worlds:
            pos = w.items.positions()
            for slot in w.items.active():
                checks += 1
                x, y = pos[slot, 0], pos[slot, 1]
                escaped += not (x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin)
    arrived = [sum(s.count for s in w.sinks.values()) for w in copies.worlds]
    sequences = [
        tuple(r.record.spec.variant for s in w.sinks.values() for r in s.arrivals)[:5] for w in copies.worlds
    ]
    return {
        "copies": len(copies),
        "arrived": arrived,
        "position_checks": checks,
        "escaped": escaped,
        "distinct_sequences": len(set(sequences)),
        "pass": escaped == 0 and all(a > 0 for a in arrived) and len(set(sequences)) > 1,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    from isaac_cells.sim import launch

    launch(headless=True)
    scenarios: dict[str, Callable[[], dict]] = {
        "branched_8": lambda: branched_8(60.0),
        "yaml_vs_python": lambda: yaml_vs_python(1 if args.quick else 2),
        "copies_4": lambda: copies_4(40.0 if args.quick else 60.0),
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
