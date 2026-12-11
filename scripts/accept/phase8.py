"""Phase 8 acceptance: PettingZoo API test on the simulator, and the batch generation CLI.

OMNI_KIT_ACCEPT_EULA=YES python scripts/accept/phase8.py [--quick] [--only NAME ...] [--out DIR]
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

TAG = "SCENARIO "
ROOT = Path(__file__).parents[2]


def pettingzoo(robots: bool) -> dict:
    """The PettingZoo parallel API test on a simulated layout (robots, a belt and a diverter as agents).

    Every reset builds a fresh stage, so the quick version uses one branch with a single robot.
    """
    from pettingzoo.test import parallel_api_test

    from isaac_cells.sim import launch

    launch(headless=True)
    from isaac_cells.control import ConstantSpeed
    from isaac_cells.envs import CellsParallelEnv
    from isaac_cells.layout.cells import pick_cell
    from isaac_cells.layout.generators import branched
    from isaac_cells.sim.plant import runtime_factory

    layout = branched(1, pick_cell(belt_speed=0.4, n_robots=2 if robots else 1), trunk_length=3.0)
    outs = [m for m in layout.select(kind="conveyor") if "_out_" in m]
    make = runtime_factory(
        layout, setup=lambda rt: rt.attach(ConstantSpeed(0.4), outs), sources={"source": {"rate": 20.0}}
    )
    agents = layout.select(kind="robot") + layout.select(kind="diverter") + ["trunk_0"]
    env = CellsParallelEnv(make, layout, agents, step_s=0.1, max_s=1.0)
    parallel_api_test(env, num_cycles=20 if robots else 10)
    obs, _ = env.reset(seed=1)
    for _ in range(5):
        obs, *_ = env.step({a: env.action_space(a).sample() for a in env.agents})
    return {"agents": agents, "obs_dims": {a: int(obs[a].shape[0]) for a in agents}, "pass": True}


def batch(n_seeds: int, layouts: list[str], workers: int, seconds: float, out: str | None) -> dict:
    """``scripts/gen.py`` over layouts x seeds: one episode, layout spec and manifest each."""
    out_dir = Path(out or tempfile.mkdtemp(prefix="gen_"))
    cmd = [sys.executable, str(ROOT / "scripts" / "gen.py"), "--layouts", *layouts, "--seeds", f"0:{n_seeds}"]
    cmd += ["--workers", str(workers), "--out", str(out_dir), "--seconds", str(seconds)]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    episodes = sorted(p.parent for p in out_dir.glob("*/seed_*/manifest.json"))
    complete = [e for e in episodes if (e / "layout.yaml").exists() and (e / "episode.zarr").is_dir()]
    rows = (
        (out_dir / "episodes.jsonl").read_text().splitlines() if (out_dir / "episodes.jsonl").exists() else []
    )
    expected = n_seeds * len(layouts)
    m = json.loads((complete[0] / "manifest.json").read_text()) if complete else {}
    return {
        "expected": expected,
        "episodes": len(complete),
        "rows": len(rows),
        "out": str(out_dir),
        "wall_s": round(time.perf_counter() - t0, 1),
        "manifest_keys": sorted(m),
        "tail": proc.stdout.strip().splitlines()[-1:] if proc.stdout else proc.stderr[-300:],
        "pass": proc.returncode == 0 and len(complete) == expected == len(rows) and bool(m.get("git_sha")),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    layouts = [str(ROOT / "examples/layouts/line_3.yaml"), str(ROOT / "examples/layouts/branched_4.yaml")]
    scenarios: dict[str, Callable[[], dict]] = {  # batch first: its workers get the GPU to themselves
        "batch": lambda: (
            batch(2, layouts, 2, 5.0, args.out) if args.quick else batch(50, layouts, 4, 10.0, args.out)
        ),
        "pettingzoo": lambda: pettingzoo(not args.quick),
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
