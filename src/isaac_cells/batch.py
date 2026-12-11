"""Batch data generation: many layouts x seeds, recorded episodes, one layout spec and manifest each.

``python scripts/gen.py --layouts examples/layouts/*.yaml --seeds 0:100 --workers 4 --out data/``

The orchestrator splits the jobs over ``workers`` processes; each launches Isaac Sim once and runs its jobs
one after another (a fresh stage per episode). Each episode writes ``<out>/<layout>/seed_<k>/`` with
``layout.yaml``, ``episode.zarr`` (``record.EpisodeRecorder``) and ``manifest.json`` (seed, controllers,
duration, sources, git SHA, package versions, the exact command, the result), and appends one row to
``<out>/episodes.jsonl``. Finished episodes (with a manifest) are skipped on a rerun.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from isaac_cells.registry import Registry

ControllerSetup = Callable[[Any, Any], None]  # (runtime, world) -> attach controllers
SETUPS: Registry[ControllerSetup] = Registry("batch controller setup")


@dataclass(frozen=True)
class Job:
    """One episode: a layout file, a seed, and how to run it."""

    layout: str
    seed: int
    seconds: float = 60.0
    controller: str = "central"
    rate: float = 20.0
    burst: int = 1

    @property
    def name(self) -> str:
        """``<layout stem>/seed_<seed>``."""
        return f"{Path(self.layout).stem}/seed_{self.seed}"


@dataclass
class Batch:
    """Jobs, workers and where results go."""

    jobs: list[Job]
    out: Path
    workers: int = 1
    command: list[str] = field(default_factory=lambda: list(sys.argv))


def parse_seeds(text: str) -> list[int]:
    """``"0:100"`` (half-open range), ``"3"`` or ``"1,4,9"``."""
    if ":" in text:
        a, b = text.split(":", 1)
        return list(range(int(a), int(b)))
    return [int(s) for s in text.split(",") if s]


def plan(layouts: Sequence[str], seeds: Sequence[int], **job: Any) -> list[Job]:
    """Every layout (glob patterns expanded) with every seed."""
    files = sorted({f for pattern in layouts for f in (glob.glob(pattern) or [pattern])})
    return [Job(f, s, **job) for f in files for s in seeds]


def provenance() -> dict[str, Any]:
    """Git SHA (if in a checkout) and package versions."""
    versions = {}
    for pkg in ("isaac-cells", "isaacsim", "numpy", "networkx", "zarr"):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            versions[pkg] = importlib.metadata.version(pkg)
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sha = None
    return {"git_sha": sha, "versions": versions}


def run(batch: Batch) -> list[dict[str, Any]]:
    """Run every job on ``batch.workers`` worker processes; returns the episode rows."""
    batch.out.mkdir(parents=True, exist_ok=True)
    todo = [j for j in batch.jobs if not (batch.out / j.name / "manifest.json").exists()]
    chunks = [todo[i :: batch.workers] for i in range(batch.workers)]
    procs = []
    for k, chunk in enumerate(chunks):
        if not chunk:
            continue
        spec = batch.out / f".worker_{k}.json"
        spec.write_text(
            json.dumps({"jobs": [asdict(j) for j in chunk], "out": str(batch.out), "command": batch.command})
        )
        env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"}
        log = (batch.out / f".worker_{k}.log").open("w")
        procs.append(
            (
                subprocess.Popen(
                    [sys.executable, "-m", "isaac_cells.batch", "--worker", str(spec)],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ),
                spec,
            )
        )
    for p, spec in procs:
        p.wait()
        spec.unlink(missing_ok=True)
    return [
        json.loads((batch.out / j.name / "manifest.json").read_text())
        for j in batch.jobs
        if (batch.out / j.name / "manifest.json").exists()
    ]


def _central(rt: Any, world: Any) -> None:
    from isaac_cells.control import CentralController, ScriptedPickPlace

    rt.attach(
        CentralController(),
        world.select(kind="diverter") + world.select(kind="conveyor") + world.select(kind="buffer"),
    )
    rt.attach(
        ScriptedPickPlace(), [r for r in world.select(kind="robot") if not world.layout.machine(r).standby]
    )


SETUPS.add("central", _central)


def run_worker(spec_path: str) -> None:
    """Worker entry: launch Isaac Sim once, then run each job in the spec file."""
    from isaac_cells.sim import launch

    launch(headless=True)
    from isaac_cells.control import Runtime
    from isaac_cells.layout.io import load, save
    from isaac_cells.metrics import Metrics
    from isaac_cells.record import EpisodeRecorder
    from isaac_cells.sim.builder import build
    from isaac_cells.sim.plant import SimPlant

    spec = json.loads(Path(spec_path).read_text())
    out = Path(spec["out"])
    prov = provenance()
    for raw in spec["jobs"]:
        job = Job(**raw)
        ep = out / job.name
        ep.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        layout = load(job.layout)
        sources = {sid: {"rate": job.rate, "burst": job.burst} for sid in layout.select(kind="source")}
        world = build(layout, seed=job.seed, sources=sources)
        world.start_belts()
        plant = SimPlant(world)
        rt = Runtime(plant)
        SETUPS[job.controller](rt, world)
        metrics = Metrics(layout, period=1.0)
        rec = EpisodeRecorder(ep / "episode.zarr", meta={**asdict(job), **prov})
        rt.run(job.seconds, on_tick=lambda r, m=metrics, p=plant: m.update(p.state()), recorder=rec)
        result = {
            "sinks": {k: s.count for k, s in world.sinks.items()},
            "spawned": sum(s.spawned for s in world.sources.values()),
            "lost": len(world.lost),
            "metrics": metrics.summary(),
        }
        rec.close(result)
        save(layout, ep / "layout.yaml")
        row = {
            "episode": job.name,
            **asdict(job),
            **prov,
            "command": spec["command"],
            "wall_s": round(time.perf_counter() - t0, 2),
            "result": result,
        }
        (ep / "manifest.json").write_text(json.dumps(row, indent=1))
        with (out / "episodes.jsonl").open("a") as f:
            f.write(
                json.dumps({k: v for k, v in row.items() if k != "result"} | {"sinks": result["sinks"]})
                + "\n"
            )
        print(f"EPISODE {job.name} {row['wall_s']} s", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI (see the module docstring)."""
    ap = argparse.ArgumentParser(description="Generate recorded episodes from layouts and seeds.")
    ap.add_argument("--layouts", nargs="+", help="layout YAML files or glob patterns")
    ap.add_argument("--seeds", default="0:1", help="a:b (half-open), n, or a,b,c")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--controller", default="central", choices=sorted(SETUPS))
    ap.add_argument("--rate", type=float, default=20.0, help="items/min per source")
    ap.add_argument("--burst", type=int, default=1)
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        run_worker(args.worker)
        return 0
    if not args.layouts:
        ap.error("--layouts is required")
    jobs = plan(
        args.layouts,
        parse_seeds(args.seeds),
        seconds=args.seconds,
        controller=args.controller,
        rate=args.rate,
        burst=args.burst,
    )
    rows = run(
        Batch(jobs, Path(args.out), args.workers, ["gen", *(argv if argv is not None else sys.argv[1:])])
    )
    print(f"{len(rows)} of {len(jobs)} episodes in {args.out}")
    return 0 if len(rows) == len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
