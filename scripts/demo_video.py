"""Demo video: several layouts under the central controller, robots picking and placing. Needs opencv-python.

Each layout warms up without rendering until items reach the cells, then records an overview and a close-up
of one cell. Writes one mp4 (and a JSON line per layout) to ``--out``.

OMNI_KIT_ACCEPT_EULA=YES python scripts/demo_video.py [--out out/demo] [--seconds 24] [--only NAME ...]
"""

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

MIX = {"cube_box_21cm": 0.4, "cube_box_26cm": 0.4, "cube_box_42cm": 0.2}


def layouts() -> dict[str, Callable]:
    from isaac_cells.layout.cells import pick_cell
    from isaac_cells.layout.generators import branched, grid, line

    cell = pick_cell(belt_speed=0.4)
    return {
        "line of 2 cells": lambda: line(2, cell),
        "branched, 2 cells": lambda: branched(2, cell, trunk_length=3.0),
        "grid, 2 x 2 cells": lambda: grid(2, 2, cell, trunk_length=3.0),
    }


def overview(layout) -> tuple[np.ndarray, np.ndarray]:
    (x0, y0), (x1, y1) = layout.extent()
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.6])
    size = max(x1 - x0, y1 - y0, 6.0)
    return c + np.array([0.38 * size, -0.42 * size, 0.4 * size]), c


def close_up(layout, robot: str) -> tuple[np.ndarray, np.ndarray]:
    m = layout.machine(robot)
    picks = [c.from_machine for c in layout.connections if c.to_machine == robot]
    feed = layout.machine(picks[0]).pose if picks else m.pose
    target = np.array([(m.pose.x + feed.x) / 2 - 0.5, m.pose.y, 0.9])
    return target + np.array([3.2, -3.4, 2.6]), target


def caption(frame: np.ndarray, text: str, sub: str) -> np.ndarray:
    import cv2

    out = np.ascontiguousarray(frame[..., ::-1])  # RGB -> BGR
    cv2.rectangle(out, (0, 0), (out.shape[1], 64), (0, 0, 0), -1)
    cv2.putText(out, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, sub, (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
    return out


def record(name: str, make, writer, seconds: float, fps: int, resolution: tuple[int, int]) -> dict:
    from isaac_cells.control import CentralController, Runtime, ScriptedPickPlace
    from isaac_cells.sim.builder import build
    from isaac_cells.sim.plant import SimPlant
    from isaac_cells.sim.render import VideoCamera, add_lights

    layout = make()
    from isaac_cells.sim.config import SimConfig

    cfg = SimConfig(belt_visual="track")  # conveyor pieces as the belts' look
    world = build(layout, cfg, sources={"source": {"rate": 20, "burst": 3}}, item_mix=MIX)
    world.start_belts()
    add_lights(world.stage)
    runtime = Runtime(SimPlant(world))
    runtime.attach(CentralController(), world.select(kind="diverter") + world.select(kind="conveyor"))
    pick_place = ScriptedPickPlace()
    runtime.attach(pick_place, world.select(kind="robot"))

    t0 = time.perf_counter()
    while world.time < 120.0 and sum(a.picks for a in pick_place.arms.values()) < 3:
        runtime.run(1.0)  # fast warm-up, no rendering
    warm = world.time
    robot = next((r for r, a in pick_place.arms.items() if a.picks), world.select(kind="robot")[0])

    world.cfg = dataclasses.replace(world.cfg, step_mode="app")
    cam = VideoCamera(world.stage, *overview(layout), resolution=resolution)
    for _ in range(30):  # let the renderer settle
        runtime.run(world.cfg.physics_dt)
    frames, start = 0, world.time
    switched = False

    def grab(rt) -> None:
        nonlocal frames, switched
        t = rt.plant.time - start
        if not switched and t >= seconds * 0.35:
            cam.look_at(*close_up(layout, robot))
            switched = True
        if t + 1e-9 < frames / fps:
            return
        img = cam.frame()
        if img is None:
            return
        picks = sum(a.picks for a in pick_place.arms.values())
        placed = sum(len(a.placed) for a in pick_place.arms.values())
        writer.write(
            caption(img, name, f"sim t = {rt.plant.time:5.1f} s   picks {picks}   placed singulated {placed}")
        )
        frames += 1

    runtime.run(seconds, on_tick=grab)
    cam.close()
    return {
        "layout": name,
        "warmup_sim_s": round(warm, 1),
        "frames": frames,
        "picks": sum(a.picks for a in pick_place.arms.values()),
        "lost": len(world.lost),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/demo")
    ap.add_argument("--seconds", type=float, default=24.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    import cv2

    from isaac_cells.sim import launch

    launch(headless=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # MJPEG in AVI: OpenCV's built-in encoder, so no ffmpeg is needed (pip opencv builds may lack it)
    path = out / "layouts_pick_place.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), args.fps, (args.width, args.height))
    writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
    if not writer.isOpened():
        sys.exit(f"cannot open a video writer for {path}")
    for name, make in layouts().items():
        if args.only and not any(o in name for o in args.only):
            continue
        row = record(name, make, writer, args.seconds, args.fps, (args.width, args.height))
        print("LAYOUT " + json.dumps(row), flush=True)
    writer.release()
    print(f"VIDEO {path.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
