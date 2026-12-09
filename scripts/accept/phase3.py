"""Phase 3 acceptance: robots. One Kit process, one JSON line per scenario.

Every registered robot (the built-ins plus the URDF arm registered from examples/robots/robots.yaml) is built
in a one-robot pick cell sized to its reach, then checked for: home pose, joint target tracking, end-effector
(IK) tracking. A suction pick-and-release runs on a UR10e.

OMNI_KIT_ACCEPT_EULA=YES python scripts/accept/phase3.py [--only NAME ...]
"""

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

TAG = "SCENARIO "
ROOT = Path(__file__).resolve().parents[2]
TRACK_TOL = 0.01  # rad
IK_POS_TOL = 0.005  # m
IK_ROT_TOL = 0.01  # rad


def cell_layout(name: str):
    """A one-robot pick cell whose lanes scale with the robot's reach."""
    from isaac_cells.layout.cells import PickCellGeometry, pick_cell
    from isaac_cells.layout.generators import line
    from isaac_cells.robots import ROBOTS

    reach = ROBOTS[name].reach
    k = reach / 1.733
    g = PickCellGeometry(
        belt_width=min(0.9, 0.4 * reach),
        arm_lane=1.0928 * k,
        out_lane=2.1857 * k,
        min_base_distance=0.6 * k,
    )
    return line(1, pick_cell(name, n_robots=1, reach=reach, geometry=g))


def robot_scenario(name: str) -> dict:
    from isaac_cells.robots import ROBOTS
    from isaac_cells.sim.builder import build
    from isaac_cells.spatial import Transform, rotation_error

    model = ROBOTS[name]
    layout = cell_layout(name)
    position_only = len(model.arm_joints) < 6
    if position_only:
        layout.machine("c0_robot_1").params["ik"] = {"position_only": True}
    t0 = time.perf_counter()
    world = build(layout, sources={"source": {"limit": 0}})
    load_s = time.perf_counter() - t0
    robot = world.robots["c0_robot_1"]
    world.run(0.5)
    home_err = float(np.abs(robot.joint_positions() - np.array(model.home)).max())

    lo, hi = robot.joint_limits()
    target = np.clip(np.array(model.home) + 0.2, lo + 0.05, hi - 0.05)
    robot.set_joint_positions(target)
    settle = None
    for k in range(1, 9):  # 2 s in 0.25 s slices
        world.run(0.25)
        if settle is None and np.abs(robot.joint_positions() - target).max() <= TRACK_TOL:
            settle = 0.25 * k
    track_err = float(np.abs(robot.joint_positions() - target).max())

    robot.set_joint_positions(np.array(model.home))
    world.run(1.0)
    start = robot.tool_pose()
    goal = Transform.of(start.p + np.array([0.1, 0.1, -0.1]), start.q)
    robot.set_ee_pose(goal)
    world.run(2.0)
    tool = robot.tool_pose()
    pos_err = float(np.linalg.norm(goal.p - tool.p))
    rot_err = 0.0 if position_only else float(np.linalg.norm(rotation_error(goal.q, tool.q)))
    down = robot.tool_pose().inverse().q  # report which tool axis points down (approach axis)
    axes = Transform.of((0, 0, 0), down).apply  # world -z in tool frame
    approach = np.round(axes((0, 0, -1)), 3).tolist()
    return {
        "robot": name,
        "urdf": model.is_urdf,
        "load_s": round(load_s, 1),
        "home_err_rad": round(home_err, 4),
        "track_err_rad": round(track_err, 4),
        "track_settle_s": settle,
        "ik_pos_err_m": round(pos_err, 4),
        "ik_rot_err_rad": round(rot_err, 4),
        "ik_position_only": position_only,
        "world_down_in_tool": approach,
        "pass": home_err <= TRACK_TOL
        and track_err <= TRACK_TOL
        and pos_err <= IK_POS_TOL
        and rot_err <= IK_ROT_TOL,
    }


def suction(name: str = "ur10e") -> dict:
    """Pick a box off the stopped feed belt with suction, lift it, release it."""
    from isaac_cells.items import ItemSampler
    from isaac_cells.layout.geometry import Pose
    from isaac_cells.sim.builder import build
    from isaac_cells.spatial import Transform

    layout = cell_layout(name)
    world = build(layout, sources={"source": {"limit": 0}}, item_mix={"cube_box_26cm": 1.0})
    robot = world.robots["c0_robot_1"]
    gripper = robot.gripper
    assert gripper is not None
    world.run(0.5)
    home_tool = robot.tool_pose()
    spec = ItemSampler({"cube_box_26cm": 1.0}, seed=0).sample()
    half = spec.size_m[2] / 2
    top_z = float(layout.machine("c0_feed_1").params.get("top_z", world.cfg.belt_top_z))
    base = layout.machine("c0_robot_1").pose  # the feed line runs along y = 0 in front of the robot
    world.items.spawn(spec, Pose(base.x, 0.0, top_z + half + 0.01), "test", world.time)
    world.run(0.5)
    slot = world.items.active()[0]
    box = lambda: world.items.positions()[slot]  # noqa: E731
    top = box() + np.array([0, 0, half])
    robot.set_ee_pose(Transform.of(top + np.array([0, 0, 0.05]), home_tool.q))
    world.run(1.5)
    robot.set_ee_pose(Transform.of(top + np.array([0, 0, 0.005]), home_tool.q))
    gripper.command(True)
    world.run(1.5)
    held = gripper.holding == slot
    z0 = float(box()[2])
    robot.set_ee_pose(Transform.of(top + np.array([0, 0, 0.3]), home_tool.q))
    world.run(2.0)
    lifted = float(box()[2]) - z0
    gripper.command(False)
    world.run(1.5)
    dropped = float(box()[2]) - (z0 + lifted)
    return {
        "robot": name,
        "attached": held,
        "lift_m": round(lifted, 3),
        "after_release_dz_m": round(dropped, 3),
        "pass": held and lifted > 0.25 and dropped < -0.2,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    from isaac_cells.sim import launch

    launch(headless=True)
    from isaac_cells.robots import ROBOTS, load_robots

    load_robots(ROOT / "examples/robots/robots.yaml")
    scenarios: dict[str, Callable[[], dict]] = {
        f"robot_{n}": (lambda n=n: robot_scenario(n)) for n in ROBOTS.names()
    }
    scenarios["suction"] = suction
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
