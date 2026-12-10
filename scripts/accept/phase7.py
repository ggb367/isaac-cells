"""Phase 7 acceptance: fault hooks below the controller. One JSON line per scenario.

OMNI_KIT_ACCEPT_EULA=YES python scripts/accept/phase7.py [--quick] [--only NAME ...]
"""

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

TAG = "SCENARIO "


@dataclass
class Sweep:
    """Commands every arm joint to swing about home (the controller keeps commanding motion)."""

    home: dict
    amp: float = 0.3
    keys: list = field(default_factory=list)
    sees: bool = False

    def spec(self):
        from isaac_cells.control import ControllerSpec

        return ControllerSpec(period=0.05, sees_faults=self.sees)

    def reset(self, ctx) -> None:
        pass

    def act(self, obs, ctx):
        self.keys.append({m: sorted(o) for m, o in obs.items()})
        s = self.amp * math.sin(ctx.time * 2.0)
        return {m: {"joint_position": np.asarray(self.home[m]) + s} for m in obs}


def straight(length: float, speed: float):
    from isaac_cells.layout import machines as mk
    from isaac_cells.layout.builder import LayoutBuilder

    b = LayoutBuilder()
    b.add(mk.source("src", 0.9))
    b.attach(mk.conveyor("belt", length, 0.9, speed=speed), mk.ENTRY, "src", mk.EXIT)
    b.attach(mk.sink("sink", 0.9), mk.ENTRY, "belt", mk.EXIT)
    return b.build()


def joint_lock() -> dict:
    """Joints 0 and 1 locked (active mode) while the controller keeps swinging every joint."""
    from isaac_cells.control import Runtime
    from isaac_cells.faults import At, Fault, FaultInjector
    from isaac_cells.layout.generators import line
    from isaac_cells.sim.builder import build
    from isaac_cells.sim.plant import SimPlant

    world = build(line(1), sources={"source": {"rate": 0}})
    plant = SimPlant(world)
    rt = Runtime(plant)
    rid = world.select(kind="robot")[0]
    rt.attach(Sweep({rid: world.robots[rid].model.home}), [rid])
    rt.add_faults(FaultInjector([At(Fault("joint_lock", rid, {"joints": [0, 1]}), 1.0)]))
    rt.run(1.2)
    locked = plant._lock_at[rid]
    qs = []
    rt.run(5.0, on_tick=lambda r: qs.append(world.robots[rid].joint_positions().copy()))
    q = np.array(qs)
    err = max(float(np.max(np.abs(q[:, j] - a))) for j, a in locked.items())
    free = float(np.ptp(q[:, 2]))
    return {
        "lock_error_rad": round(err, 5),
        "free_joint_range_rad": round(free, 3),
        "pass": err < 0.01 and free > 0.2,
    }


def belt_slow() -> dict:
    """A 0.5 m/s belt slowed to half: an item's measured speed is 0.25 m/s within 5%."""
    from isaac_cells.control import Runtime
    from isaac_cells.faults import At, Fault, FaultInjector
    from isaac_cells.sim.builder import build
    from isaac_cells.sim.plant import SimPlant

    world = build(
        straight(6.0, 0.5), item_mix={"cube_box_26cm": 1.0}, sources={"src": {"rate": 12, "limit": 1}}
    )
    world.start_belts()
    rt = Runtime(SimPlant(world))
    rt.add_faults(FaultInjector([At(Fault("belt_slow", "belt", {"scale": 0.5}), 0.0)]))
    rt.run(3.0)
    slot = world.items.active()[0]
    x0, t0 = float(world.items.positions()[slot, 0]), world.time
    rt.run(8.0)
    v = (float(world.items.positions()[slot, 0]) - x0) / (world.time - t0)
    return {"set_mps": 0.25, "measured_mps": round(v, 4), "pass": abs(v - 0.25) / 0.25 <= 0.05}


def diverter_stuck(n: int) -> dict:
    """A round-robin controller alternates the diverter; stuck on one exit, every box goes there."""
    from isaac_cells.control import RoundRobin, Runtime
    from isaac_cells.faults import At, Fault, FaultInjector
    from isaac_cells.layout import machines as mk
    from isaac_cells.layout.builder import LayoutBuilder
    from isaac_cells.sim.builder import build
    from isaac_cells.sim.plant import SimPlant

    b = LayoutBuilder()
    b.add(mk.source("src", 0.9))
    b.attach(mk.conveyor("trunk", 3.0, 0.9, speed=0.5), mk.ENTRY, "src", mk.EXIT)
    b.attach(mk.diverter("div", 0.9, speed=0.5), mk.ENTRY, "trunk", mk.EXIT)
    for port, name in (("straight", "a"), ("branch_0", "b")):
        b.attach(mk.conveyor(f"belt_{name}", 3.0, 0.9, speed=0.5), mk.ENTRY, "div", port)
        b.attach(mk.sink(f"sink_{name}", 0.9), mk.ENTRY, f"belt_{name}", mk.EXIT)
    world = build(b.build(), seed=2, sources={"src": {"rate": 15, "limit": n}})
    world.start_belts()
    rt = Runtime(SimPlant(world))
    rr = RoundRobin(period=4.0)
    binding = rt.attach(rr, ["div"])
    rt.add_faults(FaultInjector([At(Fault("diverter_stuck", "div", {"exit": "branch_0"}), 0.0)]))
    rt.run(n * 4.0 + 20.0)
    a, bb = world.sinks["sink_a"].count, world.sinks["sink_b"].count
    return {
        "straight": a,
        "branch": bb,
        "route_commands": binding.calls,
        "lost": len(world.lost),
        "pass": bb == n and a == 0 and not world.lost and binding.calls > n,
    }


def hidden_keys() -> dict:
    """A controller with faults hidden sees the same observation keys with and without faults."""
    from isaac_cells.control import Runtime
    from isaac_cells.faults import At, Fault, FaultInjector
    from isaac_cells.layout.generators import line
    from isaac_cells.sim.builder import build
    from isaac_cells.sim.plant import SimPlant

    world = build(line(1), sources={"source": {"rate": 0}})
    rt = Runtime(SimPlant(world))
    r1, r2 = world.select(kind="robot")
    home = {r: world.robots[r].model.home for r in (r1, r2)}
    hidden, visible = Sweep(home), Sweep(home, sees=True)
    rt.attach(hidden, [r1])
    rt.attach(visible, [r2])
    faults = [("suction_worn", {"success": 0.3}), ("joint_velocity_limit", {"scale": 0.5})]
    rt.add_faults(FaultInjector([At(Fault(m, r, p), 0.5) for r in (r1, r2) for m, p in faults]))
    rt.run(1.5)
    before, after = hidden.keys[0][r1], hidden.keys[-1][r1]
    return {
        "hidden_keys_same": before == after,
        "visible_sees": "faults" in visible.keys[-1][r2],
        "pass": before == after and "faults" not in after and "faults" in visible.keys[-1][r2],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    from isaac_cells.sim import launch

    launch(headless=True)
    scenarios: dict[str, Callable[[], dict]] = {
        "joint_lock": joint_lock,
        "belt_slow": belt_slow,
        "diverter_stuck": lambda: diverter_stuck(50),
        "hidden_keys": hidden_keys,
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
