"""Fault models: what a fault does to a machine, as ``effects`` the plant applies below the controller.

A model maps its ``params`` to effects. The plant (``sim.plant.SimPlant.set_faults`` or a fake) knows how to
apply each effect key to each machine kind:

- ``joint_lower`` / ``joint_upper``: per-joint position limits (``None`` = unchanged);
- ``lock_joints``: joint indices held at their angle when the fault starts (a zero-width limit);
- ``joint_velocity_scale``: multiplies the joints' velocity limits (one number, or one per joint);
- ``suction_success``: multiplies the suction cup's grasp success probability; ``drop``: release now;
- ``speed_scale``: multiplies a belt's (or diverter's) commanded speed;
- ``stuck_route``: a diverter stays on this exit whatever it is commanded;
- ``locked``: the machine is locked out (``fail_mode="freeze"``): it holds still and ignores actions.

New models are added with ``FAULT_MODELS.add`` (or the decorator).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from isaac_cells.registry import Registry

Effects = dict[str, Any]
FaultModel = Callable[[dict[str, Any]], Effects]
FAULT_MODELS: Registry[FaultModel] = Registry("fault model")


@FAULT_MODELS.register("joint_position_limit")
def joint_position_limit(p: dict[str, Any]) -> Effects:
    """Reduced joint position limits: ``lower`` and ``upper`` lists (``None`` entries keep a limit)."""
    return {"joint_lower": p.get("lower"), "joint_upper": p.get("upper")}


@FAULT_MODELS.register("joint_lock")
def joint_lock(p: dict[str, Any]) -> Effects:
    """Joints ``joints`` (indices into the arm joints) locked where they are."""
    return {"lock_joints": [int(j) for j in p["joints"]]}


@FAULT_MODELS.register("joint_velocity_limit")
def joint_velocity_limit(p: dict[str, Any]) -> Effects:
    """Joint velocity limits scaled by ``scale`` (0 to 1)."""
    return {"joint_velocity_scale": float(p["scale"])}


@FAULT_MODELS.register("suction_worn")
def suction_worn(p: dict[str, Any]) -> Effects:
    """A worn cup: each grasp succeeds with probability ``success`` (times the nominal one)."""
    return {"suction_success": float(p.get("success", 0.5))}


@FAULT_MODELS.register("suction_failed")
def suction_failed(p: dict[str, Any]) -> Effects:
    """A failed cup: no grasp succeeds and a held item drops."""
    return {"suction_success": 0.0, "drop": True}


@FAULT_MODELS.register("belt_slow")
def belt_slow(p: dict[str, Any]) -> Effects:
    """A belt (or diverter) runs at ``scale`` times its commanded speed."""
    return {"speed_scale": float(p["scale"])}


@FAULT_MODELS.register("belt_stop")
def belt_stop(p: dict[str, Any]) -> Effects:
    """A belt (or diverter) stops."""
    return {"speed_scale": 0.0}


@FAULT_MODELS.register("diverter_stuck")
def diverter_stuck(p: dict[str, Any]) -> Effects:
    """A diverter stuck on exit ``exit``."""
    return {"stuck_route": str(p["exit"])}


def merge(effects: list[Effects]) -> Effects:
    """Combine the effects of every active fault on one machine.

    Scales multiply, locks add up, limits take the tighter value; for anything else the later fault wins.
    """
    out: Effects = {}
    for e in effects:
        for k, v in e.items():
            if v is None:
                continue
            if k in out and (k.endswith("_scale") or k == "suction_success"):
                both = np.asarray(out[k], float) * np.asarray(v, float)  # per joint: elementwise
                out[k] = both.tolist() if both.ndim else float(both)
            elif k in ("lock_joints", "blocked_zones") and k in out:
                out[k] = sorted(set(out[k]) | set(v))
            elif k in ("joint_lower", "joint_upper") and k in out:
                pick = max if k == "joint_lower" else min
                out[k] = [
                    b if a is None else a if b is None else pick(a, b) for a, b in zip(out[k], v, strict=True)
                ]
            elif k in ("drop", "locked"):
                out[k] = bool(out.get(k)) or bool(v)
            else:
                out[k] = v
    return out


@FAULT_MODELS.register("buffer_zone_blocked")
def buffer_zone_blocked(p: dict[str, Any]) -> Effects:
    """Buffer zones ``zones`` (indices, upstream first) stopped: a jammed zone."""
    return {"blocked_zones": [int(z) for z in p["zones"]]}
