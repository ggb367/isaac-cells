"""Joint faults sampled as in DEFT (arXiv 2602.02895): reduced ranges, reduced velocities and locks.

Per affected joint, DEFT's kinds are:

- ``range``: the position range shrinks to 10 to 50% of the full range, about a random centre inside it;
- ``velocity``: the velocity limit shrinks to 10 to 50% of the full limit;
- ``range_velocity``: both at once (DEFT's combined type);
- ``locked``: the joint cannot move. DEFT holds it within 0.005 to 0.01 rad of a random angle; a plant joint
  locks where it is when the fault starts, so here it is held at that angle (effect ``lock_joints``).

DEFT's number of affected joints: one with probability 1/2, and each further joint half as likely as the one
before. Pure Python: a sample is a ``joint_fault`` params dict, applied by ``FAULT_MODELS["joint_fault"]``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .models import FAULT_MODELS, Effects

KINDS = ("range", "velocity", "range_velocity", "locked")
SHARE = (0.1, 0.5)  # remaining share of a joint's range or velocity limit


def joint_count(rng: np.random.Generator, n_joints: int) -> int:
    """How many joints a fault affects: P(k) proportional to 2^-k, k = 1..n_joints."""
    w = 0.5 ** np.arange(1, n_joints + 1)
    return int(rng.choice(np.arange(1, n_joints + 1), p=w / w.sum()))


def sample(
    rng: np.random.Generator,
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    count: int | None = None,
    kinds: Sequence[str] = ("locked", "range", "velocity"),
    joints: Sequence[int] | None = None,
) -> dict[str, Any]:
    """A DEFT joint fault for an arm with these position limits: ``joint_fault`` params.

    ``count`` affected joints (None: DEFT's distribution), each of a kind drawn from ``kinds``, chosen
    among ``joints`` (None: all).
    """
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    pool = list(range(len(lo))) if joints is None else [int(j) for j in joints]
    k = joint_count(rng, len(pool)) if count is None else int(count)
    out: dict[str, Any] = {"joints": []}
    for j in sorted(int(x) for x in rng.choice(pool, size=k, replace=False)):
        kind = str(rng.choice(list(kinds)))
        f: dict[str, Any] = {"joint": j, "kind": kind}
        if kind in ("range", "range_velocity"):
            width = (hi[j] - lo[j]) * rng.uniform(*SHARE)
            centre = rng.uniform(lo[j] + width / 2, hi[j] - width / 2)
            f["lower"], f["upper"] = float(centre - width / 2), float(centre + width / 2)
        if kind in ("velocity", "range_velocity"):
            f["velocity_scale"] = float(rng.uniform(*SHARE))
        out["joints"].append(f)
    return out


@FAULT_MODELS.register("joint_fault")
def joint_fault(p: dict[str, Any]) -> Effects:
    """Per-joint faults ``joints`` ([{joint, kind, lower?, upper?, velocity_scale?}]) on ``n`` arm joints."""
    n = int(p["n"])
    lower: list[float | None] = [None] * n
    upper: list[float | None] = [None] * n
    scale = [1.0] * n
    locks = []
    for f in p["joints"]:
        j = int(f["joint"])
        if f["kind"] == "locked":
            locks.append(j)
        if "lower" in f:
            lower[j], upper[j] = float(f["lower"]), float(f["upper"])
        if "velocity_scale" in f:
            scale[j] = float(f["velocity_scale"])
    out: Effects = {}
    if any(v is not None for v in lower):
        out["joint_lower"], out["joint_upper"] = lower, upper
    if any(s != 1.0 for s in scale):
        out["joint_velocity_scale"] = scale
    if locks:
        out["lock_joints"] = locks
    return out
