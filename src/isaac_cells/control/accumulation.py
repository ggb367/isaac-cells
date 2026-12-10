"""Zero-pressure accumulation: the default buffer controller. Pure Python.

A buffer's zones run so that items queue one per zone without touching. From the last zone backwards:

- the last zone runs while its photo eye is clear (bring the item up to the end), or while the machine after
  the buffer runs (``release``);
- any other zone runs while its eye is clear, while the item at its eye already belongs to the next zone
  (it is leaving), or while the next zone runs and holds nothing else.

So a stopped item waits at the end of its zone, the next one stops a zone behind it, and on release the
queue leaves in order (FIFO) with a zone of gap between items. Belts attached to the same controller that
feed a buffer are gated: they stop while the buffer's first zone holds an item and is stopped (a full buffer
blocks the machine feeding it), else run at their setpoint or nominal speed. Buffers follow a ``speed``
setpoint as their zone speed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .interface import Action, ControlContext, ControllerSpec, Observation


def zone_run(obs: Mapping[str, Any]) -> list[bool]:
    """Which zones of one buffer should run, from its observation."""
    blocked: list[bool] = list(obs["zone_blocked"])
    at_eye: list[Any] = list(obs.get("zone_eye_item", [None] * len(blocked)))
    items: list[list[int]] = [list(z) for z in obs.get("zone_items", [[] for _ in blocked])]
    n = len(blocked)
    run = [False] * n
    for k in reversed(range(n)):
        leaving = blocked[k] and at_eye[k] is not None and k + 1 < n and at_eye[k] in items[k + 1]
        if k == n - 1:
            run[k] = not blocked[k] or bool(obs.get("release", True))
        else:
            ahead_free = all(i == at_eye[k] for i in items[k + 1])
            run[k] = not blocked[k] or leaving or (run[k + 1] and ahead_free)
    return run


@dataclass
class ZeroPressureAccumulation:
    """Runs buffers zone by zone; gates the belts feeding them (attach those to the same controller)."""

    period: float = 0.05

    def spec(self) -> ControllerSpec:
        """Fast: zones must stop as an item reaches an eye."""
        return ControllerSpec(period=self.period)

    def reset(self, ctx: ControlContext) -> None:
        """Nothing to reset."""

    def act(self, obs: Mapping[str, Observation], ctx: ControlContext) -> dict[str, Action]:
        """Zone speeds for buffers; run or stop for the belts feeding them."""
        out: dict[str, Action] = {}
        accepts: dict[str, bool] = {}
        for mid, o in obs.items():
            m = ctx.layout.machine(mid)
            if m.kind != "buffer":
                continue
            speed = float((o.get("setpoint") or {}).get("speed", m.params.get("speed", 0.3)))
            run = zone_run(o)
            out[mid] = {"zone_speed": [speed if r else 0.0 for r in run]}
            items0 = o.get("zone_items", [[]])[0]
            accepts[mid] = run[0] or not items0
        feeds = {c.from_machine: c.to_machine for c in ctx.layout.connections if c.by_ports}
        for mid, o in obs.items():
            m = ctx.layout.machine(mid)
            if m.kind == "buffer":
                continue
            speed = float((o.get("setpoint") or {}).get("speed", m.params.get("speed", 0.3)))
            nxt = feeds.get(mid)
            out[mid] = {"speed": speed if nxt is None or accepts.get(nxt, True) else 0.0}
        return out
