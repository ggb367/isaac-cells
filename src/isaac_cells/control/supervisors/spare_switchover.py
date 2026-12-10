"""Spare switchover: puts a spare in for a faulted machine it covers, and back on standby on repair.

On a fault event for a covered machine (``detection_delay`` after it happens), after ``switchover_time``
(fixed or a seeded distribution; ``hot`` and ``cold`` presets) the spare comes off standby and is bound to the
covered machine's controller. On repair it hands back once it holds nothing, and returns to standby.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from isaac_cells.faults.repair import RepairTime, sample_repair

from ..events import Event
from ..interface import ControlContext, PlantState, Setpoint, SupervisorSpec

PRESETS: dict[str, float] = {"hot": 5.0, "cold": 30.0}  # seconds: powered and homed / powered down


@dataclass
class SpareSwitchover:
    """Spares (``standby=True`` machines with ``covers``) take over covered machines that fault."""

    mode: Literal["hot", "cold"] = "hot"
    switchover_time: RepairTime = None
    detection_delay: float = 0.0
    period: float = 0.5
    seed: int = 0
    active: dict[str, str] = field(default_factory=dict)  # spare -> covered machine
    log: list[tuple[float, str, str, str]] = field(default_factory=list)  # (time, kind, spare, covered)
    _due: list[tuple[float, str, str, str]] = field(default_factory=list)
    _covers: dict[str, list[str]] = field(default_factory=dict)

    def spec(self) -> SupervisorSpec:
        """Short period: switchovers happen on time."""
        return SupervisorSpec(self.period, self.detection_delay, machines=[])

    def reset(self, ctx: ControlContext) -> None:
        """Index which spares cover which machines."""
        self._rng = np.random.default_rng(self.seed)
        self._covers = {}
        for m in ctx.layout.machines:
            for c in m.covers:
                self._covers.setdefault(c, []).append(m.machine_id)
        self.active.clear()
        self._due.clear()

    def _delay(self) -> float:
        spec = self.switchover_time if self.switchover_time is not None else PRESETS[self.mode]
        return float(sample_repair(spec, self._rng) or 0.0)

    def on_event(self, event: Event, ctx: ControlContext) -> None:
        """Schedule a switchover on a covered machine's fault, a handback on its repair."""
        mid = event.machine
        if mid is None or mid not in self._covers:
            return
        if event.kind == "fault":
            if mid in self.active.values() or any(c == mid for _, k, _, c in self._due if k == "in"):
                return
            free = [s for s in self._covers[mid] if s in ctx.standby and s not in self.active]
            if free:
                self._due.append((event.time + self._delay(), "in", free[0], mid))
        elif event.kind == "repair":
            for spare, covered in list(self.active.items()):
                if covered == mid:
                    self._due.append((ctx.time, "out", spare, mid))
            self._due = [d for d in self._due if not (d[1] == "in" and d[3] == mid)]

    def plan(self, state: PlantState, ctx: ControlContext) -> Mapping[str, Setpoint] | None:
        """Carry out due switchovers (a handback waits until the spare holds nothing)."""
        keep = []
        for due in self._due:
            t, kind, spare, covered = due
            if ctx.time + 1e-9 < t:
                keep.append(due)
                continue
            if kind == "in":
                ctx.runtime.switch_in(spare, covered)
                self.active[spare] = covered
            else:
                holding: Any = state.machines.get(spare, {}).get("holding")
                if holding is not None:
                    keep.append(due)
                    continue
                ctx.runtime.switch_out(spare, covered)
                self.active.pop(spare, None)
            self.log.append((ctx.time, kind, spare, covered))
        self._due = keep
        return None
