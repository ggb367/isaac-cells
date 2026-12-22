"""Plant metrics from privileged state. Pure Python; reads ``PlantState`` only, so it runs on fakes too.

Throughput per sink (delivered and overflow apart), items in transit, dwell time, and per-machine
working, blocked and starved time.

Per machine, each sample counts toward one status (``STATUS`` rules by kind, in a registry):
- ``working``: it carries or holds an item and can pass it on;
- ``blocked``: it has an item but cannot release it (it, or the machine it hands to, is stopped);
- ``starved``: nothing reaches it;
- ``standby``: a spare not switched in.
A source's blocked time is the time arrivals waited for a clear spawn spot.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from isaac_cells.control.interface import PlantState
from isaac_cells.layout.spec import LayoutSpec, MachineSpec
from isaac_cells.registry import Registry

StatusRule = Callable[["Metrics", MachineSpec, PlantState], str | None]
STATUS: Registry[StatusRule] = Registry("machine status rule")


@dataclass
class Metrics:
    """Samples ``PlantState`` every ``period`` seconds; ``summary()`` and ``rows()`` report."""

    layout: LayoutSpec
    period: float = 0.5
    warmup: float = 0.0
    time: dict[str, dict[str, float]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(float)))
    in_transit: list[int] = field(default_factory=list)
    dwell: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    counts: dict[str, int] = field(default_factory=dict)
    standby: set[str] = field(default_factory=set)
    _next: float = 0.0
    _start: float | None = None
    _last: float = 0.0
    _status: dict[str, str] = field(default_factory=dict)
    _seen_arrivals: dict[str, int] = field(default_factory=dict)
    _counts_at_start: dict[str, int] = field(default_factory=dict)
    _source_blocked_at_start: dict[str, float] = field(default_factory=dict)
    _source_blocked: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._by_id = {m.machine_id: m for m in self.layout.machines}
        self._down: dict[str, list[str]] = defaultdict(list)
        self._up: dict[str, list[str]] = defaultdict(list)
        for c in self.layout.connections:
            self._down[c.from_machine].append(c.to_machine)
            self._up[c.to_machine].append(c.from_machine)
        self.standby = {m.machine_id for m in self.layout.machines if m.standby}

    # helpers for status rules
    def downstream(self, machine_id: str) -> list[str]:
        """Machines ``machine_id`` hands items to."""
        return self._down[machine_id]

    def upstream(self, machine_id: str) -> list[str]:
        """Machines that hand items to ``machine_id``."""
        return self._up[machine_id]

    @staticmethod
    def stopped(state: PlantState, machine_id: str) -> bool:
        """Whether a machine reports a zero speed (or is locked out)."""
        st = state.machines.get(machine_id, {})
        return bool(st.get("locked")) or ("speed" in st and abs(float(st["speed"])) < 1e-6)

    def sample(self, plant: Any) -> None:
        """Call every tick: reads ``plant.state()`` only when a sample is due (state is not free)."""
        if plant.time + 1e-9 >= self._next:
            self.update(plant.state())

    def update(self, state: PlantState) -> None:
        """Feed one state; samples are taken every ``period`` after ``warmup``."""
        if state.time + 1e-9 < self._next:
            return
        self._next = state.time + self.period
        if state.time + 1e-9 < self.warmup:
            return
        on: dict[str, int] = defaultdict(int)
        for it in state.items.values():
            if it.held_by is not None:
                on[it.held_by] += 1
            elif it.machine is not None:
                on[it.machine] += 1
        self._on = on
        if self._start is None:
            self._start = state.time
            for mid, st in state.machines.items():
                if "count" in st:
                    self._counts_at_start[mid] = int(st["count"])
                    self._seen_arrivals[mid] = len(st.get("arrivals", ()))
                if "blocked_time" in st:
                    self._source_blocked_at_start[mid] = float(st["blocked_time"])
        else:  # each interval counts toward the status seen at its start
            dt = state.time - self._last
            for mid, status in self._status.items():
                self.time[mid][status] += dt
        self._status = {}
        for m in self.layout.machines:
            status = "standby" if m.machine_id in self.standby else None
            if status is None and m.kind in STATUS:
                status = STATUS[m.kind](self, m, state)
            if status is not None:
                self._status[m.machine_id] = status
        self._last = state.time
        self.in_transit.append(len(state.items))
        for mid, st in state.machines.items():
            if "count" in st:
                self.counts[mid] = int(st["count"]) - self._counts_at_start.get(mid, 0)
                arrivals = st.get("arrivals", ())
                for _, spawned, arrived in arrivals[self._seen_arrivals.get(mid, 0) :]:
                    self.dwell[mid].append(float(arrived) - float(spawned))
                self._seen_arrivals[mid] = len(arrivals)
            if "blocked_time" in st:
                self._source_blocked[mid] = float(st["blocked_time"]) - self._source_blocked_at_start.get(
                    mid, 0.0
                )

    def items_on(self, machine_id: str) -> int:
        """Items on (or held by) a machine at the last sample."""
        return self._on.get(machine_id, 0)

    @property
    def elapsed(self) -> float:
        """Seconds sampled."""
        return 0.0 if self._start is None else self._last - self._start

    def summary(self) -> dict[str, Any]:
        """Throughput per sink (items/min), delivered and overflow totals, transit, dwell and status.

        Delivered counts every sink except overflow sinks (``params["overflow"]``).
        """
        minutes = max(self.elapsed, 1e-9) / 60.0
        machines = {}
        for m in self.layout.machines:
            t = self.time.get(m.machine_id)
            if not t and m.kind != "source":
                continue
            total = max(sum(t.values()), 1e-9) if t else 1e-9
            row = {k: round(v / total, 4) for k, v in (t or {}).items()}
            if m.machine_id in self._source_blocked:
                row = {"blocked_s": round(self._source_blocked[m.machine_id], 2)}
            machines[m.machine_id] = row
        dwell = {k: round(float(np.mean(v)), 2) for k, v in self.dwell.items() if v}
        overflow = {m.machine_id for m in self.layout.machines if m.params.get("overflow")}
        delivered = sum(v for k, v in self.counts.items() if k not in overflow)
        return {
            "elapsed_s": round(self.elapsed, 2),
            "throughput_per_min": {k: round(v / minutes, 3) for k, v in self.counts.items()},
            "delivered_per_min": round(delivered / minutes, 3),
            "overflow_per_min": round((sum(self.counts.values()) - delivered) / minutes, 3),
            "in_transit_mean": round(float(np.mean(self.in_transit)), 2) if self.in_transit else 0.0,
            "in_transit_final": self.in_transit[-1] if self.in_transit else 0,
            "dwell_mean_s": dwell,
            "machines": machines,
        }

    def rows(self, **tags: Any) -> list[dict[str, Any]]:
        """One result row per machine (seconds per status), tagged, for a JSONL results file."""
        out = []
        for mid, t in sorted(self.time.items()):
            row = {**tags, "machine_id": mid, "kind": self._by_id[mid].kind}
            row.update({f"{k}_s": round(v, 3) for k, v in t.items()})
            out.append(row)
        return out


def _carrier(metrics: Metrics, m: MachineSpec, state: PlantState) -> str:
    """Belts, buffers and diverters: blocked if loaded and it or every next machine is stopped."""
    if metrics.items_on(m.machine_id) == 0:
        return "starved"
    nxt = [d for d in metrics.downstream(m.machine_id) if d in state.machines]
    if metrics.stopped(state, m.machine_id) or (nxt and all(metrics.stopped(state, d) for d in nxt)):
        return "blocked"
    return "working"


def _robot(metrics: Metrics, m: MachineSpec, state: PlantState) -> str:
    """Robots: working while holding or while an item waits where it picks.

    Blocked while holding over a stopped output, or locked out.
    """
    if state.machines.get(m.machine_id, {}).get("locked"):
        return "blocked"
    if metrics.items_on(m.machine_id):
        outs = metrics.downstream(m.machine_id)
        if outs and all(metrics.stopped(state, d) for d in outs):
            return "blocked"
        return "working"
    if any(metrics.items_on(u) for u in metrics.upstream(m.machine_id)):
        return "working"
    return "starved"


def _bin(metrics: Metrics, m: MachineSpec, state: PlantState) -> str:
    """Bins: working while they hold items, else starved (a full bin blocks the belt feeding it)."""
    return "working" if metrics.items_on(m.machine_id) else "starved"


STATUS.add("bin", _bin)
for _kind in ("conveyor", "buffer", "diverter"):
    STATUS.add(_kind, _carrier)
STATUS.add("robot", _robot)
