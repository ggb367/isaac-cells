"""Faults over time, and the injector that starts and repairs them on a running plant. Pure Python.

Faults are scheduled, random (a seeded faulted share of time) or triggered by events, each with a repair
time and a fail mode.

The injector runs inside the runtime (``Runtime.add_faults``): each tick it starts due faults, repairs
faults whose repair time has passed, and sends each changed machine's merged effects to the plant
(``plant.set_faults(machine_id, effects)``). Every start and repair goes on ``ctx.events`` (and so into
recorded episodes). Controllers see active faults in their observations (key ``faults``) only if attached
with ``sees_faults=True``; hidden, their observation keys are the same as without faults.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

from isaac_cells.control.events import Event

from .models import FAULT_MODELS, Effects, merge
from .repair import RepairTime, sample_repair

if TYPE_CHECKING:
    from isaac_cells.control.runtime import Runtime

FailMode = Literal["active", "freeze"]


@dataclass
class Fault:
    """One fault on one machine.

    ``repair_time``: seconds, a distribution (``{"dist": ...}``) or ``None`` (until
    ``FaultInjector.clear``). ``fail_mode``: ``active`` keeps the machine working under the fault's effects,
    ``freeze`` locks it out until repair.
    """

    model: str
    machine: str
    params: dict[str, Any] = field(default_factory=dict)
    repair_time: RepairTime = None
    fail_mode: FailMode = "active"
    fault_id: int = -1
    started: float | None = None
    repair_at: float | None = None

    def effects(self) -> Effects:
        """The plant effects of this fault, with its fail mode."""
        e = dict(FAULT_MODELS[self.model](self.params))
        if self.fail_mode == "freeze":
            e["locked"] = True
        return e

    def as_dict(self) -> dict[str, Any]:
        """JSON-able form (for events and observations)."""
        return {
            "fault_id": self.fault_id,
            "model": self.model,
            "machine": self.machine,
            "params": dict(self.params),
            "fail_mode": self.fail_mode,
            "started": self.started,
            "repair_at": self.repair_at,
        }


class Schedule(Protocol):
    """Decides when faults start."""

    def due(self, now: float, rng: np.random.Generator) -> list[Fault]:
        """Faults starting at or before ``now`` (each returned once)."""
        ...

    def on_event(self, event: Event, now: float) -> None:
        """React to an event (for triggered faults)."""
        ...


@dataclass
class At:
    """``fault`` starts at time ``at``."""

    fault: Fault
    at: float
    _done: bool = False

    def due(self, now: float, rng: np.random.Generator) -> list[Fault]:
        """The fault, once ``at`` has passed."""
        if self._done or now + 1e-9 < self.at:
            return []
        self._done = True
        return [replace(self.fault)]

    def on_event(self, event: Event, now: float) -> None:
        """Not triggered by events."""


@dataclass
class OnEvent:
    """``fault`` starts ``delay`` seconds after each event of ``kind`` (on ``machine``, if given)."""

    fault: Fault
    kind: str
    machine: str | None = None
    delay: float = 0.0
    once: bool = True
    _pending: list[float] = field(default_factory=list)
    _fired: int = 0

    def on_event(self, event: Event, now: float) -> None:
        """Arm on a matching event."""
        match = event.kind == self.kind and (self.machine is None or event.machine == self.machine)
        if match and not (self.once and (self._fired or self._pending)):
            self._pending.append(event.time + self.delay)

    def due(self, now: float, rng: np.random.Generator) -> list[Fault]:
        """Faults whose delay has passed."""
        ready = [t for t in self._pending if t <= now + 1e-9]
        self._pending = [t for t in self._pending if t > now + 1e-9]
        self._fired += len(ready)
        return [replace(self.fault) for _ in ready]


@dataclass
class Random:
    """Seeded random faults: each of ``machines`` is faulted about ``share`` of the time.

    Time between a repair and the next fault is exponential with mean ``mean_repair * (1 - share) / share``;
    each fault's ``repair_time`` defaults to exponential with mean ``mean_repair`` (override with
    ``repair_time``). ``models`` maps machine kind or id to ``(model, params)`` choices, drawn uniformly.
    """

    machines: Sequence[str]
    models: Sequence[tuple[str, dict[str, Any]]]
    share: float = 0.05
    mean_repair: float = 30.0
    repair_time: RepairTime = None
    fail_mode: FailMode = "active"
    start_after: float = 0.0
    _next: dict[str, float] = field(default_factory=dict)
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0), repr=False)

    def _gap(self, rng: np.random.Generator) -> float:
        return float(rng.exponential(self.mean_repair * (1 - self.share) / max(self.share, 1e-9)))

    def due(self, now: float, rng: np.random.Generator) -> list[Fault]:
        """Faults whose random start time has passed (one at a time per machine)."""
        out = []
        for mid in self.machines:
            if mid not in self._next:
                self._next[mid] = self.start_after + self._gap(rng)
            if now + 1e-9 < self._next[mid]:
                continue
            model, params = self.models[int(rng.integers(len(self.models)))]
            repair = self.repair_time or {"dist": "exponential", "mean": self.mean_repair}
            out.append(Fault(model, mid, dict(params), repair, self.fail_mode))
            self._next[mid] = np.inf  # the next start is drawn on repair
        return out

    def on_event(self, event: Event, now: float) -> None:
        """Draw the next start after a repair of one of its machines."""
        if event.kind == "repair" and event.machine in self._next:
            self._next[event.machine] = now + self._gap(self._rng)


@dataclass
class FaultInjector:
    """Starts, repairs and reports faults on a runtime's plant. Seeded: same seed, same fault sequence."""

    schedules: list[Schedule] = field(default_factory=list)
    seed: int = 0
    active: dict[int, Fault] = field(default_factory=dict)
    history: list[Fault] = field(default_factory=list)
    _ids: itertools.count = field(default_factory=itertools.count)
    _runtime: Runtime | None = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        for i, s in enumerate(self.schedules):
            if isinstance(s, Random):  # each random schedule its own stream, for stable sequences
                s._rng = np.random.default_rng([self.seed, i])

    def add(self, schedule: Schedule) -> None:
        """Add a schedule."""
        if isinstance(schedule, Random):
            schedule._rng = np.random.default_rng([self.seed, len(self.schedules)])
        self.schedules.append(schedule)

    def start(self, runtime: Runtime) -> None:
        """Bind to a runtime (called by ``Runtime.add_faults``)."""
        self._runtime = runtime
        runtime.ctx.events.subscribe(self._on_event)

    def _on_event(self, event: Event) -> None:
        for s in self.schedules:
            s.on_event(event, event.time)

    def update(self, now: float) -> None:
        """Start due faults and repair finished ones."""
        changed: set[str] = set()
        for f in [f for f in self.active.values() if f.repair_at is not None and now + 1e-9 >= f.repair_at]:
            self._end(f, now, "repair")
            changed.add(f.machine)
        for s in self.schedules:
            rng = s._rng if isinstance(s, Random) else self.rng
            for f in s.due(now, rng):
                self.inject(f, now, _apply=False)
                changed.add(f.machine)
        for mid in sorted(changed):
            self._apply(mid)

    def inject(self, fault: Fault, now: float | None = None, _apply: bool = True) -> Fault:
        """Start ``fault`` now."""
        now = self._now() if now is None else now
        fault.fault_id = next(self._ids)
        fault.started = now
        repair = sample_repair(fault.repair_time, self.rng)
        fault.repair_at = None if repair is None else now + repair
        self.active[fault.fault_id] = fault
        self.history.append(fault)
        self._publish(Event(now, "fault", fault.machine, fault.as_dict()))
        if fault.fail_mode == "freeze":
            self._publish(Event(now, "lockout", fault.machine, {"fault_id": fault.fault_id}))
        if _apply:
            self._apply(fault.machine)
        return fault

    def clear(self, fault_id: int) -> None:
        """End a fault now (a manual repair)."""
        f = self.active.get(fault_id)
        if f is not None:
            self._end(f, self._now(), "repair")
            self._apply(f.machine)

    def _end(self, f: Fault, now: float, kind: str) -> None:
        del self.active[f.fault_id]
        self._publish(Event(now, kind, f.machine, {"fault_id": f.fault_id, "model": f.model}))

    def on(self, machine_id: str) -> list[Fault]:
        """Active faults on one machine."""
        return [f for f in self.active.values() if f.machine == machine_id]

    def effects(self, machine_id: str) -> Effects:
        """Merged effects of the active faults on one machine."""
        return merge([f.effects() for f in self.on(machine_id)])

    def visible(self, machine_id: str) -> list[dict[str, Any]]:
        """Active faults on one machine, as a controller that sees faults observes them."""
        return [f.as_dict() for f in self.on(machine_id)]

    def by_machine(self) -> dict[str, list[dict[str, Any]]]:
        """Every active fault by machine (privileged state)."""
        out: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for f in self.active.values():
            out[f.machine].append(f.as_dict())
        return dict(out)

    def _apply(self, machine_id: str) -> None:
        if self._runtime is None:
            return
        set_faults = getattr(self._runtime.plant, "set_faults", None)
        if set_faults is None:
            raise TypeError("this plant cannot apply faults (no set_faults)")
        set_faults(machine_id, self.effects(machine_id))

    def _publish(self, event: Event) -> None:
        if self._runtime is not None:
            self._runtime.ctx.events.publish(event)
        else:
            self._on_event(event)

    def _now(self) -> float:
        return self._runtime.plant.time if self._runtime is not None else 0.0


def scheduled(faults: Iterable[tuple[float, Fault]]) -> list[Schedule]:
    """``At`` schedules from ``(time, fault)`` pairs."""
    return [At(f, t) for t, f in faults]
