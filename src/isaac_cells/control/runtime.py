"""The runtime: binds controllers to machines and steps the plant. Pure Python.

Each tick (``plant.tick`` seconds) every controller whose period has elapsed gets observations of its
machines and returns actions; ``None`` (or a missing machine) keeps the last action, which is re-applied every
tick so actions such as end-effector targets keep being tracked.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from .interface import Action, ControlContext, Controller, Plant, context_graph


class Recorder(Protocol):
    """What the runtime calls on a recorder (see ``record.EpisodeRecorder``)."""

    def start(self, runtime: Runtime) -> None:
        """Bind to the runtime."""
        ...

    def on_act(self, time: float, binding: Binding, obs: Any, actions: Any) -> None:
        """One controller call: what it saw and returned."""
        ...

    def on_tick(self, runtime: Runtime) -> None:
        """After every tick."""
        ...


class FaultSource(Protocol):
    """What the runtime calls on a fault injector (see ``faults.FaultInjector``)."""

    def start(self, runtime: Runtime) -> None:
        """Bind to the runtime."""
        ...

    def update(self, now: float) -> None:
        """Start and repair faults."""
        ...

    def visible(self, machine_id: str) -> list[dict[str, Any]]:
        """Active faults on one machine."""
        ...

    def by_machine(self) -> dict[str, list[dict[str, Any]]]:
        """Every active fault by machine."""
        ...


@dataclass
class Binding:
    """One controller and the machines it controls."""

    controller: Controller
    machines: list[str]
    period: float
    privileged: bool
    sees_faults: bool = False
    next_time: float = 0.0
    calls: int = 0
    last: dict[str, Action] = field(default_factory=dict)


class Runtime:
    """Runs controllers on a plant. One machine belongs to at most one controller."""

    def __init__(self, plant: Plant) -> None:
        self.plant = plant
        self.bindings: list[Binding] = []
        self.ctx = ControlContext(plant.time, plant.layout, context_graph(plant.layout))
        self._owner: dict[str, Binding] = {}
        self._started = False
        self.recorders: list[Recorder] = []
        self.faults: FaultSource | None = None

    def add_faults(self, faults: FaultSource) -> None:
        """Run a fault injector (``faults.FaultInjector``) on this runtime's plant."""
        faults.start(self)
        self.faults = faults

    def add_recorder(self, recorder: Recorder) -> None:
        """Record every controller call and tick from now on."""
        recorder.start(self)
        self.recorders.append(recorder)

    def attach(
        self,
        controller: Controller,
        machines: Iterable[str],
        *,
        period: float | None = None,
        privileged: bool | None = None,
        sees_faults: bool | None = None,
    ) -> Binding:
        """Bind ``controller`` to ``machines``.

        ``period``, ``privileged`` and ``sees_faults`` override its ``spec()``.
        """
        spec = controller.spec()
        ids = list(machines)
        known = {m.machine_id for m in self.plant.layout.machines}
        for mid in ids:
            if mid not in known:
                raise KeyError(f"no machine {mid!r} in the layout")
            if mid in self._owner:
                raise ValueError(f"machine {mid!r} already has a controller")
        b = Binding(
            controller,
            ids,
            period if period is not None else spec.period,
            spec.privileged if privileged is None else privileged,
            spec.sees_faults if sees_faults is None else sees_faults,
        )
        for mid in ids:
            self._owner[mid] = b
        self.bindings.append(b)
        return b

    def _observe(self, binding: Binding) -> dict[str, dict[str, Any]]:
        obs = {}
        for mid in binding.machines:
            o = self.plant.observe(mid)
            if mid in self.ctx.setpoints:
                o["setpoint"] = self.ctx.setpoints[mid]
            if binding.sees_faults:
                o["faults"] = self.faults.visible(mid) if self.faults is not None else []
            obs[mid] = o
        return obs

    def step(self) -> None:
        """One tick: run due controllers, apply (held) actions, advance the plant."""
        now = self.plant.time
        self.ctx.time = now
        if self.faults is not None:
            self.faults.update(now)
        state = None
        if not self._started:
            for b in self.bindings:
                self.ctx.state = self.plant.state() if b.privileged else None
                b.controller.reset(self.ctx)
            self._started = True
        for b in self.bindings:
            if now + 1e-9 < b.next_time:
                continue
            if b.privileged and state is None:
                state = self.plant.state()
                if self.faults is not None:
                    state.faults = self.faults.by_machine()
            self.ctx.state = state if b.privileged else None
            obs = self._observe(b)
            actions = b.controller.act(obs, self.ctx)
            for r in self.recorders:
                r.on_act(now, b, obs, actions)
            b.calls += 1
            b.next_time = max(b.next_time + b.period, now)
            if actions:
                for mid, action in actions.items():
                    if self._owner.get(mid) is not b:
                        raise ValueError(
                            f"controller returned an action for {mid!r}, which it does not control"
                        )
                    b.last[mid] = dict(action)
        for b in self.bindings:
            for mid, action in b.last.items():
                self.plant.apply(mid, action)
        self.plant.advance(self.plant.tick)

    def run(
        self,
        seconds: float,
        on_tick: Callable[[Runtime], None] | None = None,
        recorder: Recorder | None = None,
    ) -> None:
        """Run for ``seconds`` of simulated time.

        ``on_tick`` is called after every tick; ``recorder`` is added for this and later runs (close it
        yourself).
        """
        if recorder is not None and recorder not in self.recorders:
            self.add_recorder(recorder)
        end = self.plant.time + seconds - 1e-9
        while self.plant.time < end:
            self.step()
            for r in self.recorders:
                r.on_tick(self)
            if on_tick is not None:
                on_tick(self)
