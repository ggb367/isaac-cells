"""The runtime: binds controllers to machines and steps the plant. Pure Python.

Each tick (``plant.tick`` seconds) every controller whose period has elapsed gets observations of its
machines and returns actions; ``None`` (or a missing machine) keeps the last action, which is re-applied every
tick so actions such as end-effector targets keep being tracked.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from .events import Event
from .interface import Action, ControlContext, Controller, Plant, PlantState, Supervisor, context_graph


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
class SupervisorBinding:
    """One supervisor, its period and detection delay."""

    supervisor: Supervisor
    period: float
    detection_delay: float
    machines: list[str] | None
    next_time: float = 0.0
    calls: int = 0
    pending: list[Event] = field(default_factory=list)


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
        self.supervisors: list[SupervisorBinding] = []
        self.ctx.standby = {m.machine_id for m in plant.layout.machines if m.standby}
        self.ctx.runtime = self
        self.ctx.events.subscribe(self._on_event)

    def attach_supervisor(
        self,
        supervisor: Supervisor,
        *,
        period_s: float | None = None,
        detection_delay_s: float | None = None,
    ) -> SupervisorBinding:
        """Run a supervisor; ``period_s`` and ``detection_delay_s`` override its ``spec()``."""
        spec = supervisor.spec()
        b = SupervisorBinding(
            supervisor,
            spec.period if period_s is None else period_s,
            spec.detection_delay if detection_delay_s is None else detection_delay_s,
            spec.machines,
        )
        self.supervisors.append(b)
        return b

    def _on_event(self, event: Event) -> None:
        for sb in self.supervisors:
            sb.pending.append(event)

    # spares
    def switch_in(self, spare: str, covered: str) -> None:
        """Take ``spare`` off standby and bind it to ``covered``'s controller."""
        owner = self._owner.get(covered)
        self.ctx.standby.discard(spare)
        if owner is not None and spare not in owner.machines:
            owner.machines.append(spare)
            self._owner[spare] = owner
        self.ctx.events.publish(Event(self.plant.time, "switchover", spare, {"covers": covered}))

    def switch_out(self, spare: str, covered: str | None = None) -> None:
        """Return ``spare`` to standby: unbind it; its last action is dropped."""
        owner = self._owner.pop(spare, None)
        if owner is not None:
            owner.machines.remove(spare)
            owner.last.pop(spare, None)
        self.ctx.setpoints.pop(spare, None)
        self.ctx.standby.add(spare)
        self.ctx.events.publish(Event(self.plant.time, "handback", spare, {"covers": covered}))

    def privileged_state(self) -> PlantState:
        """Plant state plus active faults; spares on standby and locked-out machines get capacity 0."""
        state = self.plant.state()
        if self.faults is not None:
            state.faults = self.faults.by_machine()
        for mid in self.ctx.standby:
            state.machines.setdefault(mid, {}).update(standby=True, capacity=0.0)
        for st in state.machines.values():
            if st.get("locked"):
                st["capacity"] = 0.0
        return state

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
        """Bind ``controller`` to ``machines`` (before or during a run).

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
        if self._started:  # attached mid-run: reset it now, as the first step resets the others
            self.ctx.state = self.plant.state() if b.privileged else None
            controller.reset(self.ctx)
        return b

    def _observe(self, binding: Binding) -> dict[str, dict[str, Any]]:
        obs = {}
        for mid in binding.machines:
            if mid in self.ctx.standby:
                continue  # a spare on standby is not observed and gets no actions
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
        for sb in self.supervisors:
            state = self._supervise(sb, now, state)
        if not self._started:
            for b in self.bindings:
                self.ctx.state = self.plant.state() if b.privileged else None
                b.controller.reset(self.ctx)
            self._started = True
        for b in self.bindings:
            if now + 1e-9 < b.next_time:
                continue
            if b.privileged and state is None:
                state = self.privileged_state()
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
                if mid not in self.ctx.standby:
                    self.plant.apply(mid, action)
        self.plant.advance(self.plant.tick)

    def _supervise(self, sb: SupervisorBinding, now: float, state: PlantState | None) -> PlantState | None:
        """Deliver detected events; plan every period and after each detected event."""
        if not sb.calls and sb.next_time == 0.0:
            self.ctx.state = state = state or self.privileged_state()
            sb.supervisor.reset(self.ctx)
        due = [e for e in sb.pending if e.time + sb.detection_delay <= now + 1e-9]
        if due:
            sb.pending = [e for e in sb.pending if e not in due]
            for e in due:
                sb.supervisor.on_event(e, self.ctx)
        if not due and now + 1e-9 < sb.next_time:
            return state
        state = state or self.privileged_state()
        self.ctx.state = state
        setpoints = sb.supervisor.plan(state, self.ctx)
        sb.calls += 1
        if now + 1e-9 >= sb.next_time:
            sb.next_time = max(sb.next_time + sb.period, now)
        for mid, sp in (setpoints or {}).items():
            if sb.machines is not None and mid not in sb.machines:
                raise ValueError(f"supervisor wrote a setpoint for {mid!r}, which it may not command")
            if sp is None:
                self.ctx.setpoints.pop(mid, None)
            else:
                self.ctx.setpoints[mid] = sp
        for r in self.recorders:
            on_plan = getattr(r, "on_plan", None)
            if on_plan is not None:
                on_plan(now, sb, setpoints)
        return state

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
