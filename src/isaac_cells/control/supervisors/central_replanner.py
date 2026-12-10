"""The central replanner: the default supervisor, modelling how plants replan today. Pure Python.

Every ``period``, and right after it detects a fault or repair (``detection_delay`` after it happens), it
solves a maximum flow over machine capacities (``control.flow.max_flow``) and writes setpoints:

- diverters: ``{"split": {exit_port: share}}``, the share of items each exit should get, in proportion to
  the flow each exit can carry at saturation (so a cell with twice the capacity gets twice the items);
- belts and buffers: ``{"speed": nominal}``;
- robots: ``{"active": bool, "rate": items/s}``.

``degraded_capacity="remove"`` (default) gives a faulted machine capacity 0 until it learns of the repair;
``"estimate"`` gives it ``estimates[model]`` times its nominal capacity (by fault model; default 0.5).
Spares on standby have capacity 0.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ..events import Event
from ..flow import MaxFlowPlan, machine_capacity, max_flow
from ..interface import ControlContext, PlantState, Setpoint, SupervisorSpec

SATURATE = 1e3  # items/s offered when computing splits at saturation


@dataclass
class CentralReplanner:
    """Maximum-flow replanning on a period and on detected faults and repairs."""

    period: float = 5.0
    detection_delay: float = 2.0
    solver: Literal["maxflow", "mincost"] = "maxflow"
    degraded_capacity: Literal["remove", "estimate"] = "remove"
    estimates: dict[str, float] = field(default_factory=dict)
    capacities: dict[str, float] = field(default_factory=dict)
    plan_: MaxFlowPlan | None = None
    known: dict[str, dict[int, str]] = field(default_factory=lambda: defaultdict(dict))
    history: list[tuple[float, dict[str, Any]]] = field(default_factory=list)

    def spec(self) -> SupervisorSpec:
        """Period and detection delay."""
        return SupervisorSpec(self.period, self.detection_delay)

    def reset(self, ctx: ControlContext) -> None:
        """Forget known faults."""
        self.known.clear()
        self.history.clear()

    def on_event(self, event: Event, ctx: ControlContext) -> None:
        """Learn of faults and repairs (already delayed by the runtime)."""
        if event.machine is None:
            return
        fid = int(event.data.get("fault_id", -1))
        if event.kind == "fault":
            self.known[event.machine][fid] = str(event.data.get("model", ""))
        elif event.kind == "repair":
            self.known[event.machine].pop(fid, None)

    def capacity(self, ctx: ControlContext) -> dict[str, float]:
        """Capacity per machine as the replanner believes it now (items/s)."""
        cap = {m.machine_id: machine_capacity(m) for m in ctx.layout.machines}
        cap.update(self.capacities)
        for mid, faults in self.known.items():
            if not faults:
                continue
            if self.degraded_capacity == "remove":
                cap[mid] = 0.0
            else:
                for model in faults.values():
                    cap[mid] *= float(self.estimates.get(model, 0.5))
        for mid in ctx.standby:
            cap[mid] = 0.0
        return cap

    def plan(self, state: PlantState, ctx: ControlContext) -> Mapping[str, Setpoint]:
        """Solve and turn flows into setpoints."""
        layout = ctx.layout
        cap = self.capacity(ctx)
        inflow = {mid: float(st["rate"]) for mid, st in state.machines.items() if "rate" in st}
        self.plan_ = max_flow(layout, inflow, cap, solver=self.solver)
        saturated = max_flow(layout, {sid: SATURATE for sid in inflow}, cap, solver=self.solver)
        out: dict[str, Setpoint] = {}
        for m in layout.machines:
            if m.kind == "diverter":
                out[m.machine_id] = {"split": saturated.split(layout, m.machine_id)}
            elif m.kind in ("conveyor", "buffer"):
                out[m.machine_id] = {"speed": float(m.params.get("speed", 0.3))}
            elif m.kind == "robot":
                active = cap.get(m.machine_id, 0.0) > 0 and m.machine_id not in ctx.standby
                out[m.machine_id] = {"active": active, "rate": self.plan_.through.get(m.machine_id, 0.0)}
        self.history.append((ctx.time, out))
        return out
