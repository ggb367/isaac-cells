"""The plant convention as one preset: buffers, spares, central replanning and repair.

``plant_convention(layout, ...)`` returns the modified layout and what to attach to a runtime (supervisors
and default controllers), so a user's controllers can be compared against the plant as it runs with one
call. Each part can be switched off for ablations:

- ``buffers``: zone count of the buffers inserted between cells (``layout.generators.insert_buffers``), or
  ``0`` for none; buffers run under ``ZeroPressureAccumulation``, which also gates the belts feeding them;
- ``spares``: switch in standby machines (``SpareSwitchover``) on faults of the machines they cover; spares
  are a layout feature (``pick_cell(spares=...)``), so with ``spares=False`` they stay on standby;
- ``replanning``: ``CentralReplanner`` writes setpoints (diverter splits, belt speeds, robot activity);
  off, the followers use nominal speeds and even splits;
- ``fail_mode``: what a faulted machine does until repair (``freeze`` locks it out, ``active`` keeps it
  working under the fault), used by ``Convention.random_faults``.

Everything else runs on default followers: belts follow speeds, diverters follow splits, robots pick what
reaches them (``LocalPickPlace``). Pass ``robots=`` to put your own controller on the robots.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from isaac_cells.control.accumulation import ZeroPressureAccumulation
from isaac_cells.control.followers import BeltSpeedFollower, LocalPickPlace, SplitFollower
from isaac_cells.control.interface import Controller, Supervisor
from isaac_cells.control.runtime import Runtime
from isaac_cells.control.supervisors import CentralReplanner, SpareSwitchover
from isaac_cells.faults import FaultInjector, Random
from isaac_cells.layout.generators import insert_buffers
from isaac_cells.layout.spec import LayoutSpec

# fault models drawn by ``random_faults``, by machine kind
RANDOM_MODELS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "robot": [("joint_lock", {"joints": [0]}), ("suction_failed", {})],
    "conveyor": [("belt_stop", {})],
    "diverter": [("diverter_stuck", {"exit": "straight"})],
}


@dataclass
class Convention:
    """A layout with plant fault handling, and what to attach to run it."""

    layout: LayoutSpec
    supervisors: list[tuple[Supervisor, dict[str, Any]]] = field(default_factory=list)
    controllers: list[tuple[Controller, list[str]]] = field(default_factory=list)
    fail_mode: Literal["freeze", "active"] = "freeze"
    parts: dict[str, Any] = field(default_factory=dict)

    def attach(self, runtime: Runtime) -> Runtime:
        """Attach every controller and supervisor to ``runtime``."""
        for controller, machines in self.controllers:
            if machines:
                runtime.attach(controller, machines)
        for sup, kwargs in self.supervisors:
            runtime.attach_supervisor(sup, **kwargs)
        return runtime

    def random_faults(
        self,
        share: float = 0.05,
        mean_repair: float = 30.0,
        *,
        seed: int = 0,
        kinds: Sequence[str] = ("robot",),
        repair_time: Any = None,
    ) -> FaultInjector:
        """Seeded random faults on every non-spare machine of ``kinds``, with this preset's fail mode."""
        schedules = []
        for kind in kinds:
            machines = [m.machine_id for m in self.layout.machines if m.kind == kind and not m.standby]
            if machines:
                schedules.append(
                    Random(machines, RANDOM_MODELS[kind], share, mean_repair, repair_time, self.fail_mode)
                )
        return FaultInjector(list(schedules), seed=seed)


def plant_convention(
    layout: LayoutSpec,
    *,
    buffers: int = 6,
    spares: bool = True,
    replanning: bool = True,
    fail_mode: Literal["freeze", "active"] = "freeze",
    period_s: float = 5.0,
    detection_delay_s: float = 2.0,
    switchover: Literal["hot", "cold"] = "hot",
    degraded_capacity: Literal["remove", "estimate"] = "remove",
    robots: Controller | None = None,
    seed: int = 0,
) -> Convention:
    """The plant convention on ``layout`` (see the module docstring)."""
    if buffers:
        layout = insert_buffers(layout, "between_cells", n_zones=buffers)
    conv = Convention(
        layout,
        fail_mode=fail_mode,
        parts={"buffers": buffers, "spares": spares, "replanning": replanning, "fail_mode": fail_mode},
    )
    feeds = {c.from_machine: c.to_machine for c in layout.connections if c.by_ports}
    kinds = {m.machine_id: m.kind for m in layout.machines}
    buffer_ids = [mid for mid, k in kinds.items() if k == "buffer"]
    feeders = [
        mid for mid, k in kinds.items() if k == "conveyor" and kinds.get(feeds.get(mid, "")) == "buffer"
    ]
    belts = [mid for mid, k in kinds.items() if k == "conveyor" and mid not in feeders]
    active_robots = [m.machine_id for m in layout.machines if m.kind == "robot" and not m.standby]
    conv.controllers = [
        (ZeroPressureAccumulation(), buffer_ids + feeders),
        (BeltSpeedFollower(), belts),
        (SplitFollower(), [mid for mid, k in kinds.items() if k == "diverter"]),
        (robots if robots is not None else LocalPickPlace(), active_robots),
    ]
    if replanning:
        replanner = CentralReplanner(period_s, detection_delay_s, degraded_capacity=degraded_capacity)
        conv.supervisors.append((replanner, {}))
    if spares and any(m.standby for m in layout.machines):
        conv.supervisors.append((SpareSwitchover(mode=switchover, seed=seed), {}))
    return conv
