"""The controller interface: controllers, their context, and the plant they act on. Pure Python.

A controller is attached to machines; every ``period`` seconds it gets one observation per machine (a dict
keyed by ``machine_id``) and returns one action per machine, or ``None`` to keep the last ones. The plant
behind it (Isaac Sim, or a fake in tests) implements ``Plant``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import networkx as nx

from isaac_cells.layout.graph import layout_graph
from isaac_cells.layout.spec import LayoutSpec

from .events import Event, EventBus

Observation = dict[str, Any]
Action = dict[str, Any]


@dataclass(frozen=True)
class Field:
    """One observation or action entry: name, shape, unit and bounds, so a model can be sized from it."""

    name: str
    shape: tuple[int, ...] = ()
    unit: str = ""
    low: float | None = None
    high: float | None = None
    doc: str = ""


@dataclass(frozen=True)
class ItemState:
    """Privileged view of one item: identity, pose (layout frame), size, mass, and the machine it is on."""

    item_id: int
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]
    size_m: tuple[float, float, float]
    mass_kg: float
    machine: str | None
    held_by: str | None = None


@dataclass
class PlantState:
    """Privileged plant state: every item, per-machine status the plant exposes, and active faults."""

    time: float
    items: dict[int, ItemState] = field(default_factory=dict)
    machines: dict[str, dict[str, Any]] = field(default_factory=dict)
    faults: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


class Plant(Protocol):
    """What the runtime needs from a simulated (or fake) plant."""

    layout: LayoutSpec

    @property
    def time(self) -> float:
        """Simulated seconds."""
        ...

    @property
    def tick(self) -> float:
        """Smallest time step the runtime advances by (s)."""
        ...

    def advance(self, seconds: float) -> None:
        """Simulate ``seconds``."""
        ...

    def observe(self, machine_id: str) -> Observation:
        """Local observation of one machine."""
        ...

    def apply(self, machine_id: str, action: Action) -> None:
        """Send one action to one machine."""
        ...

    def state(self) -> PlantState:
        """Privileged state (all items, all machines)."""
        ...


@dataclass
class ControllerSpec:
    """How a controller runs.

    Control period (s); whether it may read privileged state (which includes active faults); whether its
    observations show its machines' faults (key ``faults``).
    """

    period: float = 0.1
    privileged: bool = False
    sees_faults: bool = False


class Controller(Protocol):
    """A controller of one or more machines."""

    def spec(self) -> ControllerSpec:
        """Period and privileges."""
        ...

    def reset(self, ctx: ControlContext) -> None:
        """Called once before the first ``act``."""
        ...

    def act(self, obs: Mapping[str, Observation], ctx: ControlContext) -> Mapping[str, Action] | None:
        """Actions keyed by ``machine_id`` (a subset is fine), or ``None`` to hold the last ones."""
        ...


@dataclass
class ControlContext:
    """What a controller may read besides its observations.

    ``graph`` is the layout graph; ``state`` is privileged plant state (``None`` unless the controller is
    privileged); ``setpoints`` holds targets supervisors (or the central controller) give machines, which also
    appear in each machine's observation under ``setpoint``; ``events`` is the event bus (faults, repairs,
    lockouts, switchovers); ``standby`` holds the spares not switched in; ``runtime`` is the running
    ``Runtime`` (supervisors use it to switch spares).
    """

    time: float
    layout: LayoutSpec
    graph: nx.Graph
    state: PlantState | None = None
    setpoints: dict[str, Any] = field(default_factory=dict)
    events: EventBus = field(default_factory=EventBus)
    standby: set[str] = field(default_factory=set)
    runtime: Any = None

    def neighbors(self, machine_id: str, hops: int = 1) -> list[str]:
        """Machines within ``hops`` edges of ``machine_id`` (direction ignored), excluding itself."""
        g = self.graph.to_undirected(as_view=True) if self.graph.is_directed() else self.graph
        dist = nx.single_source_shortest_path_length(g, machine_id, cutoff=hops)
        return sorted(m for m, d in dist.items() if 0 < d <= hops)


Setpoint = Any


@dataclass
class SupervisorSpec:
    """How a supervisor runs.

    Replanning ``period`` (s), ``detection_delay`` (s) before it learns of a fault or repair event, and the
    machines whose setpoints it may write (``None``: any).
    """

    period: float = 5.0
    detection_delay: float = 0.0
    machines: list[str] | None = None


class Supervisor(Protocol):
    """Plant-level code above the controllers: reads privileged state and events, writes setpoints."""

    def spec(self) -> SupervisorSpec:
        """Period, detection delay, machines."""
        ...

    def reset(self, ctx: ControlContext) -> None:
        """Called once before the first ``plan``."""
        ...

    def on_event(self, event: Event, ctx: ControlContext) -> None:
        """An event, ``detection_delay`` after it happened."""
        ...

    def plan(self, state: PlantState, ctx: ControlContext) -> Mapping[str, Setpoint] | None:
        """Setpoints by machine (``None`` removes one), or ``None`` for no change.

        Called every ``period`` and right after each detected event.
        """
        ...


def context_graph(layout: LayoutSpec) -> nx.Graph:
    """The layout graph controllers see."""
    return layout_graph(layout)
