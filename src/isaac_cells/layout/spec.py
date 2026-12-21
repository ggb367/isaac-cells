"""The layout spec: plain dataclasses shared by YAML files, generators, the simulator and controllers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from .geometry import Footprint, Pose

if TYPE_CHECKING:
    import networkx as nx

SCHEMA_VERSION = "0.1"
BELT_KINDS = frozenset({"conveyor", "buffer"})  # kinds that carry items along a centreline

PortDirection = Literal["entry", "exit"]


@dataclass(frozen=True)
class PortSpec:
    """A named entry or exit of a machine. ``pose`` is in the machine's frame; yaw is the flow direction."""

    name: str
    direction: PortDirection
    pose: Pose


@dataclass
class MachineSpec:
    """One machine. ``kind`` must be registered in ``layout.kinds.KINDS``; ``asset`` is a registry key."""

    machine_id: str
    kind: str
    asset: str
    pose: Pose
    params: dict[str, Any] = field(default_factory=dict)
    ports: list[PortSpec] = field(default_factory=list)
    footprint: Footprint | None = None
    cell: str | None = None
    standby: bool = False
    covers: list[str] = field(default_factory=list)

    def port(self, name: str) -> PortSpec:
        """The port called ``name``."""
        for p in self.ports:
            if p.name == name:
                return p
        raise KeyError(f"{self.machine_id} has no port {name!r}; ports: {[p.name for p in self.ports]}")

    def port_pose(self, name: str) -> Pose:
        """A port's pose in the layout frame."""
        return self.pose @ self.port(name).pose

    def centreline(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """For a straight belt (``conveyor`` or ``buffer``), its centreline end points in the layout frame."""
        if self.kind not in BELT_KINDS or self.footprint is None or "radius" in self.params:
            return None
        f = self.footprint
        half = f.length / 2
        return self.pose.point(f.center_x - half, f.center_y), self.pose.point(f.center_x + half, f.center_y)

    def ports_of(self, direction: PortDirection) -> list[PortSpec]:
        """Entry or exit ports, in declaration order."""
        return [p for p in self.ports if p.direction == direction]


@dataclass(frozen=True)
class ConnectionSpec:
    """Items pass from ``from_machine`` to ``to_machine``.

    Through ports when both port names are given (the poses must coincide), by reach when both are None
    (a robot picking from or placing onto a machine).
    """

    from_machine: str
    to_machine: str
    exit_port: str | None = None
    entry_port: str | None = None

    @property
    def by_ports(self) -> bool:
        """True when the connection joins two ports."""
        return self.exit_port is not None


@dataclass
class LayoutSpec:
    """A full layout: machines, the connections between them, and free-form metadata (generator, seed)."""

    machines: list[MachineSpec]
    connections: list[ConnectionSpec]
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def machine(self, machine_id: str) -> MachineSpec:
        """The machine with this id."""
        for m in self.machines:
            if m.machine_id == machine_id:
                return m
        raise KeyError(f"no machine {machine_id!r}")

    def extent(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Floor bounding box ``((xmin, ymin), (xmax, ymax))`` of every machine footprint (or pose)."""
        pts: list[tuple[float, float]] = []
        for m in self.machines:
            pts.extend(m.footprint.corners(m.pose) if m.footprint else [m.pose.xy])
        if not pts:
            return (0.0, 0.0), (0.0, 0.0)
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return (min(xs), min(ys)), (max(xs), max(ys))

    def nearest_machine(self, x: float, y: float, max_distance: float = 1.0) -> str | None:
        """The non-robot machine whose footprint is nearest ``(x, y)``, within ``max_distance`` (m).

        For reporting where an item left the layout.
        """
        best, best_d = None, max_distance
        for m in self.machines:
            if m.footprint is None or m.kind == "robot":
                continue
            f = m.footprint
            lx, ly = m.pose.inverse().point(x, y)
            dx = max(abs(lx - f.center_x) - f.length / 2, 0.0)
            dy = max(abs(ly - f.center_y) - f.width / 2, 0.0)
            d = (dx * dx + dy * dy) ** 0.5
            if d <= best_d:
                best, best_d = m.machine_id, d
        return best

    def select(self, kind: str | None = None, cell: str | None = None) -> list[str]:
        """Machine ids filtered by kind and cell, in layout order."""
        return [
            m.machine_id
            for m in self.machines
            if (kind is None or m.kind == kind) and (cell is None or m.cell == cell)
        ]

    def graph(self) -> nx.DiGraph:
        """The layout graph (see ``layout.graph.layout_graph``)."""
        from .graph import layout_graph

        return layout_graph(self)
