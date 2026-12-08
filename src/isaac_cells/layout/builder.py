"""Assemble a layout step by step, snapping each downstream machine onto the port it connects to."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .geometry import Pose
from .spec import ConnectionSpec, LayoutSpec, MachineSpec


def snap_pose(local_entry: Pose, world_exit: Pose) -> Pose:
    """The pose that puts a port at ``local_entry`` (in the placed frame) exactly on ``world_exit``."""
    return (world_exit @ local_entry.inverse()).rounded()


class LayoutBuilder:
    """Collects machines and connections; ``build`` returns the ``LayoutSpec``."""

    def __init__(self) -> None:
        self._machines: dict[str, MachineSpec] = {}
        self._connections: list[ConnectionSpec] = []

    def __contains__(self, machine_id: str) -> bool:
        return machine_id in self._machines

    def __getitem__(self, machine_id: str) -> MachineSpec:
        return self._machines[machine_id]

    def add(self, machine: MachineSpec, pose: Pose | None = None) -> MachineSpec:
        """Add a machine, optionally moving it to ``pose``."""
        if machine.machine_id in self._machines:
            raise ValueError(f"duplicate machine id {machine.machine_id!r}")
        if pose is not None:
            machine = replace(machine, pose=pose.rounded())
        self._machines[machine.machine_id] = machine
        return machine

    def connect(
        self, from_id: str, to_id: str, exit_port: str | None = None, entry_port: str | None = None
    ) -> None:
        """Record that items pass from ``from_id`` to ``to_id`` (through ports, or by reach if both None)."""
        self._connections.append(ConnectionSpec(from_id, to_id, exit_port, entry_port))

    def attach(self, machine: MachineSpec, entry_port: str, upstream_id: str, exit_port: str) -> MachineSpec:
        """Add ``machine`` with its ``entry_port`` snapped onto ``upstream_id``'s ``exit_port``; connect."""
        target = self._machines[upstream_id].port_pose(exit_port)
        placed = self.add(machine, snap_pose(machine.port(entry_port).pose, target))
        self.connect(upstream_id, placed.machine_id, exit_port, entry_port)
        return placed

    def extend(self, layout: LayoutSpec) -> None:
        """Add every machine and connection of another layout as they are."""
        for m in layout.machines:
            self.add(m)
        self._connections.extend(layout.connections)

    def build(self, metadata: dict[str, Any] | None = None) -> LayoutSpec:
        """The layout, machines in insertion order."""
        return LayoutSpec(list(self._machines.values()), list(self._connections), dict(metadata or {}))
