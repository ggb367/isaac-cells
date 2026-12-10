"""The sensor protocol and registry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from isaac_cells.layout.spec import MachineSpec
from isaac_cells.registry import Registry


@dataclass(frozen=True)
class ItemPoses:
    """Active items at one instant (layout frame): ids, centres (n, 3), quaternions (n, 4, wxyz), sizes."""

    ids: np.ndarray
    positions: np.ndarray
    orientations: np.ndarray
    sizes: np.ndarray

    @staticmethod
    def empty() -> ItemPoses:
        """No items."""
        return ItemPoses(np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 4)), np.zeros((0, 3)))


class Sensor(Protocol):
    """A read-only device: updated with item poses, read as an observation."""

    spec: MachineSpec

    def update(self, time: float, items: ItemPoses) -> None:
        """Look at the items."""
        ...

    def observe(self) -> dict[str, Any]:
        """What the sensor reports."""
        ...


SENSORS: Registry[Callable[[MachineSpec], Sensor]] = Registry("sensor")


def make_sensor(spec: MachineSpec) -> Sensor:
    """The sensor a ``sensor`` machine describes (``params["sensor"]``)."""
    return SENSORS[str(spec.params["sensor"])](spec)
