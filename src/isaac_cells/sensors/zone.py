"""Zone sensor: reports the items whose centres are inside a floor rectangle.

The rectangle is ``params["length"]`` by ``params["width"]`` centred at the sensor's pose (not a footprint:
a sensor overlaps the machine it watches).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from isaac_cells.layout.spec import MachineSpec

from .base import SENSORS, ItemPoses


@dataclass
class Zone:
    """Occupancy of the sensor's rectangle (between ``z_min`` and ``z_max``)."""

    spec: MachineSpec
    items: list[int] = field(default_factory=list)

    def update(self, time: float, items: ItemPoses) -> None:
        """Find the items inside."""
        half_l = float(self.spec.params["length"]) / 2
        half_w = float(self.spec.params["width"]) / 2
        to_local = self.spec.pose.inverse()
        z_min = float(self.spec.params.get("z_min", -1e9))
        z_max = float(self.spec.params.get("z_max", 1e9))
        inside = []
        for i in range(len(items.ids)):
            x, y, z = (float(v) for v in items.positions[i])
            lx, ly = to_local.point(x, y)
            if abs(lx) <= half_l and abs(ly) <= half_w and z_min <= z <= z_max:
                inside.append(int(items.ids[i]))
        self.items = inside

    def observe(self) -> dict[str, Any]:
        """``occupied`` and how many items are inside."""
        return {"occupied": bool(self.items), "n_items": len(self.items)}


SENSORS.add("zone", Zone)
