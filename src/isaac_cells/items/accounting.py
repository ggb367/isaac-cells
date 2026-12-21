"""Where every item went: removals with a cause, the item balance, and the sink acceptance test. Pure Python.

Every item that leaves the layout is either delivered to a sink or lost, and each loss has a cause:

- ``fault_drop``: a robot fault released it (``drop`` effect) and it fell;
- ``fell``: it fell below the floor threshold with no fault behind it. Any ``fell`` loss is a defect of the
  layout or a controller, so ``Balance.ok`` is false when one occurs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

LossCause = Literal["fault_drop", "fell"]


@dataclass(frozen=True)
class Loss:
    """One lost item: what it was, when and where it fell, why, and the machine nearest to where it fell."""

    item_id: int
    time: float
    position: tuple[float, float, float]
    cause: LossCause
    near: str | None = None
    by: str | None = None  # the robot whose fault dropped it, for ``fault_drop``

    def as_dict(self) -> dict[str, Any]:
        """Plain data, for result rows."""
        return {
            "item_id": self.item_id,
            "time": round(self.time, 3),
            "position": [round(v, 3) for v in self.position],
            "cause": self.cause,
            "near": self.near,
            "by": self.by,
        }


@dataclass(frozen=True)
class Balance:
    """Spawned items against where they are now. ``ok``: every item accounted for, no unexplained loss."""

    spawned: int
    in_transit: int
    delivered: dict[str, int]
    lost: dict[str, int]

    @property
    def accounted(self) -> int:
        """Items in transit, delivered or lost."""
        return self.in_transit + sum(self.delivered.values()) + sum(self.lost.values())

    @property
    def ok(self) -> bool:
        """Spawned equals accounted, and no item fell without a fault behind it."""
        return self.spawned == self.accounted and self.lost.get("fell", 0) == 0

    def as_dict(self) -> dict[str, Any]:
        """Plain data, for result rows."""
        return {
            "spawned": self.spawned,
            "in_transit": self.in_transit,
            "delivered": dict(self.delivered),
            "lost": dict(self.lost),
            "ok": self.ok,
        }


def balance(spawned: int, in_transit: int, delivered: dict[str, int], losses: list[Loss]) -> Balance:
    """The item balance from counts and the loss list."""
    lost: dict[str, int] = {}
    for loss in losses:
        lost[loss.cause] = lost.get(loss.cause, 0) + 1
    return Balance(spawned, in_transit, dict(delivered), lost)


def sink_accepts(
    local_x: float,
    local_y: float,
    z: float,
    *,
    depth: float,
    half_width: float,
    max_z: float,
    held: bool,
) -> bool:
    """Whether a sink takes an item: past its entry plane, within its width, on the belt, and not held.

    A robot carrying an item over a sink keeps it.
    """
    return not held and 0.0 <= local_x <= depth and abs(local_y) <= half_width and z <= max_z


__all__ = ["Balance", "Loss", "LossCause", "balance", "sink_accepts"]
