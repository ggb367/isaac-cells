"""What one item is: its kind, size, mass and friction, as sampled and recorded."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

ItemKind = Literal["box", "flat_pack", "poly_bag"]
Fidelity = Literal["rigid", "jointed", "deformable"]


@dataclass(frozen=True)
class ItemSpec:
    """One sampled item. ``size_m`` is (length, width, height); ``friction`` is (static, dynamic).

    ``mesh`` is an optional visual (an asset path); the collider always follows ``size_m``.
    """

    kind: ItemKind
    size_m: tuple[float, float, float]
    mass_kg: float
    friction: tuple[float, float]
    fidelity: Fidelity = "rigid"
    mesh: str | None = None
    material: str | None = None
    variant: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Plain data, for recording."""
        return asdict(self)
