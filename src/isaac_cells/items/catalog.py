"""Item variants that can be spawned.

Each variant has a fixed collider size, so a pool of prims can be built once and reused; per-item mass
is sampled within the variant's range.

The built-in boxes are NVIDIA's cardboard ``CubeBox`` props, referenced by path under the content root
(never redistributed). Their meshes are in centimetres with the origin at the bottom face; the simulator
wraps them in a metre-scale, centred frame.
"""

from __future__ import annotations

from dataclasses import dataclass

from isaac_cells.registry import Registry

from .spec import ItemKind


@dataclass(frozen=True)
class ItemVariant:
    """A spawnable item type: collider size (m), mass range (kg), friction (static, dynamic), visual mesh."""

    kind: ItemKind
    size_m: tuple[float, float, float]
    mass_kg: tuple[float, float]
    friction: tuple[float, float] = (0.5, 0.4)
    mesh: str | None = None
    mesh_size: tuple[float, float, float] | None = (
        None  # the mesh size in its own units (scale = size_m / mesh_size)
    )
    material: str | None = None


CATALOG: Registry[ItemVariant] = Registry("item variant")

_CUBE_BOX_DIR = "DigitalTwin/Assets/Warehouse/Shipping/Cardboard_Boxes/Cube_A"
_CARDBOARD_DENSITY = 150.0  # kg/m^3, a filled shipping box


def _cube_box(code: str, cm: int) -> ItemVariant:
    side = cm / 100
    nominal = _CARDBOARD_DENSITY * side**3
    return ItemVariant(
        kind="box",
        size_m=(side, side, side),
        mass_kg=(round(0.5 * nominal, 3), round(1.5 * nominal, 3)),
        friction=(0.5, 0.4),
        mesh=f"{_CUBE_BOX_DIR}/CubeBox_{code}_{cm}cm_PR_NVD_01.usd",
        mesh_size=(float(cm), float(cm), float(cm)),
        material="cardboard",
    )


for _code, _cm in (("A03", 21), ("A04", 26), ("A06", 42)):
    CATALOG.add(f"cube_box_{_cm}cm", _cube_box(_code, _cm))
