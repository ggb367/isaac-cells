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

DEFAULT_MIX = {f"cube_box_{cm}cm": 1.0 for cm in (21, 26, 42)}  # what a source spawns when given no mix


def _box(cm: tuple[int, int, int]) -> ItemVariant:
    """A shipping box of ``cm`` (length, width, height); the cardboard visual is the cube mesh, stretched."""
    size = (cm[0] / 100, cm[1] / 100, cm[2] / 100)
    nominal = _CARDBOARD_DENSITY * size[0] * size[1] * size[2]
    return ItemVariant(
        kind="box",
        size_m=size,
        mass_kg=(round(max(0.2, 0.5 * nominal), 3), round(max(0.4, 1.5 * nominal), 3)),
        friction=(0.5, 0.4),
        mesh=f"{_CUBE_BOX_DIR}/CubeBox_A04_26cm_PR_NVD_01.usd",
        mesh_size=(26.0, 26.0, 26.0),
        material="cardboard",
    )


def _flat_pack(cm: tuple[float, float, float], mass: tuple[float, float]) -> ItemVariant:
    """A flat mailer or padded envelope: a thin rigid plate, light, with a grippy plastic or paper skin."""
    return ItemVariant(
        kind="flat_pack",
        size_m=(cm[0] / 100, cm[1] / 100, cm[2] / 100),
        mass_kg=mass,
        friction=(0.7, 0.6),
        material="kraft",
    )


# Parcel-like sizes (cm), from small cartons to large ones that still fit a 0.9 m belt.
BOX_SIZES = ((20, 15, 10), (25, 20, 15), (30, 20, 15), (30, 30, 20), (35, 25, 20),
             (40, 30, 25), (45, 35, 25), (50, 40, 30), (60, 40, 35))  # fmt: skip
# Flat packs (cm, kg): poly mailers and padded envelopes.
FLAT_PACKS = (((25, 18, 1.5), (0.05, 0.3)), ((30, 22, 2.0), (0.1, 0.6)), ((38, 28, 3.0), (0.2, 1.0)),
              ((45, 32, 3.0), (0.3, 1.5)))  # fmt: skip

for _cm in BOX_SIZES:
    CATALOG.add("box_{}x{}x{}cm".format(*_cm), _box(_cm))


def flat_pack_name(cm: tuple[float, float, float]) -> str:
    """Flat packs are named in millimetres, so names stay valid prim names (no decimal point)."""
    return "flat_pack_{}x{}x{}mm".format(*(round(10 * v) for v in cm))


for _cm, _kg in FLAT_PACKS:
    CATALOG.add(flat_pack_name(_cm), _flat_pack(_cm, _kg))

PARCEL_MIX = {**{"box_{}x{}x{}cm".format(*cm): 1.0 for cm in BOX_SIZES},
              **{flat_pack_name(cm): 1.0 for cm, _ in FLAT_PACKS}}  # fmt: skip
