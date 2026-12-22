"""Parcels and seeded dumps (no GPU)."""

import math

import numpy as np

from isaac_cells.items import CATALOG
from isaac_cells.items.catalog import PARCEL_MIX
from isaac_cells.items.pile import drop


def test_parcel_mix_has_boxes_and_flat_packs():
    kinds = {CATALOG[n].kind for n in PARCEL_MIX}
    assert kinds == {"box", "flat_pack"}
    assert all(CATALOG[n].size_m[2] <= 0.03 for n in PARCEL_MIX if CATALOG[n].kind == "flat_pack")
    assert len({CATALOG[n].size_m for n in PARCEL_MIX}) == len(PARCEL_MIX)  # all sizes differ


def test_drop_starts_clear_of_the_pile():
    size = (0.4, 0.3, 0.25)
    first = drop(size, np.zeros((0, 4)), np.random.default_rng(0))
    assert first is not None
    assert first.z > math.hypot(*size) / 2  # above the floor at any orientation
    pile = np.array(
        [[0.0, 0.0, 1.2, 0.35], [5.0, 5.0, 3.0, 0.35]]
    )  # one item under the drop spot, one far off
    d = drop(size, pile, np.random.default_rng(0), spread=0.15)
    assert d is not None
    assert 1.2 + math.hypot(*size) / 2 < d.z < 3.0  # clears the near item only
    assert drop(size, pile, np.random.default_rng(0), spread=0.15) == d  # seeded


def test_drop_waits_for_falling_items():
    size = (0.4, 0.3, 0.25)
    over_everything = np.array([[0.0, 0.0, 2.0, 5.0]])  # one falling item whose reach covers the area
    assert drop(size, np.zeros((0, 4)), np.random.default_rng(0), falling=over_everything) is None
    aside = np.array([[3.0, 3.0, 2.0, 0.3]])
    d = drop(size, np.zeros((0, 4)), np.random.default_rng(0), falling=aside, bounds=(1.2, 0.8))
    assert d is not None and d.z < 1.0  # starts just above the floor, not above the falling item


def test_drop_fills_the_sides_when_the_middle_is_full():
    size = (0.3, 0.2, 0.15)
    middle = np.array([[0.0, 0.0, 0.8, 0.5]])  # a pile 0.8 high, 0.5 round the centre
    for seed in range(20):
        d = drop(size, middle, np.random.default_rng(seed), max_base=0.6, bounds=(1.2, 0.8))
        assert d is None or math.hypot(d.x, d.y) > 0.375  # never well onto the full middle


def test_drop_stays_inside_bounds():
    size = (0.6, 0.4, 0.35)
    for seed in range(50):
        d = drop(size, np.zeros((0, 4)), np.random.default_rng(seed), spread=2.0, bounds=(1.2, 0.8))
        assert d is not None
        r = math.hypot(*size) / 2
        assert abs(d.x) <= 1.2 - r + 1e-9 and abs(d.y) <= 0.8 - r + 1e-9


def test_catalog_names_are_prim_names() -> None:
    import re

    from isaac_cells.items.catalog import CATALOG

    assert all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n) for n in CATALOG.names())
