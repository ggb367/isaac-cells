import pytest

from isaac_cells.items import CATALOG, ItemSampler


def test_same_seed_same_items() -> None:
    a = [ItemSampler(seed=3).sample() for _ in range(1)]
    s1, s2 = ItemSampler(seed=3), ItemSampler(seed=3)
    seq1 = [s1.sample() for _ in range(50)]
    assert seq1 == [s2.sample() for _ in range(50)]
    assert seq1[0] == a[0]
    assert seq1 != [ItemSampler(seed=4).sample() for _ in range(50)]


def test_mix_and_ranges() -> None:
    sampler = ItemSampler({"cube_box_21cm": 1.0}, seed=0)
    items = [sampler.sample() for _ in range(20)]
    v = CATALOG["cube_box_21cm"]
    assert {i.variant for i in items} == {"cube_box_21cm"}
    assert all(v.mass_kg[0] <= i.mass_kg <= v.mass_kg[1] and i.size_m == v.size_m for i in items)


def test_bad_mix() -> None:
    with pytest.raises(ValueError):
        ItemSampler({"cube_box_21cm": 0.0})
    with pytest.raises(KeyError):
        ItemSampler({"no_such_box": 1.0})
