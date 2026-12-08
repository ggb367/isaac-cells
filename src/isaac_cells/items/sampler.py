"""Seeded item sampling: which variant arrives next, and its mass."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .catalog import CATALOG, ItemVariant
from .spec import ItemSpec


class ItemSampler:
    """Draws items from a weighted mix of catalog variants with its own seeded generator.

    The same seed and mix give the same sequence of variants, sizes and masses.
    """

    def __init__(self, mix: Mapping[str, float] | None = None, *, seed: int = 0) -> None:
        mix = dict(mix) if mix is not None else dict.fromkeys(CATALOG.names(), 1.0)
        if not mix or min(mix.values()) < 0 or sum(mix.values()) <= 0:
            raise ValueError("item mix needs non-negative weights with a positive sum")
        self.variants: list[str] = list(mix)
        self._variant: dict[str, ItemVariant] = {name: CATALOG[name] for name in self.variants}
        weights = np.array([mix[n] for n in self.variants], dtype=float)
        self._p = weights / weights.sum()
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def sample(self) -> ItemSpec:
        """The next item."""
        name = self.variants[int(self._rng.choice(len(self.variants), p=self._p))]
        v = self._variant[name]
        mass = round(float(self._rng.uniform(*v.mass_kg)), 4)
        return ItemSpec(v.kind, v.size_m, mass, v.friction, mesh=v.mesh, material=v.material, variant=name)
