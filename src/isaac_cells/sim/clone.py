"""Several copies of one layout in one stage, each with its own seed, stepped together.

Copies are built directly at their own root (``/World/Envs/env_<i>``) and origin rather than through
``isaacsim.core.cloner``: every copy needs live handles bound to its own prims (belt drives, an item-pool
view, sources and sinks in its own frame, robots), which a USD-level clone does not give, and authoring a
copy is fast.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from isaac_cells.layout.spec import LayoutSpec

from .builder import author, start
from .config import SimConfig
from .stage import WORLD, new_stage, play
from .world import World, step_worlds


@dataclass
class Copies:
    """Worlds that share one stage and one physics step."""

    worlds: list[World]

    @property
    def time(self) -> float:
        """Simulated seconds since play."""
        return self.worlds[0].time

    def step(self, n: int = 1) -> None:
        """Advance every copy by ``n`` physics steps."""
        step_worlds(self.worlds, n)

    def run(self, seconds: float) -> None:
        """Advance every copy by ``seconds``."""
        self.step(round(seconds / self.worlds[0].cfg.physics_dt))

    def __getitem__(self, i: int) -> World:
        return self.worlds[i]

    def __len__(self) -> int:
        return len(self.worlds)


def grid_origins(n: int, spacing: tuple[float, float]) -> list[tuple[float, float, float]]:
    """``n`` origins on a near-square grid, ``spacing`` (m) apart in x and y."""
    cols = max(1, round(n**0.5 + 0.4999))
    return [(float((i % cols) * spacing[0]), float((i // cols) * spacing[1]), 0.0) for i in range(n)]


def build_copies(
    layout: LayoutSpec,
    n: int,
    cfg: SimConfig | None = None,
    *,
    seeds: Sequence[int] | None = None,
    spacing: tuple[float, float] | None = None,
    item_mix: Mapping[str, float] | None = None,
    sources: Mapping[str, Mapping[str, Any]] | None = None,
) -> Copies:
    """Build ``n`` copies of ``layout`` on a new stage; ``spacing`` defaults to the layout's extent + 10 m."""
    cfg = cfg or SimConfig()
    seeds = list(seeds) if seeds is not None else list(range(n))
    if len(seeds) != n:
        raise ValueError(f"{n} copies need {n} seeds, got {len(seeds)}")
    if spacing is None:
        (x0, y0), (x1, y1) = layout.extent()
        spacing = (x1 - x0 + 10.0, y1 - y0 + 10.0)
    stage = new_stage(cfg)
    worlds = [
        author(
            stage,
            layout,
            cfg,
            seed=seed,
            root=f"{WORLD}/Envs/env_{i}",
            origin=origin,
            item_mix=item_mix,
            sources=sources,
        )
        for i, (seed, origin) in enumerate(zip(seeds, grid_origins(n, spacing), strict=True))
    ]
    play()
    return Copies([start(w) for w in worlds])
