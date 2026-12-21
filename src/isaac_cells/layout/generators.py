"""Seeded layout generators that compose cell templates into lines and branched lines.

Every generator takes ``seed``; randomness comes only from a ``numpy`` generator made from it and passed
to cell samplers in a fixed order, so the same arguments and seed give the same layout.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

import isaac_cells
from isaac_cells.registry import Registry

from . import machines as mk
from .builder import LayoutBuilder
from .cells import CellSampler, CellTemplate, pick_cell, pick_cell_sampler
from .geometry import Pose
from .spec import LayoutSpec

CellArg = CellTemplate | CellSampler
SIDES = {"left": math.pi / 2, "right": -math.pi / 2}

GENERATORS: Registry[Callable[..., LayoutSpec]] = Registry("layout generator")


def _draw(cell: CellArg, rng: np.random.Generator) -> CellTemplate:
    return cell if isinstance(cell, CellTemplate) else cell(rng)


def _width(template: CellTemplate) -> float:
    role, _ = template.entry
    return float(template.layout.machine(role).params["width"])


def _chain(
    b: LayoutBuilder,
    cell: CellArg,
    rng: np.random.Generator,
    n: int,
    first_id: int,
    upstream: tuple[str, str],
    overflow_id: str,
    cells_meta: dict[str, Any],
) -> None:
    """``n`` cells in a row after ``upstream``; unpicked items from the last cell go to a sink."""
    for k in range(first_id, first_id + n):
        template = _draw(cell, rng)
        cell_id = f"c{k}"
        ids = template.attach(b, cell_id, *upstream)
        cells_meta[cell_id] = {"template": template.name, **template.params}
        if template.exit is None:
            if k != first_id + n - 1:
                raise ValueError(f"cell template {template.name!r} has no exit, so it cannot be chained")
            return
        upstream = (ids[template.exit[0]], template.exit[1])
    last = b[upstream[0]]
    b.attach(mk.sink(overflow_id, float(last.params["width"]), overflow=True), mk.ENTRY, *upstream)


def _metadata(generator: str, seed: int, args: dict[str, Any], cells: dict[str, Any]) -> dict[str, Any]:
    return {
        "generator": generator,
        "seed": seed,
        "args": args,
        "cells": cells,
        "isaac_cells_version": isaac_cells.__version__,
    }


@GENERATORS.register("line")
def line(
    n_cells: int, cell: CellArg | None = None, *, seed: int = 0, origin: Pose | None = None
) -> LayoutSpec:
    """A source feeding ``n_cells`` cells in a row; unpicked items end in the ``overflow`` sink."""
    if n_cells < 1:
        raise ValueError("a line needs at least one cell")
    cell = cell if cell is not None else pick_cell()
    rng = np.random.default_rng(seed)
    first = _draw(cell, rng)
    b = LayoutBuilder()
    b.add(mk.source("source", _width(first)), origin or Pose())
    cells: dict[str, Any] = {}
    _chain(b, _replay(first, cell), rng, n_cells, 0, ("source", mk.EXIT), "overflow", cells)
    return b.build(_metadata("line", seed, {"n_cells": n_cells}, cells))


@GENERATORS.register("branched")
def branched(
    n_branches: int,
    cell: CellArg | None = None,
    *,
    cells_per_branch: int | Sequence[int] = 1,
    seed: int = 0,
    trunk_length: float = 6.0,
    side: str = "left",
    origin: Pose | None = None,
) -> LayoutSpec:
    """A trunk of belts and diverters; each diverter sends items into a branch line of cells.

    Trunk belt ``j`` feeds diverter ``j``, whose branch exit feeds branch ``j`` and whose straight exit
    feeds trunk belt ``j + 1``. The last diverter's straight exit ends in the ``trunk_overflow`` sink, and
    each branch line's unpicked items end in ``b<j>_overflow``. Branches leave on ``side`` of the flow.
    """
    if n_branches < 1:
        raise ValueError("a branched layout needs at least one branch")
    per_branch = (
        [cells_per_branch] * n_branches if isinstance(cells_per_branch, int) else list(cells_per_branch)
    )
    if len(per_branch) != n_branches or min(per_branch) < 1:
        raise ValueError("cells_per_branch must give at least one cell for each branch")
    cell = cell if cell is not None else pick_cell()
    rng = np.random.default_rng(seed)
    first = _draw(cell, rng)
    width = _width(first)
    replay = _replay(first, cell)
    b = LayoutBuilder()
    b.add(mk.source("source", width), origin or Pose())
    upstream = ("source", mk.EXIT)
    cells: dict[str, Any] = {}
    branches: list[list[str]] = []
    next_cell = 0
    for j, n in enumerate(per_branch):
        trunk = b.attach(mk.conveyor(f"trunk_{j}", trunk_length, width), mk.ENTRY, *upstream)
        div = b.attach(
            mk.diverter(f"div_{j}", width, branches=(SIDES[side],)), mk.ENTRY, trunk.machine_id, mk.EXIT
        )
        before = set(cells)
        _chain(b, replay, rng, n, next_cell, (div.machine_id, "branch_0"), f"b{j}_overflow", cells)
        branches.append([c for c in cells if c not in before])
        next_cell += n
        upstream = (div.machine_id, "straight")
    b.attach(mk.sink("trunk_overflow", width, overflow=True), mk.ENTRY, *upstream)
    args = {
        "n_branches": n_branches,
        "cells_per_branch": per_branch,
        "trunk_length": trunk_length,
        "side": side,
    }
    meta = _metadata("branched", seed, args, cells)
    meta["branches"] = branches
    return b.build(meta)


@GENERATORS.register("grid")
def grid(rows: int, cols: int, cell: CellArg | None = None, *, seed: int = 0, **kwargs: Any) -> LayoutSpec:
    """``rows`` branch lines of ``cols`` cells each, off one trunk (``branched`` with equal lines)."""
    layout = branched(rows, cell, cells_per_branch=cols, seed=seed, **kwargs)
    layout.metadata["generator"] = "grid"
    layout.metadata["args"] = {"rows": rows, "cols": cols, **layout.metadata["args"]}
    return layout


@GENERATORS.register("random")
def random_layout(
    seed: int, n_cells: tuple[int, int] = (1, 5), cell: CellArg | None = None, **kwargs: Any
) -> LayoutSpec:
    """A layout drawn from a seed: a line or a branched layout of ``n_cells`` (inclusive range) cells."""
    rng = np.random.default_rng(seed)
    total = int(rng.integers(n_cells[0], n_cells[1] + 1))
    cell = cell if cell is not None else pick_cell_sampler()
    cell_seed = int(rng.integers(2**31))
    if total == 1 or rng.random() < 0.5:
        layout = line(total, cell, seed=cell_seed)
    else:
        n_branches = int(rng.integers(1, total + 1))
        cuts = sorted(rng.choice(np.arange(1, total), size=n_branches - 1, replace=False).tolist())
        per_branch = [b - a for a, b in zip([0, *cuts], [*cuts, total], strict=True)]
        layout = branched(n_branches, cell, cells_per_branch=per_branch, seed=cell_seed, **kwargs)
    layout.metadata["random"] = {"seed": seed, "n_cells": list(n_cells)}
    return layout


def _replay(first: CellTemplate, cell: CellArg) -> CellArg:
    """A cell argument that returns ``first`` on its first draw, then samples as ``cell`` would."""
    if isinstance(cell, CellTemplate):
        return cell
    pending = [first]

    def draw(rng: np.random.Generator) -> CellTemplate:
        return pending.pop() if pending else cell(rng)

    return draw


def insert_buffers(
    layout: LayoutSpec,
    where: str | Sequence[tuple[str, str]] = "between_cells",
    n_zones: int = 6,
    *,
    min_zone_length: float = 0.5,
) -> LayoutSpec:
    """A copy of ``layout`` with buffers of ``n_zones`` zones on the chosen edges.

    The straight belt that feeds each chosen edge becomes a buffer over its own length, so the geometry and
    connections stay valid. ``where``: ``"between_cells"`` (the belt by which each cell's items enter it) or
    a list of ``(from_machine, to_machine)`` edges, whose ``from_machine`` must be a straight belt. Zones
    shorter than ``min_zone_length`` raise ``ValueError``.
    """
    out = copy.deepcopy(layout)
    by_id = {m.machine_id: m for m in out.machines}
    if where == "between_cells":
        targets = []
        for c in out.connections:
            a, b = by_id[c.from_machine], by_id[c.to_machine]
            if c.by_ports and b.cell is not None and a.cell != b.cell and b.kind == "conveyor":
                targets.append(b.machine_id)  # the cell's own entry belt
    else:
        targets = [u for u, _ in where]  # type: ignore[misc]
    for mid in dict.fromkeys(targets):
        m = by_id[mid]
        if m.kind != "conveyor" or m.centreline() is None:
            raise ValueError(f"{mid} is not a straight conveyor, so it cannot become a buffer")
        length = float(m.params["length"])
        if length / n_zones < min_zone_length:
            raise ValueError(
                f"{mid}: {n_zones} zones of {length / n_zones:.2f} m are shorter than {min_zone_length}"
            )
        m.kind, m.asset = "buffer", "conveyor/accumulation"
        m.params.update(n_zones=n_zones, zone_length=round(length / n_zones, 6), release="fifo")
    out.metadata = {
        **out.metadata,
        "buffers": {"where": where if isinstance(where, str) else list(where), "n_zones": n_zones},
    }
    return out
