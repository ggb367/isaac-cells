"""Cell templates: reusable groups of machines placed as a unit, and the built-in pick cell."""

from __future__ import annotations

import copy
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from . import machines as mk
from .builder import LayoutBuilder, snap_pose
from .geometry import Pose, chord
from .spec import LayoutSpec

MIN_PICK_CHORD_M = 0.05  # a robot picks from a belt only if it reaches at least this much of its centreline


@dataclass
class CellTemplate:
    """Machines in the cell's own frame, keyed by role (their ids), with the ports that join neighbours.

    ``entry`` is where items come in from upstream; ``exit`` (optional) is where unpicked items leave.
    """

    name: str
    layout: LayoutSpec
    entry: tuple[str, str]
    exit: tuple[str, str] | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def place(self, builder: LayoutBuilder, cell_id: str, pose: Pose) -> dict[str, str]:
        """Add the cell at ``pose``; returns role -> machine id (``<cell_id>_<role>``)."""
        ids = {m.machine_id: f"{cell_id}_{m.machine_id}" for m in self.layout.machines}
        for m in self.layout.machines:
            own = copy.deepcopy(m)  # placed machines never share mutable params with the template
            covers = [ids.get(c, c) for c in own.covers]
            placed = replace(own, machine_id=ids[m.machine_id], cell=cell_id, covers=covers)
            builder.add(placed, (pose @ m.pose).rounded())
        for c in self.layout.connections:
            builder.connect(ids[c.from_machine], ids[c.to_machine], c.exit_port, c.entry_port)
        return ids

    def attach(
        self, builder: LayoutBuilder, cell_id: str, upstream_id: str, exit_port: str
    ) -> dict[str, str]:
        """Add the cell snapped so its entry port sits on ``upstream_id``'s ``exit_port``, and connect."""
        role, port = self.entry
        local_entry = self.layout.machine(role).port_pose(port)
        ids = self.place(builder, cell_id, snap_pose(local_entry, builder[upstream_id].port_pose(exit_port)))
        builder.connect(upstream_id, ids[role], exit_port, port)
        return ids


CellSampler = Callable[[np.random.Generator], CellTemplate]


@dataclass(frozen=True)
class PickCellGeometry:
    """Dimensions of ``pick_cell`` (m). Lanes are lateral offsets from the feed line toward the robots."""

    belt_width: float = 0.9
    arm_lane: float = 1.0928
    out_lane: float = 2.1857
    link_length: float = 6.4
    link_clearance: float = 0.45
    out_lead: float = 1.0
    min_base_distance: float = 0.6
    sink_depth: float = 0.2


def pick_cell(
    robot: str = "ur20",
    *,
    n_robots: int = 2,
    reach: float = 1.733,
    overlap: float = 0.0,
    geometry: PickCellGeometry | None = None,
    belt_speed: float = 0.3,
    max_belt_speed: float = 0.6,
    spares: tuple[int, ...] = (),
) -> CellTemplate:
    """Robots in a row beside a feed line, each placing onto its own output belt.

    A link belt (out of every robot's reach) brings items onto feed belts, one per robot, split halfway
    between robots. Each robot picks from every feed belt it reaches and places on its own output belt;
    output belts chain to one sink. Unpicked items leave through the last feed belt (the cell's exit).

    ``overlap`` is the shared fraction of neighbouring robots' pick bands on the feed line, in [0, 1):
    the band is ``2 * sqrt(reach^2 - arm_lane^2)`` and robots stand ``band * (1 - overlap)`` apart
    (at least ``min_base_distance``). ``reach`` is the robot's nominal reach.

    ``spares`` lists robots (1-based) that get a spare: a standby robot (``robot_<i>_spare``, covering
    ``robot_<i>``) mirrored across the feed line, with its own output belt and sink (``spare_sink_<i>``).
    """
    g = geometry or PickCellGeometry()
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    if n_robots < 1:
        raise ValueError("a pick cell needs at least one robot")
    if reach <= g.arm_lane:
        raise ValueError(f"reach {reach} m does not reach the feed line {g.arm_lane} m away")

    def um(x: float) -> float:  # derived dimensions to micrometres, for readable files
        return round(x, 6)

    band = um(2 * math.sqrt(reach**2 - g.arm_lane**2))
    spacing = max(band * (1 - overlap), g.min_base_distance)
    first = g.link_length + band / 2 + g.link_clearance
    stations = [um(first + i * spacing) for i in range(n_robots)]
    end = um(stations[-1] + band / 2)
    cuts = [um((a + b) / 2) for a, b in itertools.pairwise(stations)]
    feed_edges = [g.link_length, *cuts, end]
    out_edges = [um(stations[0] - g.out_lead), *cuts, end]
    w = g.belt_width

    b = LayoutBuilder()

    def belt(role: str, start: float, stop: float, lane: float, fed: bool = True) -> None:
        m = mk.conveyor(role, um(stop - start), w, speed=belt_speed, max_speed=max_belt_speed, fed=fed)
        b.add(m, Pose((start + stop) / 2, lane))

    belt("link", 0.0, g.link_length, 0.0)
    feeds = [f"feed_{i + 1}" for i in range(n_robots)]
    outs = [f"out_{i + 1}" for i in range(n_robots)]
    upstream = "link"
    for role, (start, stop) in zip(feeds, itertools.pairwise(feed_edges), strict=True):
        belt(role, start, stop, 0.0)
        b.connect(upstream, role, mk.EXIT, mk.ENTRY)
        upstream = role
    for i, (role, (start, stop)) in enumerate(zip(outs, itertools.pairwise(out_edges), strict=False)):
        belt(role, start, stop, g.out_lane, fed=i > 0)
        if i:
            b.connect(outs[i - 1], role, mk.EXIT, mk.ENTRY)
    b.attach(mk.sink("sink", w, depth=g.sink_depth), mk.ENTRY, outs[-1], mk.EXIT)

    for i, station in enumerate(stations):
        rid = f"robot_{i + 1}"
        b.add(mk.robot(rid, robot, reach=reach), Pose(station, g.arm_lane, 0.0, -math.pi / 2))
        for feed in feeds:
            if _reaches(b, rid, feed):
                b.connect(feed, rid)
        b.connect(rid, outs[i])

    for i in spares:
        if not 1 <= i <= n_robots:
            raise ValueError(f"no robot {i} to give a spare (robots 1 to {n_robots})")
        station, (start, stop) = stations[i - 1], (out_edges[i - 1], out_edges[i])
        sid, out = f"robot_{i}_spare", f"out_{i}_spare"
        m = mk.conveyor(out, um(stop - start), w, speed=belt_speed, max_speed=max_belt_speed, fed=False)
        b.add(m, Pose((start + stop) / 2, -g.out_lane))
        b.attach(mk.sink(f"spare_sink_{i}", w, depth=g.sink_depth), mk.ENTRY, out, mk.EXIT)
        spare = mk.robot(sid, robot, reach=reach)
        spare.standby, spare.covers = True, [f"robot_{i}"]
        b.add(spare, Pose(station, -g.arm_lane, 0.0, math.pi / 2))
        for feed in feeds:
            if _reaches(b, sid, feed):
                b.connect(feed, sid)
        b.connect(sid, out)

    params = {"robot": robot, "n_robots": n_robots, "reach": reach, "overlap": overlap, "band": band}
    if spares:
        params["spares"] = list(spares)
    return CellTemplate(
        "pick_cell", b.build(), entry=("link", mk.ENTRY), exit=(feeds[-1], mk.EXIT), params=params
    )


def pick_cell_sampler(overlap: tuple[float, float] = (0.0, 0.7), **kwargs: Any) -> CellSampler:
    """A sampler that draws each cell's ``overlap`` uniformly from a range; other arguments are fixed."""

    def sample(rng: np.random.Generator) -> CellTemplate:
        return pick_cell(overlap=round(float(rng.uniform(*overlap)), 4), **kwargs)

    return sample


def _reaches(b: LayoutBuilder, robot_id: str, belt_id: str) -> bool:
    r, line = b[robot_id], b[belt_id].centreline()
    span = None if line is None else chord(r.pose.xy, r.params["reach"], *line)
    return span is not None and span[1] - span[0] >= MIN_PICK_CHORD_M


def connections_by_reach(layout: LayoutSpec, robot_id: str) -> tuple[list[str], list[str]]:
    """Machines a robot picks from and places onto."""
    picks = [c.from_machine for c in layout.connections if c.to_machine == robot_id and not c.by_ports]
    places = [c.to_machine for c in layout.connections if c.from_machine == robot_id and not c.by_ports]
    return picks, places


__all__ = [
    "CellSampler",
    "CellTemplate",
    "PickCellGeometry",
    "connections_by_reach",
    "pick_cell",
    "pick_cell_sampler",
]
