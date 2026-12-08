"""The layout graph: machines as nodes, item flow as directed edges, pick-area overlap between robots.

Graph-based controllers read topology from here, without touching the simulator.
"""

from __future__ import annotations

import itertools

import networkx as nx
import numpy as np

from .geometry import chord
from .spec import LayoutSpec

FLOW, OVERLAP = "flow", "overlap"


def layout_graph(layout: LayoutSpec) -> nx.DiGraph:
    """A directed graph of the layout.

    Nodes carry ``kind``, ``cell``, ``asset`` and ``standby``. Each connection is a ``flow`` edge from
    upstream to downstream. Two robots whose pick areas overlap on a shared belt are joined by an
    ``overlap`` edge in each direction, with ``weight`` the shared length over the shorter pick area.
    """
    g = nx.DiGraph()
    for m in layout.machines:
        g.add_node(m.machine_id, kind=m.kind, cell=m.cell, asset=m.asset, standby=m.standby)
    for c in layout.connections:
        g.add_edge(
            c.from_machine, c.to_machine, relation=FLOW, exit_port=c.exit_port, entry_port=c.entry_port
        )
    for a, b, weight in pick_overlaps(layout):
        g.add_edge(a, b, relation=OVERLAP, weight=weight)
        g.add_edge(b, a, relation=OVERLAP, weight=weight)
    return g


def pick_overlaps(layout: LayoutSpec) -> list[tuple[str, str, float]]:
    """Robot pairs whose pick areas share belt length, with the shared fraction of the shorter area."""
    windows: dict[str, dict[str, tuple[float, float]]] = {}
    for c in layout.connections:
        if c.by_ports:
            continue
        robot, belt = layout.machine(c.to_machine), layout.machine(c.from_machine)
        line = belt.centreline()
        if robot.kind != "robot" or line is None:
            continue
        span = chord(robot.pose.xy, float(robot.params["reach"]), *line)
        if span is not None:
            windows.setdefault(robot.machine_id, {})[belt.machine_id] = span
    pairs: list[tuple[str, str, float]] = []
    for r1, r2 in itertools.combinations(windows, 2):
        shared = sum(
            max(0.0, min(w1[1], w2[1]) - max(w1[0], w2[0]))
            for belt, w1 in windows[r1].items()
            if (w2 := windows[r2].get(belt)) is not None
        )
        if shared > 1e-6:
            total = min(sum(hi - lo for lo, hi in windows[r].values()) for r in (r1, r2))
            pairs.append((r1, r2, round(shared / total, 6)))
    return pairs


def edge_list(layout: LayoutSpec, relation: str | None = None) -> list[tuple[str, str]]:
    """Directed edges as ``(from, to)`` pairs, optionally of one relation."""
    return [(u, v) for u, v, r in layout_graph(layout).edges(data="relation") if relation in (None, r)]


def adjacency(layout: LayoutSpec, relation: str | None = None) -> tuple[list[str], np.ndarray]:
    """Node order (layout order) and a 0/1 adjacency matrix, ``A[i, j] = 1`` for an edge i -> j."""
    nodes = [m.machine_id for m in layout.machines]
    index = {n: i for i, n in enumerate(nodes)}
    a = np.zeros((len(nodes), len(nodes)), dtype=np.int8)
    for u, v in edge_list(layout, relation):
        a[index[u], index[v]] = 1
    return nodes, a
