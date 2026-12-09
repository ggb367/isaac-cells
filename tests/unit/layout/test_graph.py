import pytest

from isaac_cells.layout import adjacency, branched, edge_list, line, pick_cell
from isaac_cells.layout.graph import FLOW, OVERLAP

# Default pick cell (two robots, no overlap): link, 2 feed belts, 2 robots, 2 output belts, sink.
CELL_NODES = 8
CELL_FLOW_EDGES = 8  # link>feed1>feed2, feed_i>robot_i, robot_i>out_i, out1>out2>sink


def test_line_5_counts() -> None:
    g = line(5).graph()
    # source + cells + overflow sink; source>c0, c_i>c_{i+1} (4), c4>overflow.
    assert g.number_of_nodes() == 1 + 5 * CELL_NODES + 1 == 42
    assert g.number_of_edges() == 5 * CELL_FLOW_EDGES + 1 + 4 + 1 == 46


def test_branched_8_counts() -> None:
    g = branched(8).graph()
    # source; per branch: trunk belt, diverter, one cell, branch overflow sink; trunk overflow sink.
    assert g.number_of_nodes() == 1 + 8 * (2 + CELL_NODES + 1) + 1 == 90
    # per branch: into trunk belt, trunk>div, div>cell, cell edges, cell>overflow; last div>trunk overflow.
    assert g.number_of_edges() == 8 * (1 + 1 + 1 + CELL_FLOW_EDGES + 1) + 1 == 97


def test_overlap_edges_weighted_by_shared_fraction() -> None:
    g = line(1, pick_cell(overlap=0.44)).graph()
    overlaps = [(u, v, d["weight"]) for u, v, d in g.edges(data=True) if d["relation"] == OVERLAP]
    assert sorted(overlaps) == [("c0_robot_1", "c0_robot_2", 0.44), ("c0_robot_2", "c0_robot_1", 0.44)]
    assert all(d["relation"] == FLOW for *_, d in line(1).graph().edges(data=True))


def test_exports_agree() -> None:
    layout = line(2, pick_cell(overlap=0.3))
    nodes, a = adjacency(layout)
    assert nodes[0] == "source"
    assert int(a.sum()) == len(edge_list(layout)) == layout.graph().number_of_edges()
    assert len(edge_list(layout, FLOW)) == len(layout.connections)


@pytest.mark.parametrize("kind", ["robot", "conveyor"])
def test_select(kind: str) -> None:
    layout = line(2)
    assert all(layout.machine(i).kind == kind for i in layout.select(kind=kind))
    assert len(layout.select(kind="robot", cell="c1")) == 2


def test_extent_covers_every_footprint():
    from isaac_cells.layout.generators import line

    layout = line(2)
    (x0, y0), (x1, y1) = layout.extent()
    for m in layout.machines:
        for x, y in m.footprint.corners(m.pose) if m.footprint else [m.pose.xy]:
            assert x0 - 1e-9 <= x <= x1 + 1e-9 and y0 - 1e-9 <= y <= y1 + 1e-9
