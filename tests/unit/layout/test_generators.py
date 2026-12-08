import pytest

from isaac_cells.layout import (
    branched,
    check,
    dump_yaml,
    grid,
    line,
    pick_cell,
    pick_cell_sampler,
    random_layout,
)


@pytest.mark.parametrize(
    "make",
    [
        lambda s: line(4, pick_cell_sampler(), seed=s),
        lambda s: branched(5, pick_cell_sampler(), cells_per_branch=2, seed=s),
        lambda s: random_layout(s, n_cells=(2, 8)),
    ],
)
def test_same_seed_same_layout(make) -> None:
    assert dump_yaml(make(3)) == dump_yaml(make(3))
    assert dump_yaml(make(3)) != dump_yaml(make(4))


@pytest.mark.parametrize("overlap", [0.0, 0.3, 0.7])
@pytest.mark.parametrize("n_robots", [1, 2, 3])
def test_generated_layouts_validate(overlap: float, n_robots: int) -> None:
    cell = pick_cell(n_robots=n_robots, overlap=overlap)
    check(line(3, cell))
    check(branched(3, cell, cells_per_branch=[2, 1, 1], side="right"))
    check(grid(2, 3, cell))


def test_port_snapping_places_downstream_on_upstream_exit() -> None:
    layout = branched(2)
    for c in layout.connections:
        if c.exit_port and c.entry_port:
            out = layout.machine(c.from_machine).port_pose(c.exit_port)
            inp = layout.machine(c.to_machine).port_pose(c.entry_port)
            assert out.close_to(inp, 1e-5, 1e-6), c


def test_sampler_draws_per_cell() -> None:
    layout = line(6, pick_cell_sampler(overlap=(0.0, 0.7)), seed=1)
    overlaps = {cell["overlap"] for cell in layout.metadata["cells"].values()}
    assert len(overlaps) == 6
    assert all(0.0 <= o <= 0.7 for o in overlaps)


def test_metadata_records_seed_and_generator() -> None:
    meta = grid(2, 2, seed=5).metadata
    assert (meta["generator"], meta["seed"], meta["args"]["rows"]) == ("grid", 5, 2)


def test_bad_arguments() -> None:
    with pytest.raises(ValueError):
        pick_cell(overlap=1.0)
    with pytest.raises(ValueError):
        line(0)
    with pytest.raises(ValueError):
        branched(2, cells_per_branch=[1])


def test_cells_do_not_share_mutable_params() -> None:
    layout = line(2)
    layout.machine("c0_link").params["speed"] = 9.9
    assert layout.machine("c1_link").params["speed"] != 9.9
