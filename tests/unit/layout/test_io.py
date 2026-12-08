from pathlib import Path

import pytest

from isaac_cells.layout import branched, dump_yaml, grid, line, load, loads, pick_cell, random_layout, save
from isaac_cells.layout.io import SchemaVersionError

EXAMPLES = sorted((Path(__file__).parents[3] / "examples" / "layouts").glob("*.yaml"))


@pytest.mark.parametrize(
    "layout", [line(3), branched(4, cells_per_branch=[1, 2, 1, 3]), grid(2, 2), random_layout(7)]
)
def test_yaml_spec_yaml_identical(layout) -> None:
    text = dump_yaml(layout)
    assert loads(text) == layout
    assert dump_yaml(loads(text)) == text


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_example_files_round_trip(path: Path) -> None:
    assert dump_yaml(load(path)) == path.read_text()


def test_json_round_trip(tmp_path: Path) -> None:
    layout = line(2, pick_cell(overlap=0.3))
    assert load(save(layout, tmp_path / "l.json")) == layout


def test_schema_version_checked() -> None:
    text = dump_yaml(line(1)).replace("schema_version: '0.1'", "schema_version: '9.9'")
    with pytest.raises(SchemaVersionError):
        loads(text)


def test_examples_exist() -> None:
    assert EXAMPLES
