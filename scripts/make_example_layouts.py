"""Regenerate examples/layouts/*.yaml from the generators (tests check the files round-trip)."""

from pathlib import Path

from isaac_cells.layout import branched, grid, line, pick_cell, pick_cell_sampler, save

OUT = Path(__file__).parents[1] / "examples" / "layouts"
EXAMPLES = {
    "line_3": lambda: line(3),
    "branched_4": lambda: branched(4, pick_cell(overlap=0.3), seed=0),
    "grid_2x3_sampled": lambda: grid(2, 3, pick_cell_sampler(), seed=1),
}

if __name__ == "__main__":
    for name, make in EXAMPLES.items():
        print(save(make(), OUT / f"{name}.yaml"))
