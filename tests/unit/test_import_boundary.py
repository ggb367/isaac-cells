"""Only isaac_cells.sim may import Isaac Sim; everything else must import on a CPU-only machine."""

import ast
import importlib
import pkgutil
from pathlib import Path

import isaac_cells

ISAAC_ROOTS = {"isaacsim", "omni", "pxr", "carb", "warp"}
PKG_DIR = Path(isaac_cells.__file__).parent


def _imported_roots(path: Path) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def test_no_isaac_imports_outside_sim() -> None:
    offenders = {
        str(p.relative_to(PKG_DIR)): sorted(_imported_roots(p) & ISAAC_ROOTS)
        for p in PKG_DIR.rglob("*.py")
        if p.relative_to(PKG_DIR).parts[0] != "sim"
    }
    assert {k: v for k, v in offenders.items() if v} == {}


# Only these sim modules import without a running Isaac Sim app; the rest need launch() first.
SIM_ENTRY = {"isaac_cells.sim", "isaac_cells.sim.app"}


def test_every_module_imports_without_isaac() -> None:
    for mod in pkgutil.walk_packages([str(PKG_DIR)], prefix="isaac_cells."):
        if mod.name.startswith("isaac_cells.sim.") and mod.name not in SIM_ENTRY:
            continue
        importlib.import_module(mod.name)
