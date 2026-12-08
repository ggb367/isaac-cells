"""Procedural robot work cells and conveyor layouts in NVIDIA Isaac Sim.

Pure-Python subpackages (``layout``, ``control``, ``faults``, ``record``) import without Isaac Sim.
Everything that touches Isaac Sim lives in ``isaac_cells.sim``; start it with ``isaac_cells.sim.launch``.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("isaac-cells")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0"

__all__ = ["__version__"]
