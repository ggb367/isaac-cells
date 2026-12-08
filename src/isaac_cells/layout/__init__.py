"""Layouts as data: specs, generators, validation, graph export, YAML/JSON I/O. Pure Python."""

from .cells import CellTemplate, PickCellGeometry, pick_cell, pick_cell_sampler
from .generators import GENERATORS, branched, grid, line, random_layout
from .geometry import Footprint, Pose
from .graph import adjacency, edge_list, layout_graph
from .io import dumps as dump_yaml
from .io import load, loads, save
from .kinds import KINDS, KindRule
from .spec import SCHEMA_VERSION, ConnectionSpec, LayoutSpec, MachineSpec, PortSpec
from .validate import CHECKS, Issue, LayoutError, check, validate

__all__ = [
    "CHECKS",
    "GENERATORS",
    "KINDS",
    "SCHEMA_VERSION",
    "CellTemplate",
    "ConnectionSpec",
    "Footprint",
    "Issue",
    "KindRule",
    "LayoutError",
    "LayoutSpec",
    "MachineSpec",
    "PickCellGeometry",
    "PortSpec",
    "Pose",
    "adjacency",
    "branched",
    "check",
    "dump_yaml",
    "edge_list",
    "grid",
    "layout_graph",
    "line",
    "load",
    "loads",
    "pick_cell",
    "pick_cell_sampler",
    "random_layout",
    "save",
    "validate",
]
