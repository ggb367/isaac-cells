"""Load and save layouts as YAML or JSON. Output is canonical, so load -> save reproduces a saved file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .geometry import Footprint, Pose
from .spec import SCHEMA_VERSION, ConnectionSpec, LayoutSpec, MachineSpec, PortSpec


class SchemaVersionError(ValueError):
    """The file was written for a different layout schema."""


def to_dict(layout: LayoutSpec) -> dict[str, Any]:
    """Plain data; optional fields at their defaults are left out."""
    return {
        "schema_version": layout.schema_version,
        "metadata": layout.metadata,
        "machines": [_machine_to_dict(m) for m in layout.machines],
        "connections": [_connection_to_dict(c) for c in layout.connections],
    }


def from_dict(data: dict[str, Any]) -> LayoutSpec:
    """Inverse of ``to_dict``; checks ``schema_version``."""
    version = str(data.get("schema_version", ""))
    if version != SCHEMA_VERSION:
        raise SchemaVersionError(f"layout schema {version!r}, this library reads {SCHEMA_VERSION!r}")
    return LayoutSpec(
        machines=[_machine_from_dict(m) for m in data.get("machines", [])],
        connections=[ConnectionSpec(**c) for c in data.get("connections", [])],
        metadata=dict(data.get("metadata") or {}),
        schema_version=version,
    )


class _Dumper(yaml.SafeDumper):
    """Never writes anchors and aliases, so every machine reads on its own."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


def dumps(layout: LayoutSpec) -> str:
    """YAML text."""
    return yaml.dump(to_dict(layout), Dumper=_Dumper, sort_keys=False, default_flow_style=None, width=120)


def loads(text: str) -> LayoutSpec:
    """Parse YAML (JSON is valid YAML)."""
    return from_dict(yaml.safe_load(text))


def save(layout: LayoutSpec, path: str | Path) -> Path:
    """Write ``.yaml``/``.yml`` or ``.json`` by suffix."""
    path = Path(path)
    text = json.dumps(to_dict(layout), indent=2) + "\n" if path.suffix == ".json" else dumps(layout)
    path.write_text(text)
    return path


def load(path: str | Path) -> LayoutSpec:
    """Read a layout file."""
    return loads(Path(path).read_text())


def _pose_to_dict(p: Pose) -> dict[str, float]:
    return {"x": p.x, "y": p.y, "z": p.z, "yaw": p.yaw}


def _machine_to_dict(m: MachineSpec) -> dict[str, Any]:
    d: dict[str, Any] = {
        "machine_id": m.machine_id,
        "kind": m.kind,
        "asset": m.asset,
        "pose": _pose_to_dict(m.pose),
    }
    if m.cell is not None:
        d["cell"] = m.cell
    if m.params:
        d["params"] = m.params
    if m.footprint is not None:
        f = m.footprint
        d["footprint"] = {
            "length": f.length,
            "width": f.width,
            "center_x": f.center_x,
            "center_y": f.center_y,
        }
    if m.ports:
        d["ports"] = [
            {"name": p.name, "direction": p.direction, "pose": _pose_to_dict(p.pose)} for p in m.ports
        ]
    if m.standby:
        d["standby"] = True
    if m.covers:
        d["covers"] = list(m.covers)
    return d


def _machine_from_dict(d: dict[str, Any]) -> MachineSpec:
    return MachineSpec(
        machine_id=d["machine_id"],
        kind=d["kind"],
        asset=d["asset"],
        pose=Pose(**d["pose"]),
        params=dict(d.get("params") or {}),
        ports=[PortSpec(p["name"], p["direction"], Pose(**p["pose"])) for p in d.get("ports", [])],
        footprint=Footprint(**d["footprint"]) if "footprint" in d else None,
        cell=d.get("cell"),
        standby=bool(d.get("standby", False)),
        covers=list(d.get("covers", [])),
    )


def _connection_to_dict(c: ConnectionSpec) -> dict[str, Any]:
    d: dict[str, Any] = {"from_machine": c.from_machine, "to_machine": c.to_machine}
    if c.by_ports:
        d.update(exit_port=c.exit_port, entry_port=c.entry_port)
    return d
