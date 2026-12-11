"""Fixed-size observation and action spaces per machine kind, for learning libraries. Pure Python.

A ``KindCodec`` (registered in ``CODECS`` by machine kind) sizes a machine's spaces from its spec and turns
its observation dict into a flat ``float32`` vector and a space sample back into an action dict. Missing
observation entries encode as zeros, so fakes and partial observations still fit the spaces.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from gymnasium import spaces

from isaac_cells.control.interface import Action, Observation
from isaac_cells.layout.spec import MachineSpec
from isaac_cells.registry import Registry
from isaac_cells.robots import ROBOTS


@dataclass(frozen=True)
class KindCodec:
    """Spaces and conversions for one machine kind."""

    observation_space: Callable[[MachineSpec], spaces.Space]
    encode: Callable[[MachineSpec, Observation], np.ndarray]
    action_space: Callable[[MachineSpec], spaces.Space]
    decode: Callable[[MachineSpec, Any, Observation], Action]


CODECS: Registry[KindCodec] = Registry("space codec")
ROBOT_ITEMS = 4  # nearest items a robot's vector observes
ROBOT_STEP_M = 0.05  # tool displacement per unit of a robot action


def _box(n: int, low: float = -np.inf, high: float = np.inf) -> spaces.Box:
    return spaces.Box(low, high, (n,), np.float32)


def _vec(o: Observation, key: str, n: int) -> np.ndarray:
    v = o.get(key)
    if v is None:
        return np.zeros(n)
    a = np.asarray(v, float).ravel()
    return a[:n] if a.size >= n else np.pad(a, (0, n - a.size))


def _joints(m: MachineSpec) -> int:
    return len(ROBOTS[m.asset].arm_joints) if m.asset in ROBOTS else 6


def _robot_obs(m: MachineSpec, o: Observation) -> np.ndarray:
    n = _joints(m)
    tool = _vec(o, "tool_position", 3)
    rows = []
    items: Mapping[Any, Mapping[str, Any]] = o.get("items") or {}
    near = sorted(items.values(), key=lambda it: float(np.linalg.norm(np.asarray(it["position"]) - tool)))
    for it in near[:ROBOT_ITEMS]:
        rows.append(
            np.concatenate([np.asarray(it["position"], float) - tool, np.asarray(it["size"], float), [1.0]])
        )
    rows += [np.zeros(7)] * (ROBOT_ITEMS - len(rows))
    parts = [
        _vec(o, "q", n),
        _vec(o, "qd", n),
        tool,
        _vec(o, "tool_orientation", 4),
        [float(bool(o.get("gripper")))],
        [float(o.get("holding") is not None)],
        *rows,
    ]
    return np.concatenate(parts).astype(np.float32)


def _robot_decode(m: MachineSpec, a: Any, o: Observation) -> Action:
    a = np.clip(np.asarray(a, float), -1.0, 1.0)
    tool = _vec(o, "tool_position", 3)
    quat = (
        tuple(_vec(o, "tool_orientation", 4))
        if o.get("tool_orientation") is not None
        else (0.0, 1.0, 0.0, 0.0)
    )
    return {"ee_pose": (tuple(tool + ROBOT_STEP_M * a[:3]), quat), "gripper": bool(a[3] > 0)}


CODECS.add(
    "robot",
    KindCodec(
        lambda m: _box(2 * _joints(m) + 9 + 7 * ROBOT_ITEMS),
        _robot_obs,
        lambda m: _box(4, -1.0, 1.0),
        _robot_decode,
    ),
)


def _belt_max(m: MachineSpec) -> float:
    return float(m.params.get("max_speed", 2 * float(m.params.get("speed", 0.3))))


CODECS.add(
    "conveyor",
    KindCodec(
        lambda m: _box(1),
        lambda m, o: _vec(o, "speed", 1).astype(np.float32),
        lambda m: spaces.Box(0.0, _belt_max(m), (1,), np.float32),
        lambda m, a, o: {"speed": float(np.clip(np.asarray(a, float).ravel()[0], 0.0, _belt_max(m)))},
    ),
)


def _zones(m: MachineSpec) -> int:
    return int(m.params.get("n_zones", 1))


CODECS.add(
    "buffer",
    KindCodec(
        lambda m: _box(2 * _zones(m)),
        lambda m, o: np.concatenate(
            [_vec(o, "zone_speed", _zones(m)), _vec(o, "zone_blocked", _zones(m))]
        ).astype(np.float32),
        lambda m: spaces.Box(0.0, _belt_max(m), (_zones(m),), np.float32),
        lambda m, a, o: {"zone_speed": [float(v) for v in np.clip(np.asarray(a, float), 0.0, _belt_max(m))]},
    ),
)


def _exits(m: MachineSpec) -> list[str]:
    return [p.name for p in m.ports_of("exit")]


def _diverter_obs(m: MachineSpec, o: Observation) -> np.ndarray:
    ex = _exits(m)
    hot = np.zeros(len(ex))
    if o.get("route") in ex:
        hot[ex.index(o["route"])] = 1.0
    return np.concatenate([hot, [float(bool(o.get("occupied")))], _vec(o, "speed", 1)]).astype(np.float32)


CODECS.add(
    "diverter",
    KindCodec(
        lambda m: _box(len(_exits(m)) + 2),
        _diverter_obs,
        lambda m: spaces.Discrete(len(_exits(m))),
        lambda m, a, o: {"route": _exits(m)[int(a)]},
    ),
)
