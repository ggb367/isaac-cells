"""Example controllers: constant-speed belts, round-robin diverters, random actions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ..interface import Action, ControlContext, ControllerSpec, Observation


@dataclass
class ConstantSpeed:
    """Runs every attached belt at ``speed`` m/s."""

    speed: float = 0.3
    period: float = 1.0

    def spec(self) -> ControllerSpec:
        """Slow period."""
        return ControllerSpec(period=self.period)

    def reset(self, ctx: ControlContext) -> None:
        """Nothing to reset."""

    def act(self, obs: Mapping[str, Observation], ctx: ControlContext) -> dict[str, Action]:
        """Same speed everywhere."""
        return {mid: {"speed": self.speed} for mid in obs}


@dataclass
class RoundRobin:
    """Switches every attached diverter to its next exit every ``period`` seconds."""

    period: float = 5.0
    _turn: int = 0

    def spec(self) -> ControllerSpec:
        """Switch period."""
        return ControllerSpec(period=self.period)

    def reset(self, ctx: ControlContext) -> None:
        """Start at the first exit."""
        self._turn = 0

    def act(self, obs: Mapping[str, Observation], ctx: ControlContext) -> dict[str, Action]:
        """Next exit for every diverter."""
        self._turn += 1
        out = {}
        for mid in obs:
            exits = [p.name for p in ctx.layout.machine(mid).ports_of("exit")]
            out[mid] = {"route": exits[self._turn % len(exits)]}
        return out


@dataclass
class RandomActions:
    """Random actions: robots get random end-effector targets near their tool and a random gripper state."""

    seed: int = 0
    radius: float = 0.2
    period: float = 0.5
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def spec(self) -> ControllerSpec:
        """Random actions twice a second."""
        return ControllerSpec(period=self.period)

    def reset(self, ctx: ControlContext) -> None:
        """Reseed."""
        self._rng = np.random.default_rng(self.seed)

    def act(self, obs: Mapping[str, Observation], ctx: ControlContext) -> dict[str, Action]:
        """A random action per machine, by kind."""
        out: dict[str, Action] = {}
        for mid, o in obs.items():
            kind = ctx.layout.machine(mid).kind
            if kind == "robot":
                p = np.asarray(o["tool_position"], float) + self._rng.uniform(-self.radius, self.radius, 3)
                out[mid] = {
                    "ee_pose": (tuple(p), tuple(o["tool_orientation"])),
                    "gripper": bool(self._rng.random() < 0.5),
                }
            elif kind in ("conveyor", "buffer"):
                out[mid] = {"speed": float(self._rng.uniform(0.0, 0.6))}
            elif kind == "diverter":
                exits = [p.name for p in ctx.layout.machine(mid).ports_of("exit")]
                out[mid] = {"route": exits[int(self._rng.integers(len(exits)))]}
        return out
