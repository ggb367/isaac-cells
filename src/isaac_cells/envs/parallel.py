"""PettingZoo (parallel) and Gymnasium environments around the runtime. Pure Python.

Agents are machines. A ``make_runtime(seed)`` factory builds a fresh plant and runtime per episode (with any
background controllers already attached, for example belts or a supervisor); the environment attaches
itself to the agent machines. Each ``step`` sends one action per agent, holds it for ``step_s`` simulated
seconds and returns observations (``envs.spaces`` codecs), a shared reward (items newly reaching the useful
sinks: those downstream of a robot, or all sinks without robots) and truncation at ``max_s``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from pettingzoo import ParallelEnv

from isaac_cells.control.interface import Action, ControlContext, ControllerSpec, Observation, PlantState
from isaac_cells.control.runtime import Runtime
from isaac_cells.layout.spec import LayoutSpec

from .spaces import CODECS

RuntimeFactory = Callable[[int | None], Runtime]
Reward = Callable[[PlantState, PlantState], float]


def useful_sinks(layout: LayoutSpec) -> list[str]:
    """Sinks downstream of a robot (or every sink in a layout without robots)."""
    kinds = {m.machine_id: m.kind for m in layout.machines}
    down: dict[str, list[str]] = {}
    for c in layout.connections:
        down.setdefault(c.from_machine, []).append(c.to_machine)
    stack = [c.to_machine for c in layout.connections if kinds[c.from_machine] == "robot"]
    if not stack:
        return [mid for mid, k in kinds.items() if k == "sink"]
    seen: set[str] = set()
    while stack:
        mid = stack.pop()
        if mid not in seen:
            seen.add(mid)
            stack.extend(down.get(mid, []))
    return sorted(mid for mid in seen if kinds[mid] == "sink")


@dataclass
class _Relay:
    """The environment's seat in the runtime: sends each new action once (the runtime holds it)."""

    period: float
    pending: dict[str, Action] = field(default_factory=dict)

    def spec(self) -> ControllerSpec:
        return ControllerSpec(period=self.period)

    def reset(self, ctx: ControlContext) -> None:
        self.pending.clear()

    def act(self, obs: Mapping[str, Observation], ctx: ControlContext) -> dict[str, Action] | None:
        out, self.pending = self.pending, {}
        return out or None


class CellsParallelEnv(ParallelEnv):
    """Machines as agents, stepped together (PettingZoo parallel API)."""

    def __init__(
        self,
        make_runtime: RuntimeFactory,
        layout: LayoutSpec,
        agents: Sequence[str],
        *,
        step_s: float = 0.5,
        max_s: float = 60.0,
        reward: Reward | None = None,
    ) -> None:
        self.metadata = {"name": "isaac_cells_v0", "render_modes": []}
        self.make_runtime = make_runtime
        self.layout = layout
        self.possible_agents = list(agents)
        self.agents: list[str] = []
        self.step_s, self.max_s = step_s, max_s
        self._specs = {a: layout.machine(a) for a in agents}
        for a, m in self._specs.items():
            if m.kind not in CODECS:
                raise KeyError(f"agent {a}: no space codec for machine kind {m.kind!r}")
        self._obs_spaces = {a: CODECS[m.kind].observation_space(m) for a, m in self._specs.items()}
        self._act_spaces = {a: CODECS[m.kind].action_space(m) for a, m in self._specs.items()}
        self._sinks = useful_sinks(layout)
        self._reward = reward or self._throughput
        self.runtime: Runtime | None = None
        self._last_obs: dict[str, Observation] = {}
        self._state: PlantState | None = None

    def observation_space(self, agent: str) -> gym.Space:
        """One agent's observation space."""
        return self._obs_spaces[agent]

    def action_space(self, agent: str) -> gym.Space:
        """One agent's action space."""
        return self._act_spaces[agent]

    def _throughput(self, before: PlantState, after: PlantState) -> float:
        def count(st: PlantState) -> int:
            return sum(int(st.machines.get(k, {}).get("count", 0)) for k in self._sinks)

        return float(count(after) - count(before))

    def _observe(self) -> dict[str, np.ndarray]:
        assert self.runtime is not None
        out = {}
        for a in self.agents:
            o = self.runtime.plant.observe(a)
            sp = self.runtime.ctx.setpoints.get(a)
            if sp is not None:
                o["setpoint"] = sp
            self._last_obs[a] = o
            out[a] = CODECS[self._specs[a].kind].encode(self._specs[a], o)
        return out

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        """New episode: a fresh runtime from the factory."""
        self.runtime = self.make_runtime(seed)
        self._relay = _Relay(self.runtime.plant.tick)
        self.runtime.attach(self._relay, self.possible_agents)
        self.agents = list(self.possible_agents)
        self._t0 = self.runtime.plant.time
        self._state = self.runtime.plant.state()
        return self._observe(), {a: {} for a in self.agents}

    def step(self, actions: Mapping[str, Any]):
        """Send actions, simulate ``step_s``, observe."""
        assert self.runtime is not None and self._state is not None
        for a, act in actions.items():
            if a in self.agents:
                self._relay.pending[a] = CODECS[self._specs[a].kind].decode(
                    self._specs[a], act, self._last_obs.get(a, {})
                )
        self.runtime.run(self.step_s)
        state = self.runtime.plant.state()
        r = self._reward(self._state, state)
        self._state = state
        obs = self._observe()
        done = self.runtime.plant.time - self._t0 >= self.max_s - 1e-9
        agents = list(self.agents)
        rewards = {a: r for a in agents}
        terms = {a: False for a in agents}
        truncs = {a: done for a in agents}
        infos: dict[str, dict] = {a: {} for a in agents}
        if done:
            self.agents = []
        return obs, rewards, terms, truncs, infos

    def render(self) -> None:
        """No rendering here (see ``scripts/demo_video.py``)."""

    def close(self) -> None:
        """Drop the runtime."""
        self.runtime = None


class CellsEnv(gym.Env):
    """Single-agent Gymnasium view: one agent controls every listed machine (``Dict`` spaces)."""

    def __init__(
        self, make_runtime: RuntimeFactory, layout: LayoutSpec, machines: Sequence[str], **kwargs: Any
    ) -> None:
        self.metadata = {"render_modes": []}
        self.par = CellsParallelEnv(make_runtime, layout, machines, **kwargs)
        self.observation_space = gym.spaces.Dict({a: self.par.observation_space(a) for a in machines})
        self.action_space = gym.spaces.Dict({a: self.par.action_space(a) for a in machines})

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """New episode."""
        super().reset(seed=seed)
        obs, _ = self.par.reset(seed=seed, options=options)
        return obs, {}

    def step(self, action: Mapping[str, Any]):
        """One step for every machine; the shared reward."""
        agents = list(self.par.agents)
        obs, rewards, terms, truncs, _ = self.par.step(action)
        if not agents:
            return obs, 0.0, False, True, {}
        a0 = agents[0]
        return obs, rewards[a0], terms[a0], truncs[a0], {}
