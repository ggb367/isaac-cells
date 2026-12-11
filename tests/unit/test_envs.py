"""PettingZoo API test and a Gymnasium check on a fake plant (no GPU)."""

import pytest

pytest.importorskip("pettingzoo")
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

from isaac_cells.control import ConstantSpeed, Runtime
from isaac_cells.envs import CellsEnv, CellsParallelEnv
from isaac_cells.layout.generators import branched

from .control.test_runtime import FakePlant

LAYOUT = branched(1)


def factory(seed):
    rt = Runtime(FakePlant(LAYOUT))
    rt.attach(ConstantSpeed(0.3), [m for m in LAYOUT.select(kind="conveyor") if "out" in m])
    return rt


def agents():
    return LAYOUT.select(kind="robot") + LAYOUT.select(kind="diverter") + ["trunk_0"]


def test_pettingzoo_parallel_api():
    env = CellsParallelEnv(factory, LAYOUT, agents(), step_s=0.1, max_s=3.0)
    parallel_api_test(env, num_cycles=40)


def test_gymnasium_single_agent():
    env = CellsEnv(factory, LAYOUT, agents(), step_s=0.1, max_s=1.0)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    obs, r, term, _, _ = env.step(env.action_space.sample())
    assert set(obs) == set(agents()) and r == 0.0 and not term
