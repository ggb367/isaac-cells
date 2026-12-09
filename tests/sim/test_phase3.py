"""Phase 3 in one Kit process: runs scripts/accept/phase3.py and checks every scenario."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "accept" / "phase3.py"


@pytest.fixture(scope="module")
def scenarios() -> dict[str, dict]:
    env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"}
    out = subprocess.run([sys.executable, str(SCRIPT)], env=env, capture_output=True, text=True, timeout=600)
    rows = [
        json.loads(ln.removeprefix("SCENARIO "))
        for ln in out.stdout.splitlines()
        if ln.startswith("SCENARIO ")
    ]
    return {r["name"]: r for r in rows}


@pytest.mark.isaac
@pytest.mark.parametrize("name", ["robot_ur20", "robot_ur10e", "robot_franka", "robot_three_link", "suction"])
def test_scenario(scenarios: dict[str, dict], name: str) -> None:
    assert name in scenarios, f"scenario {name} did not report"
    assert scenarios[name]["pass"], scenarios[name]
