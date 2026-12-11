"""Phase 8 in one Kit process: runs scripts/accept/phase8.py --quick and checks every scenario."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "accept" / "phase8.py"


@pytest.fixture(scope="module")
def scenarios() -> dict[str, dict]:
    env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"}
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--quick"], env=env, capture_output=True, text=True, timeout=1500
    )
    rows = [
        json.loads(ln.removeprefix("SCENARIO "))
        for ln in out.stdout.splitlines()
        if ln.startswith("SCENARIO ")
    ]
    return {r["name"]: r for r in rows}


@pytest.mark.isaac
@pytest.mark.parametrize("name", ["pettingzoo", "batch"])
def test_scenario(scenarios: dict[str, dict], name: str) -> None:
    assert name in scenarios, f"scenario {name} did not report"
    assert scenarios[name]["pass"], scenarios[name]
