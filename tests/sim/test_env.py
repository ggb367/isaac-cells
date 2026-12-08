import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "check_env.py"


@pytest.mark.isaac
def test_check_env_headless() -> None:
    # Kit cannot restart in one process, so each sim test that launches the app runs in a subprocess.
    env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"}
    out = subprocess.run([sys.executable, str(SCRIPT), "--headless"], env=env, capture_output=True, text=True)
    line = next(ln for ln in out.stdout.splitlines() if ln.startswith("ENV_REPORT "))
    report = json.loads(line.removeprefix("ENV_REPORT "))
    assert report["isaacsim_package"].startswith("6.2.0"), report
    assert report["asset_root_reachable"], report
    assert report["conveyor_extension"], report
    assert out.returncode == 0
