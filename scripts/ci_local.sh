#!/usr/bin/env bash
# Run exactly what .github/workflows/ci.yml runs, in a fresh venv, before pushing.
set -euo pipefail
cd "$(dirname "$0")/.."
venv="$(mktemp -d)/venv"
trap 'rm -rf "$(dirname "$venv")"' EXIT
uv venv -q --python 3.12 "$venv"
uv pip install -q --python "$venv" -e ".[dev]"
"$venv/bin/ruff" check .
"$venv/bin/ruff" format --check .
"$venv/bin/pyright" src/isaac_cells/layout src/isaac_cells/control src/isaac_cells/faults src/isaac_cells/record src/isaac_cells/sensors src/isaac_cells/metrics src/isaac_cells/baselines src/isaac_cells/envs src/isaac_cells/batch.py src/isaac_cells/items src/isaac_cells/robots src/isaac_cells/spatial.py src/isaac_cells/registry.py
"$venv/bin/pytest" -q tests/unit
echo "CI checks passed"
