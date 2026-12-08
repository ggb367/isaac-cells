# isaac-cells

Build robot work cells and multi-cell conveyor layouts procedurally in NVIDIA Isaac Sim, run them headless or with a GUI, and attach your own controllers (motion planners, scripted logic, learned policies) to any machine through one small interface. The main use is generating data: rollouts, logs, and labeled episodes from many layouts.

Status: early development (Phase 1 of [the build plan](docs/BUILD_PLAN.md): layouts as data).

## Install

Linux x86_64, Python 3.12, an NVIDIA GPU, GLIBC 2.35+.

```bash
git clone https://github.com/ggb367/isaac-cells && cd isaac-cells
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[sim,dev]"
```

Without a GPU, `uv pip install -e ".[dev]"` installs the pure-Python parts (layouts, controllers, faults, recording) and their tests.

Isaac Sim and its assets (robots, conveyor pieces) are NVIDIA software under the [Isaac Sim license](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/license-faq.html). This repository never redistributes them: you install Isaac Sim yourself and accept NVIDIA's EULA by setting `OMNI_KIT_ACCEPT_EULA=YES`.

## Check the environment

```bash
OMNI_KIT_ACCEPT_EULA=YES python scripts/check_env.py
```

Prints the Isaac Sim version, GPU, asset root, and whether the conveyor extension loads.

## Package layout

```
src/isaac_cells/
  layout/    layout specs, generators, validation, graph export   (pure Python)
  control/   controller interface and runtime                      (pure Python)
  faults/    fault models and schedules                            (pure Python)
  record/    episode recorder                                      (pure Python)
  sim/       everything that talks to Isaac Sim
```

## Tests

Enable the pre-push hook once per clone, so a push runs CI's checks first: `git config core.hooksPath .githooks` (or run `scripts/ci_local.sh`).

```bash
pytest tests/unit          # no GPU, no Isaac Sim
pytest tests/sim -m isaac  # needs Isaac Sim, runs headless
```

## License

Apache-2.0.
