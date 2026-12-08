# Isaac Sim API notes (verified against the installed 6.2.0.0 wheel)

Each entry: the call, where it lives in the installed package, the doc link, and anything that differs from the docs. Package root: `python -c "import importlib.util as u; print(u.find_spec('isaacsim').origin)"` (do not `import isaacsim` to find it: see below).

## Install and launch (Phase 0, 2026-12-08)

| Call | Source | Notes |
|---|---|---|
| `pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com` | [install_python](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html) | **Differs:** with uv the resolve fails: `isaacsim-core==6.2.0.0` pins `tinyobjloader==2.0.0rc13`, a pre-release. Needs `--prerelease=allow` (set in `pyproject.toml` `[tool.uv]`). |
| `import isaacsim` | `isaacsim/__init__.py` | **Differs:** the import itself bootstraps Kit and, without `OMNI_KIT_ACCEPT_EULA=YES`, blocks on an interactive EULA prompt. Never import it before `sim.app.launch`, which checks the variable first. |
| `isaacsim.SimulationApp(launch_config: dict = None, experience: str = "")` | `exts/isaacsim.simulation_app/isaacsim/simulation_app/simulation_app.py:182` | Config keys in `DEFAULT_LAUNCHER_CONFIG` (line 92): `headless`, `renderer`, `width`, `height`, `extra_args`, `create_new_stage`, `open_usd`, `fast_shutdown`, ... `close(wait_for_replicator=True, skip_cleanup=False, exit_code=0)`, `update()`, `is_running()`. Type stub declares `isaacsim.SimulationApp` as `None`; cast it. |
| `VERSION` file | `isaacsim/VERSION` | **Differs:** the 6.2.0.0 wheel's Kit build reads `6.2.0-rc.14+release.52805.02189a84.gl`. GA is this rc build. |
| `get_assets_root_path(*, skip_check=False, accept_unsupported=True) -> str` | `isaacsim.storage.native.nucleus:630` | Reads carb setting `/persistent/isaac/asset_root/default` (`DEFAULT_ASSET_ROOT_PATH_SETTING`); raises `RuntimeError` if unset or unreachable. Default resolves to `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2`. A local mirror is set by writing that setting. |
| `isaacsim.core.experimental.utils.app.enable_extension(name, *, enabled=True) -> bool` | `exts/isaacsim.core.experimental.utils/.../impl/app.py:274` | Wraps `get_extension_manager().set_extension_enabled_immediate`. |
| `from isaacsim.asset.gen.conveyor import create_conveyor_belt` | `exts/isaacsim.asset.gen.conveyor/.../__init__.py:18` | Loads after enabling the extension. Signature to verify in Phase 2. |

## Timing

- First headless launch on a fresh install: about 4 minutes (Kit builds its caches). Later launches: about 10 s to a report.
