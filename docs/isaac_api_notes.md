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

## Conveyors, items, stepping (Phase 2, 2026-12-08)

| Call | Source | Notes |
|---|---|---|
| `SimulationManager.setup_simulation(dt=...)`, `.step(steps=n)`, `.get_num_physics_steps()` | `isaacsim.core.simulation_manager` (`impl/simulation_manager.py:823, 968, 914`) | `isaacsim.core.api` (`World`) is deprecated in 6.2 (`extsDeprecated/`). `step()` calls PhysX `simulate()` directly: no app update, no rendering, no OmniGraph. Physics must be initialised first (timeline `play()` + one `app.update()`). |
| `create_conveyor_belt(stage, conveyor_prim, prim_name="ConveyorBeltGraph")` | `isaacsim.asset.gen.conveyor` (`impl/conveyor.py:28`) | Enable the extension first. Builds `OnPlaybackTick -> IsaacConveyor` with a `Velocity` graph variable feeding `inputs:velocity`; node inputs `direction`, `enabled`, `curved`, `velocity`, `animate*`. **Ticks only in the Kit app loop:** under `SimulationManager.step` the belt does not move (measured dx = 0.0 m over 2 s; 1.0 m with `app.update()`). |
| `PhysxSchema.PhysxSurfaceVelocityAPI`: `surfaceVelocity`, `surfaceAngularVelocity`, `surfaceVelocityLocalSpace` (default true) | `omni.usd.schema.physx` `generatedSchema.usda` | **Differs from what one would assume:** local space includes the prim's scale (a belt scaled 6 x 0.9 x 0.1 ran 6x too fast), so the body must be an unscaled Xform with a scaled collider child. **Angular velocity is in degrees/s** (USD convention). Writing the attribute at runtime takes effect on the next step. |
| `isaacsim.core.experimental.prims.RigidPrim(paths)`: `get_world_poses()`, `set_world_poses(positions, orientations, indices=)`, `set_velocities(lin, ang, indices=)`, `set_masses(m, indices=)` | `impl/rigid_prim.py:101, 234, 296, 474, 843` | Quaternions `wxyz`. Returns `warp` arrays (`.numpy()`). Create after `play()`. |
| Track assets `Isaac/Props/Conveyors/ConveyorBelt_A01..A49.usd` | asset root 6.2; piece table in `isaacsim.asset.gen.conveyor.ui/data/track_types.json` | Belt style: A06 straight, A12/A15/A18 90 deg curves (small/medium/large), A21 Y-merge, A24 T-merge (two driven surfaces `Belt`, `Belt_01`). Fixed sizes, so this library builds colliders procedurally to the spec's exact size; the pieces are visual options. |
| `DigitalTwin/Assets/Warehouse/Shipping/Cardboard_Boxes/Cube_A/CubeBox_A{01..10}_{10..92}cm_PR_NVD_01.usd` | content root `.../Assets/` (sibling of `Isaac/6.2`) | Visual only (no physics APIs), centimetres, origin at the bottom face, root prim already has xformOps (reference it on a child prim). |

## Stage, physics and stepping (Phase 2, 2026-12-08)

| Call | Source | Notes |
|---|---|---|
| `SimulationManager.setup_simulation(dt=..., device=...)` | `isaacsim.core.simulation_manager` (`impl/simulation_manager.py:823`) | Creates the physics scene if missing and sets dt. `isaacsim.core.api` (`World`) is in `extsDeprecated` in 6.2; this library does not use it. |
| `SimulationManager.step(steps=n)` | same, line 968 | Raw PhysX steps, no Kit frame and no rendering: about 6.5x real time for one belt, 3.5x for 5 cells with 32 items. **OmniGraph does not tick** in this loop. |
| `SimulationManager.get_num_physics_steps()` / `get_simulation_time()` | same, lines 914/896 | Correct in both raw stepping and `app.update()` (one Kit frame = 1/60 s = 2 steps at 1/120). Use these, not a count of calls. |
| `omni.timeline.get_timeline_interface().play()` + one `app.update()` | omni.timeline | Initialises physics; create tensor views after it. |
| `isaacsim.core.experimental.prims.RigidPrim(paths)` | `isaacsim.core.experimental.prims` (`impl/rigid_prim.py:101`) | `get_world_poses()` -> `(wp.array (N,3), wp.array (N,4) wxyz)`; `set_world_poses(pos, quat_wxyz, indices=)` teleports; `set_velocities(lin, ang, indices=)`; `set_masses(m, indices=)`. One view over the whole item pool. |
| `PhysxSchema.PhysxSurfaceVelocityAPI` | PhysX schema (`physxSurfaceVelocity:surfaceVelocity`, `surfaceAngularVelocity`, `surfaceVelocityLocalSpace=1`) | **Differs from what you would assume:** (1) local space includes the prim's scale, so a belt prim scaled to 6 m runs 6x too fast; drive an unscaled body and scale only the collider child. (2) `surfaceAngularVelocity` is in **degrees** per second (USD convention), about the body origin. Writes to the USD attribute take effect while playing. |
| `isaacsim.asset.gen.conveyor.create_conveyor_belt(stage, prim, prim_name="ConveyorBeltGraph")` | `impl/conveyor.py:28` | Wires `OnPlaybackTick -> IsaacConveyor` with a graph variable `Velocity` feeding `inputs:velocity`. Node inputs in 6.2: `animateDirection, animateScale, animateTexture, curved, delta, direction, enabled, onStep, velocity` (same as the 4.5 page). Ticks only with `app.update()`. The extension must be enabled first (`enable_extension`). |
| Track assets `Isaac/Props/Conveyors/ConveyorBelt_A01..A49.usd` | `isaacsim.asset.gen.conveyor.ui/data/track_types.json` | Belt-style pieces: A06 straight, A09 start, A12/A15/A18 90 degree curves (small/medium/large), A21 Y-merge, A24 T-merge (each branch its own driven `Belt`/`Belt_01`), A25-A28 ramps. Fixed sizes, so layouts with arbitrary lengths build their own colliders; track pieces can be added later as visuals. |
| CubeBox props | `<content root>/DigitalTwin/Assets/Warehouse/Shipping/Cardboard_Boxes/Cube_A/CubeBox_A01_10cm ... A10_92cm_PR_NVD_01.usd` | Present on the 6.2 server (content root = asset root without `/Isaac/6.2`). Visual only (no physics APIs), centimetres, origin at the bottom face, root prim already has xform ops (reference it under your own Xform). |
