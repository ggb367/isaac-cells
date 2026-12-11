# Build plan: procedural conveyor-cell layouts in Isaac Sim

Work one phase at a time: write a short plan for the phase, implement it, run its acceptance tests, and stop. Report what passed, what failed, and every Isaac Sim API that differed from the docs (record those in `docs/isaac_api_notes.md`). Do not start the next phase until the maintainer says so. Never guess an Isaac Sim call; look it up in the installed package or the 6.2 docs first.

## Phases

Each phase lists what to build and the tests that close it. Tests under `tests/unit` must pass with no GPU; tests under `tests/sim` need Isaac Sim and run headless.

### Phase 0. Scaffold and environment check
- `pyproject.toml` with extras `[sim]`, `[lab]`, `[dev]`; ruff, pyright, pytest, pre-commit; Apache-2.0 `LICENSE`; README stub.
- `sim/app.py` with `launch(headless=True)`; `scripts/check_env.py` that prints the Isaac Sim version, GPU, asset root path, and whether `isaacsim.asset.gen.conveyor` loads.
- **Accept:** `pytest tests/unit` passes on CPU-only CI. `python scripts/check_env.py` runs headless on the GPU machine and reports Isaac Sim 6.2.0 and a reachable asset root.

### Phase 1. Layout spec, generators, validation (no Isaac Sim)
- `layout/spec.py`, `io.py` (YAML round trip with `schema_version`), `generators.py` (`line`, `branched`, `grid`, all seeded), `validate.py`, `graph.py`.
- Port snapping: connecting an exit port to an entry port places the downstream machine so the poses match.
- **Accept:** YAML to spec to YAML is identical. The same seed gives the same layout. Validation rejects overlapping footprints, dangling ports, a diverter with fewer than two exits, and cycles unless `allow_cycles=True`. `graph()` returns the expected node and edge counts for `line(5)` and `branched(8)`.

### Phase 2. Conveyors and items in Isaac Sim
- Build conveyors from Isaac Sim's track assets (`Isaac/Props/Conveyors`, the Conveyor Track Builder dataset), driven through `create_conveyor_belt(stage, conveyor_prim)` from `isaacsim.asset.gen.conveyor`. That function wires an action graph with the `IsaacConveyor` node and applies `RigidBodyAPI`, `CollisionAPI`, and `PhysxSurfaceVelocityAPI` to the belt prim. Node inputs include `velocity`, `direction`, `enabled`, and `curved`.
- Keep belt driving behind one class (`sim/conveyors.py::BeltDrive`) so it can switch between the OmniGraph node and writing surface velocity directly. Pick whichever passes the tests below in headless stepping, and report why.
- Diverters: prototype from the T-split and Y-split track pieces, with each exit as its own driven surface, and `route` selecting which exit surface runs. If that does not route items reliably, prototype a pusher (a kinematic paddle) and report both results.
- Items: `Source` dumps piles or streams boxes from a seeded size and mass distribution at a set arrival rate; `Sink` removes and counts them. Set physics material friction as the conveyor docs require.
- Items (see "Items" in `CLAUDE.md`): procedural generators for boxes, flat packs and poly bags at `rigid` and `jointed` fidelity. `Source` spawns a seeded mix of kinds at a set arrival rate.
- `scripts/import_mesh.py`, `scripts/download_assets.py`, and `assets/manifest.yaml`, as in `CLAUDE.md`.
- One test that puts a PhysX deformable on a running belt, to check whether it still sinks through in 6.2. Report the result. If it sinks, do not build deformable items for belts.
- **Accept:** on a straight belt at 0.5 m/s, a box travels from source to sink in the expected time within 10%. On a 90° curve, 50 boxes in a row all arrive. A diverter set to alternate exits sends 50 boxes 25/25. With the belt disabled, boxes stay within 1 cm. Runs headless at real-time factor of at least 1 on the GPU machine for a 5-cell layout.
- **Accept (items):**
  - 50 mixed items (boxes, flat packs, poly bags) in a row all arrive around a 90° curve;
  - a run of 200 items for each kind and fidelity reports items simulated per wall-clock second;
  - Poly Haven's Cardboard Box 01 imports, scales to three sizes, and rides a belt from source to sink, and its manifest entry records the source and license;
  - the same seed gives the same sequence of item kinds, sizes, and masses;
  - a unit test (no GPU) checks that the manifest contains only CC0 or CC BY entries.

- **Status (2026-12-08): done for belts, curves, diverters and boxes.** Items use NVIDIA's CubeBox props (21, 26, 42 cm) as box variants for now, by decision. Deferred within Phase 2: procedural flat packs and poly bags (rigid and jointed), `scripts/import_mesh.py`, `scripts/download_assets.py`, `assets/manifest.yaml` and its license test, the deformable-on-belt test, and the 200-item throughput runs. Results: `scripts/accept/phase2.py`.
  - Belt drive: `surface_velocity` (direct `PhysxSurfaceVelocityAPI`) is the default; it works under raw physics stepping (3.5x to 6x real time headless). The OmniGraph `IsaacConveyor` backend ticks only in the Kit app loop (`step_mode="app"`).
  - Diverters: switchable split belts (the junction surface's motion points at the routed exit, switched after `switch_time`), procedural so any width works. Belt colliders are built to spec size; NVIDIA track pieces are not used as visuals yet.
  - Quick acceptance: `tests/sim/test_phase2.py` (about 30 s).

### Phase 3. Robots
- `registry.py` robot entries: name, asset path (from the 6.2 robot catalog; prefer `Isaac/Robots_Multiphysics/...` entries marked validated), joint names, home pose, gripper type, mounting offset. Start with UR20 (the cell's robot; its USD has no `tool0`, the tool frame is `wrist_3_link/flange`), UR10e, Franka, and one user-supplied robot imported from URDF to prove the path for custom robots.
- `sim/robots.py`: load, place on a mount, expose joint state and joint/gripper commands; a suction gripper (attach by fixed joint after continuous contact, with a success probability so worn cups can be faulted); `ee_pose` through a swappable IK backend (Isaac Sim's own kinematics solver as the default).
- **Accept:** every registered robot loads in a cell headless. A joint position target is tracked within 0.01 rad within 2 s. A URDF robot added through the registry alone (no code change) loads and moves.
- **Status (2026-12-08): done.** Results: `scripts/accept/phase3.py` (about 20 s), `tests/sim/test_phase3.py`.
  - Robots: UR20, UR10e and Franka from `Isaac/Robots_Multiphysics/...`; user robots register from YAML (`load_robots`, example `examples/robots/robots.yaml` with a primitives-only URDF arm). The robot registry lives in `isaac_cells.robots` rather than `registry.py`, which keeps the generic `Registry` class.
  - IK default: one damped-least-squares step per update on the Jacobian PhysX reports (`jacobian` backend). It needs no per-robot kinematics files, so URDF robots work at once. Not Isaac Sim's own solver as planned: Lula is deprecated in 6.2, and cuMotion ships kinematics configs only for Franka and UR10 (not UR20 or UR10e). A cuMotion backend can be registered later in `IK_BACKENDS`.
  - Suction: "contact" is geometric (tool point on an item's top face within 2 cm for 0.1 s), not physics contact reports. Disabling robot-item collisions on approach (a known need from earlier work) is left for Phase 5, where approach motions exist.

### Phase 4. Builder and world
- `sim/builder.py`: `build(LayoutSpec) -> World` places every machine at `/World/Layout/<machine_id>`, makes connections, and returns handles. `world.select(kind=..., cell=...)`.
- `sim/clone.py`: N copies of one layout in a stage through `isaacsim.core.cloner`, each with its own seed.
- **Accept:** `branched(8)` builds and steps for 60 simulated seconds headless with items flowing to sinks. Building from YAML and from the Python generator gives identical prim trees. Four clones run in one stage without items crossing between copies.
- **Status (2026-12-08): done.** Results: `scripts/accept/phase4.py`, `tests/sim/test_phase4.py` (about 60 s).
  - `branched(8)` (90 machines, 16 UR20s) builds in 3.5 s and runs at 3.3x real time; with a scripted diverter route, items reach sinks and none are lost. YAML and generator builds give identical prim trees (compared by `sim.stage.describe`; a 1 cm belt move is detected). Four copies, seeds 0-3, keep every item inside their own extent and produce four different item sequences.
  - Copies are built directly at `/World/Envs/env_<i>` rather than with `isaacsim.core.cloner`: each copy needs its own live handles (belt drives, item-pool view, sources, sinks, robots), and a copy builds in under a second. Everything a `World` reports is in its layout frame.
  - Found and fixed: a diverter branch must carry items round an arc to the exit centreline (surface rotation about a pivot) and must not switch while an item is on the junction; pushing items sideways dropped about one in three off the link belt's edge.

### Phase 5. Controller interface and runtime
- `control/interface.py` and `control/runtime.py` as in `CLAUDE.md`. Per-controller control periods, action holding, observation and action specs per machine kind, `ctx.neighbors`, opt-in privileged state.
- Example controllers: constant-speed belt, round-robin diverter, random actions.
- The standard central controller (`control/central/`, pure Python): each tick, a minimum-cost flow of items through the layout graph over transit time (`networkx` min-cost flow on a time-expanded graph, in `control/flow.py`, which Phase 7b's central replanner reuses), from privileged state, turned into robot pick assignments, belt and buffer speeds, and diverter routes. A scripted pick-and-place layer executes each robot's assignment: move above the item, suction on until attached, move to the place point on its output belt, suction off; no timers, idle when nothing is assigned. Tested first on a fake world with no GPU.
- **Accept:** the singulation example (pile source, trunk belt, two diverters, two two-arm cells) runs for 5 simulated minutes under the central controller and every package reaches a sink singulated (alone in its place slot). On a fake world the central controller's flow matches a hand-computed optimum on a two-cell layout. Swapping the scripted robot controller for a random-action controller requires changing one line and no layout change. One controller attached to all robots receives a dict keyed by `machine_id`. A unit test with a fake `World` checks control periods and action holding with no GPU.
- **Status (2026-12-10): passes.** Results: `scripts/accept/phase5.py`, `tests/sim/test_phase5.py` (90 s run plus the controller swap, about 90 s), `tests/unit/control/` (fake plant, no GPU). Demo: `scripts/demo_video.py` renders line, branched and grid layouts picking and placing, with conveyor-track visuals.
  - Singulation, 300 s at 20 items/min in piles of three: 81 placed singulated, 0 lost, 0 to the overflow, 0 placed items touching on an output belt; 1 of 86 picks aborted. Swapping the robots' controller for `RandomActions` is one line.
  - `SimPlant` (`sim/plant.py`) adapts a `World` to the runtime; observers and action appliers are registries per machine kind.
  - Central controller additions found necessary in the sim: largest-deficit diverter routing; belt indexing (a last-chance pick belt stops while an unpicked item is about to leave reach) with stops cascading upstream; overflow sinks cost in the flow plan; the plan uses the executing layer's real robot cycle; assignments stay within reach and skip items buried beside taller ones.
  - Scripted pick-and-place: cylindrical moves about the base, the held box turns with the arm, carry paths clear neighbouring and moving items (velocity prediction), climbs up and in across the belt before swinging, waits beside the output belt until the place spot is clear, presses and settles before release.
  - Found and fixed in `sim/`: items asleep on a stopped belt ignore the restarted surface (the plant wakes items on every restart); suction grips whichever face points up; pose reads are cached per physics step.

### Phase 6. Sensors, metrics, recording
- Photo eyes (raycast beam) and zone sensors; metrics (throughput per sink, items in transit, per-machine utilization, item dwell time).
- `record/`: episode recorder that writes observations, actions, faults, events, and the layout spec per episode (Zarr or HDF5; pick one and justify).
- **Accept:** a photo eye counts 50 of 50 passing boxes. A recorded episode reloads and replays the same actions to the same item counts with the same seed.
- **Status (2026-12-10): passes.** Results: `scripts/accept/phase6.py`, `tests/sim/test_phase6.py` (about 2 min), `tests/unit/test_sensors.py`, `tests/unit/test_metrics_record.py`.
  - Photo eye: 50 of 50 counted (beam cast against each item's exact box, no physics query; `sensors/`, pure Python). Zone sensors report the items inside a rectangle. Sensors are layout machines of kind `sensor` (`layout.machines.photo_eye`, `zone`).
  - Replay: a 120 s singulation run recorded, reloaded and replayed on a fresh world with the same seed gives the same sink counts (16 and 6), the same items in flight, and 0.0 m drift in every item's final position (bit-exact).
  - Recording format: Zarr v3 (`record/`, the `record` extra). Each array is its own chunked files, so a crashed run leaves finished arrays readable and workers never share a file handle; HDF5 keeps one file that a crash can corrupt; Parquet suits tables, not per-machine tensors.
  - Metrics (`metrics/`, pure Python, from `PlantState`): throughput per sink, items in transit, dwell time, and working / blocked / starved time per machine (status rules are a registry per kind). The runtime gained recorder hooks and the event bus (`ctx.events`).

### Phase 7. Fault hooks
- `faults/`: reduced joint position limits (lock = zero width), reduced joint velocity, worn suction cup, failed suction cup, belt slowdown and stop, diverter stuck. Scheduled, random at a faulted share of time (seeded), or event-triggered. Repair times and fail modes come in Phase 7b; until then a fault lasts until it is cleared. Per-controller visibility. Faults are recorded.
- **Accept:** a locked joint holds its angle within 0.01 rad while the controller commands motion. A slowed belt measures the set speed within 5%. A stuck diverter routes 50 of 50 boxes to one exit. Running with faults hidden from a controller gives it the same observation keys as without faults.
- **Status (2026-12-10): passes.** Results: `scripts/accept/phase7.py` (about 45 s), `tests/sim/test_phase7.py`, `tests/unit/test_faults.py`.
  - A locked joint holds within 0.0034 rad while the controller swings every joint (the free joint still moves 0.6 rad); a belt slowed to half measures 0.250 m/s; a stuck diverter sends 50 of 50 boxes to its stuck exit under a round-robin controller; a controller with faults hidden sees the same observation keys before and during faults, and one with `sees_faults=True` gets a `faults` key.
  - `faults/` (pure Python): fault models map params to effects (`FAULT_MODELS` registry: joint position limit, joint lock, joint velocity limit, worn and failed suction, belt slow and stop, diverter stuck); schedules `At`, `Random` (seeded faulted share of time) and `OnEvent`; `FaultInjector` runs in the runtime (`Runtime.add_faults`), merges the effects per machine and sends them to `plant.set_faults`. Repair times (fixed or seeded distributions) and fail modes (`active`, `freeze`) are in already, so faults also end on their own; every start, lockout and repair goes on `ctx.events` and into recorded episodes. Privileged state carries active faults.
  - `SimPlant.set_faults` applies effects per kind (`FAULT_EFFECTS` registry): robots clip targets and IK to fault limits and scale joint velocity limits; suction success is scaled; belts and diverters scale their commanded speed; a locked-out machine ignores commands.

### Phase 7b. Plant fault handling
Build items 1 to 5 of "Plant fault handling" in `CLAUDE.md`: repair and fail modes, buffers, spare machines, central replanning, and the `plant_convention` preset. Needs the runtime (Phase 5), sensors (Phase 6), and faults (Phase 7). Nothing may assume package singulation; everything works on any layout graph.
- **Accept:**
  - Repair: a frozen robot is locked out (no motion under commanded actions) and restored within one control period of its `repair_time`. An `active` fault keeps the machine working under its limits for the same period.
  - Buffer: with the downstream machine stopped for 30 s, a 6-zone buffer fills to 6 items with no two items in contact, blocks its upstream machine once full, and releases in FIFO order on restart with no items lost. Blocking and starving times are recorded.
  - Spare: after a covered robot faults, the spare starts working within `switchover_time` plus one control period, and throughput recovers to at least 90% of fault-free within 60 s. The spare's controller is never called while it is on standby, and it returns to standby on repair.
  - Central replanning:
    - a unit test (no GPU) checks the flow solver and the conversion from flows to setpoints on a hand-built graph with a known maximum flow;
    - with no faults, the replanner's diverter splits equal the fault-free maximum-flow splits;
    - after a robot fault, every affected setpoint changes within `detection_delay_s` plus one replanning period, and with `degraded_capacity="remove"` the faulted cell receives no items until repair.
  - Preset: `plant_convention` on `branched(8)` runs for 10 simulated minutes with random faults and repairs, and every part can be switched off without code changes. (A phase-acceptance script under `scripts/accept/`; `tests/sim` keeps a short version.)
  - Determinism: the same seed gives the same fault, repair, switchover, and setpoint sequence.
- **Status (2026-12-10): passes.** Results: `scripts/accept/phase7b.py` (full about 80 min, most of it the 10-minute `branched(8)` preset at 0.17x real time), `tests/sim/test_phase7b.py` (quick, about 8 min), `tests/unit/test_plant_handling.py`, `tests/unit/test_accumulation.py`.
  - Repair: a frozen robot is locked out (0.0 rad of motion once stopped; it coasts 0.056 rad while stopping from a swing) and restored 0.017 s after its repair time; an `active` joint-velocity fault keeps the arm moving at the scaled limit.
  - Buffer: downstream stopped 30 s, a 6-zone buffer holds 6 boxes with at least 0.335 m between them, stops its feeder (blocked 22% of the time), and releases all 14 in FIFO order with none lost.
  - Spare: a covered robot freezes at 40 s; the hot spare (5 s) is first called at 45.02 s, makes 25 picks, and throughput 60 to 180 s after the fault is 90.5% of fault-free (9.5 against 10.5 items/min); it is never called on standby and returns to standby after repair (handback waits until it holds nothing). The margin over 90% is small.
  - Central replanning: fault-free splits equal the maximum-flow splits; after a robot fault every affected setpoint changes at 32.0 s (deadline 37.0 s: fault at 30, detection 2, period 5) and the removed cell receives no new items until repair. Unit tests check max flow on a hand-built layout (0.5 items/s from two 0.25 items/s robots) and the `remove` and `estimate` capacities.
  - Preset: `plant_convention` on `branched(8)` with spares ran 10 simulated minutes with random robot and belt faults: 131 faults, 125 repairs, 14 switchovers, 25.9 items/min delivered, 113 of 418 items lost (not yet broken down; dropped by failed suction cups is the likely cause). Buffers, spares, replanning and the fail mode each switch off by argument; each ablation ran 60 s without error, but no item reaches a sink of `branched(8)` within 60 s, so they show nothing about throughput yet (comparing them needs runs of several minutes).
  - Determinism: two runs with the same seed give the same 33 fault, lockout, repair, switchover and handback events and the same setpoint history.
  - Built: `control/supervisors/` (`CentralReplanner`, `SpareSwitchover`), `Runtime.attach_supervisor` (period, detection delay, standby spares, `switch_in` / `switch_out`), `control/flow.max_flow` (NetworkX max flow or max-flow-min-cost), `control/accumulation.py` (`ZeroPressureAccumulation`, which also gates the belts feeding a buffer), followers (`BeltSpeedFollower`, `SplitFollower`, `LocalPickPlace`), buffers in the sim (`sim/machines/buffers.py`: a belt, photo eye and zone sensor per zone), `layout.generators.insert_buffers`, `pick_cell(spares=...)`, `baselines.plant_convention`. Supervisor plans are recorded in episodes.
  - Found and fixed: a sink counted any item anywhere past its entry plane, which in rotated cells crossed other belts; sinks now count only items within 0.6 m past the plane.

### Phase 8 (optional). Adapters and scale
- Gymnasium single-agent and PettingZoo parallel multi-agent wrappers around `Runtime`.
- An Isaac Lab adapter only if GPU-parallel training is needed; check first whether Isaac Lab's own `Conveyor` controller or Isaac Sim's conveyor behaves under Isaac Lab cloning.
- Batch data generation CLI: `gen --layouts examples/*.yaml --seeds 0:100 --workers 4 --out data/`.
- **Accept:** a PettingZoo API test passes; the batch CLI produces 100 episodes with one layout spec and manifest each.
- **Status (2026-12-10): passes.** Results: `scripts/accept/phase8.py` (full about 9 min), `tests/sim/test_phase8.py` (quick, about 1 min), `tests/unit/test_envs.py`.
  - PettingZoo: `envs.CellsParallelEnv` passes `parallel_api_test` on the simulator with two robots, a diverter and a belt as agents (robot observation 49 values: joints, tool pose, gripper, holding, the 4 nearest items). `envs.CellsEnv` (one Gymnasium agent, `Dict` spaces) passes `gymnasium.utils.env_checker.check_env`. Spaces come from a per-kind codec registry (`envs.spaces.CODECS`); every reset builds a fresh world through `sim.plant.runtime_factory`.
  - Batch: `scripts/gen.py --layouts line_3.yaml branched_4.yaml --seeds 0:50 --workers 4 --seconds 10` wrote 100 episodes in 487 s, each `<layout>/seed_<k>/` with `layout.yaml`, `episode.zarr` and `manifest.json` (seed, controller, git SHA, package versions, exact command, sink counts and metrics), plus one row each in `episodes.jsonl`. Episodes with a manifest are skipped on a rerun.
  - Found: Kit processes sharing the GPU with another running Kit app slow down badly (a 5 s episode took 417 s next to an open app against 9 s alone), so the acceptance runs the batch before it launches its own app. `Metrics.sample(plant)` now reads plant state only when a sample is due.
  - Not built: the Isaac Lab adapter (optional; nothing needs it yet).

### Phase 9. Demo, docs and v0.1 release
- The singulation demo: `python examples/singulation/run.py --cells 4` builds a branched layout of two-arm cells, dumps piles, and runs the central controller with a GUI or headless, recording a video. Robots visibly pick each package out of the pile and place it alone on the output belt; a mid-run fault (slowed belt, then a worn suction cup) shows the planner shifting work to neighbors.
- README with a 20-line quick start, a page per interface, an example per robot, and the demo GIF.
- **Accept:** a fresh clone, install, and quick start works headless in the Isaac Sim 6.2 container.

## Headless and CI

- Two test tiers. `tests/unit` runs on GitHub Actions on every push with no GPU and no Isaac Sim. `tests/sim` is marked `@pytest.mark.isaac` and runs on a GPU machine (a self-hosted runner, or by hand) inside the NVIDIA Isaac Sim 6.2 container or the pip install.
- Every script takes `--headless` and defaults to headless when no display is present.
- Cache assets locally (point the asset root at a local mirror) so CI does not download on each run.
- Fixed `dt`, seeded generators, and a determinism test (same seed, same item counts) in `tests/sim`.
- The whole `tests/sim` tier finishes in a few minutes. Long acceptance runs (5 simulated minutes, 50-box counts on large layouts) are phase-acceptance scripts under `scripts/accept/`, run once when a phase closes, not on every test run; `tests/sim` keeps short versions of the same checks.

## Licensing

- Repository code: Apache-2.0, matching Isaac Sim's open-source code.
- Isaac Sim's Kit runtime and NVIDIA assets (robots, conveyor pieces) are under NVIDIA's Isaac Sim Additional Software and Materials License. The repo references them by path and never commits or redistributes them. The README states that users install Isaac Sim themselves and accept NVIDIA's EULA.

## Decisions

1. Repository: `isaac-cells` (package `isaac_cells`), public, under GitHub user `ggb367`.

## Open questions


2. Which robots ship in the registry first? UR10e and Franka are planned; SO-101 would come in through URDF.
3. Diverter physics: switchable split belts, a pusher paddle, or both?
4. Recording format: Zarr, HDF5, or Parquet?
5. GPU-parallel training (the Isaac Lab adapter), or many headless processes for data generation?
6. Which machine runs `tests/sim`: a workstation, a lab server, or a cloud GPU?
7. Item mix and size ranges: are there real proportions of boxes, flat packs, and poly bags, with size and weight ranges, from a site, or should the defaults stay generic?
8. Plant parameters: are there real values for repair times, switchover times, buffer sizes, and replanning periods from a site, or should the defaults be generic and swept?

## Sources

- [Isaac Sim 6.2 GA announcement](https://forums.developer.nvidia.com/t/isaac-sim-6-2-general-availability/386512)
- [Isaac Sim 6.2 Python install](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html)
- [Conveyor Belt Utility (6.2)](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/asset_utilities/ext_isaacsim_asset_gen_conveyor.html) and its [Python API](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/py/source/extensions/isaacsim.asset.gen.conveyor/docs/index.html)
- [IsaacConveyor node inputs](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/py/source/extensions/isaacsim.asset.gen.conveyor/docs/ogn/OgnIsaacConveyor.html) (4.5 page; recheck against 6.2)
- [Manipulator robot assets (6.2)](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_robots_manipulator.html) and [robot asset path migration](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/migration_guides/isaac_sim_6_0/robot_asset_path_migration.html)
- [Isaac Sim cloner (6.2)](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/py/source/extensions/isaacsim.core.cloner/docs/index.html)
- [Isaac Sim license FAQ](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/license-faq.html)
- [Isaac Lab release notes](https://docs.nvidia.com/isaaclab/references/release-notes), [Isaac Lab conveyors](https://isaac-sim.github.io/IsaacLab/main/source/how-to/conveyors.html), and the [forum report on surface-velocity belts under Isaac Lab cloning](https://forums.developer.nvidia.com/t/isaac-lab-collision-fails-on-conveyor-surface-velocity-in-interactivescenecfg-teleoperation-task/359980)
- [Omniverse downloadable content packs](https://docs.omniverse.nvidia.com/usd/latest/usd_content_samples/downloadable_packs.html)
- [Isaac Sim 6.2 static assets tutorial](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/asset_utilities/tutorial_static_assets.html)
- [Isaac Lab 3.0: importing a new asset](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/import_new_asset.html)
- [Objaverse dataset card](https://huggingface.co/datasets/allenai/objaverse/blob/main/README.md)
- [Zenodo record 8032203](https://zenodo.org/record/8032203)
- [Forum: deformables do not collide with surface-velocity belts](https://forums.developer.nvidia.com/t/deformable-meshes-dont-collide-with-kinematics-objects-with-surface-velocity/334693)
