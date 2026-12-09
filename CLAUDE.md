# CLAUDE.md: procedural conveyor-cell layouts in Isaac Sim

Standing instructions for Claude Code in this repository. The phased plan is in `docs/BUILD_PLAN.md`; read it before starting a phase.

## What this repository is

A lightweight, public Python library (`isaac_cells`) that builds robot work cells and multi-cell conveyor layouts procedurally in NVIDIA Isaac Sim, runs them headless or with a GUI, and lets users attach their own controllers (motion planners, scripted logic, learned policies such as diffusion policies or multi-agent graph policies) to any machine through one small interface. Its main use is generating data: rollouts, logs, and labeled episodes from many layouts.

It is general. It must not import, mention, or depend on any other repository of the author's. Package singulation (robots picking each package out of a pile and placing it alone on a belt, diverters routing packages into cells; optionally a labeling robot after each cell) is the motivating example and ships as an example, not as the core. The library ships a standard central controller so a fresh install can run the full demo: items arrive in piles, buffers accumulate them, diverters route them to two-arm cells, and robots pick each one and place it singulated on an output belt.

## Platform decision: Isaac Sim core, optional Isaac Lab adapter

Build the core on **Isaac Sim's standalone Python workflow**, not on Isaac Lab. Reasons:

1. **Weight.** The core needs a stage, PhysX, articulations, conveyors, and a step loop. Isaac Lab adds a manager-based task framework, its own config system, and an API that is still changing (3.0 switches quaternions to XYZW and returns `wp.array` from `.data`). None of that is needed to build a layout or run a controller.
2. **The conveyors the project wants are Isaac Sim's.** The Conveyor Belt Utility (`isaacsim.asset.gen.conveyor`) and its track assets under `Isaac/Props/Conveyors` are Isaac Sim features. Isaac Lab has its own `Conveyor` controller, documented for the Newton backend, and there is an open forum report of objects falling through surface-velocity belts when a scene is cloned through Isaac Lab's `InteractiveSceneCfg`.
3. **Controllers stay framework-free.** A controller written against this library's interface runs the same whether it is a motion planner, a PyTorch policy, or an RL agent. An Isaac Lab or Gymnasium/PettingZoo adapter can wrap the runtime later without changing the core.
4. **Parallel data generation is still possible** in Isaac Sim through `isaacsim.core.cloner` (several layout copies in one stage) and through many headless processes. Massive GPU-parallel RL (thousands of environments) is the case Isaac Lab is built for; that is the optional adapter in Phase 8, not the core.

## Pinned stack (verify at Phase 0, then pin)

- Isaac Sim **6.2.0** (GA Oct 22, 2026), pip install, **Python 3.12**, Linux x86_64, GLIBC 2.35+:
  `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`
  `pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com`
- Set `OMNI_KIT_ACCEPT_EULA=YES` in the environment before importing `isaacsim`.
- Physics: PhysX (the default). Conveyors use `PhysxSurfaceVelocityAPI`; do not assume Newton support.
- Isaac Lab (optional adapter only): 3.0, which Isaac Sim 6.2 lists as supported.

## Rules for working in this repo

- **Never guess an Isaac Sim API.** The API moves between releases (`omni.isaac.*` became `isaacsim.*`; `isaacsim.core.api` is being replaced by `isaacsim.core.experimental`; robot asset paths moved for 6.0). Before using a call, find it in the installed package (`python -c "import isaacsim, os; print(os.path.dirname(isaacsim.__file__))"`, then grep the extension sources) or in the 6.2 docs. Record each verified call in `docs/isaac_api_notes.md` with the doc link. Read `docs/isaac_lessons.md` (known Isaac Sim pitfalls) before each sim phase.
- **All Isaac Sim imports live in `src/isaac_cells/sim/`.** Nothing in `items/`, `layout/`, `control/`, `faults/` or `record/` imports `isaacsim`, `omni`, or `pxr`. Those modules must import and unit-test on a machine with no GPU (enforced by `tests/unit/test_import_boundary.py`).
- **`SimulationApp` is created once, before any other Isaac import**, in `sim/app.py`. Expose `launch(headless: bool, **kit_args)`. `sim/__init__.py` and `sim/app.py` import without Isaac Sim; every other `sim/` module imports it at the top and is imported only after `launch()`.
- **Do not commit NVIDIA assets.** Reference robots and conveyor pieces by path relative to the asset root (`get_assets_root_path()` or a user-configured local mirror). User-supplied robots come in as URDF/MJCF/USD paths.
- **Deterministic by default:** fixed physics `dt`, seeded random generators passed explicitly, stable prim paths (`/World/Layout/<machine_id>`).
- **One term per concept.** Use the glossary below in code, docs, and messages. Do not introduce synonyms.
- **Keep the core general.** Nothing outside `examples/` may assume package singulation; every feature (buffers, spares, supervisors, faults, metrics) must work on any layout graph.
- **Phases end at their acceptance tests.** At the end of each phase, stop, run the tests, and report what passed, what failed, and any API that differed from the docs.
- **Tests stay fast:** `tests/unit` in seconds; the whole `tests/sim` tier in a few minutes. Launch Kit once per test module (one subprocess), keep simulated durations to what the check needs, and run only the tests for code you changed.
- Type hints everywhere, `ruff` and `pyright` clean, docstrings on public API, `pytest` for tests.

## Glossary

- **Layout:** the full arrangement of machines and connections. A layout is a directed graph.
- **Cell:** a reusable group of machines (for example, one belt, one robot, one output belt) placed as a unit.
- **Machine:** anything a controller can command: a robot, a conveyor, a buffer, a diverter. Each has a unique `machine_id` and a `kind`.
- **Port:** a named entry or exit on a machine, with a pose. Connections join an exit port to an entry port.
- **Buffer:** an accumulation conveyor split into zones, each its own belt drive with a photo eye at its end. Items queue one per zone without touching (zero-pressure accumulation). Its capacity is its zone count; a full buffer blocks the machine feeding it.
- **Blocking / starving:** time a machine cannot release an item because the next machine is full / cannot work because nothing reaches it. Recorded for every machine.
- **Central controller:** the library's standard controller, a planner attached to every machine with privileged state. Each tick it solves a minimum-cost flow of items through the whole layout over the time items take to cross it, then turns the flow into robot pick assignments, belt and buffer speeds, and diverter routes; a scripted pick-and-place layer executes the robot assignments. It generates demonstrations and drives the demo. It sees faults at once and is a reference, not how a plant runs.
- **Supervisor:** plant-level code above the controllers. It reads privileged plant state and events, and writes setpoints; it never commands actuators.
- **Setpoint:** a target a supervisor gives one machine (a diverter split ratio, a belt speed, a robot assignment). It appears in that machine's observation under `setpoint`; the machine's controller (a follower) decides how to meet it.
- **Central replanner:** the default supervisor, modelling how plants replan today: periodically, and after a detection delay on a fault or repair, it solves a maximum flow over machine capacities and issues setpoints. The central controller and the central replanner share one flow solver (`control/flow.py`).
- **Spare:** a machine on standby (`standby=True`) that can take over the machines in its `covers` list after a switchover time.
- **Repair:** the end of a fault after its `repair_time`, which models the wait for a maintenance worker. Until then the machine follows its fault's `fail_mode`: `freeze` (locked out) or `active` (keeps working under the fault's limits).
- **Item:** a moving object carried by the layout (a box, a parcel). Items are not machines.
- **Source / Sink:** spawn items into the layout (piles dumped onto a belt, or a stream) / remove and count them. In the layout graph a source counts as a diverter: it decides how much to admit.
- **Sensor:** a read-only device (for example, a photo eye: a beam that reports when an item breaks it).
- **Controller:** user code that maps observations to actions for one or more machines.
- **Fault:** a change to what a machine can physically do (reduced joint position or velocity limits, a worn or failed suction cup, a slower belt, a stuck diverter), applied by the library below the controller. A fault lasts until repair.
- **Layout graph:** machines as nodes; a directed edge wherever items pass from one machine to the next, and an undirected edge between two robots whose pick areas overlap.

## Repository layout

```
isaac-cells/
  CLAUDE.md
  LICENSE                     # Apache-2.0
  pyproject.toml              # extras: [sim] (isaacsim), [lab], [dev]
  docs/BUILD_PLAN.md  docs/isaac_api_notes.md  docs/*.md
  src/isaac_cells/
    items/                    # pure Python: ItemSpec, seeded samplers per kind, item mix
    layout/                   # pure Python, no Isaac imports
      spec.py                 # dataclasses: LayoutSpec, MachineSpec, ConnectionSpec, CellTemplate
      io.py                   # YAML/JSON load and save, schema version
      generators.py           # line(n), branched(n_cells, ...), grid(...), from seeds
      validate.py             # overlap, dangling ports, graph checks
      graph.py                # export to networkx / edge lists / adjacency
    registry.py               # robot, conveyor-piece, item, controller registries
    robots/                   # pure Python: RobotSpec, ROBOTS registry (+ YAML loading), IK backends
    spatial.py                # 3D transforms; quaternions are (w, x, y, z) everywhere
    sim/                      # the only place that imports Isaac Sim
      app.py  stage.py  builder.py  clone.py
      machines/               # conveyors.py  buffers.py  diverters.py  robots.py  grippers.py
      items/                  # pool.py (fixed pool, never delete rigid prims)  source.py  sink.py
                              # shapes/ box.py  flat_pack.py  poly_bag.py   mesh.py (external meshes)
      sensors/                # photo_eye.py  zone.py
    control/                  # pure Python
      interface.py            # Controller and Supervisor protocols, specs, ControlContext, Event
      events.py               # event bus (ctx.events): fault, repair, lockout, switchover
      flow.py                 # flow solver shared by the central controller and the central replanner
      runtime.py              # Runtime: binds controllers to machines, steps the loop
      central/                # the standard central controller: item assignment, belt indexing, routing
      followers/              # default setpoint followers: diverter split, belt speed, robot assignment
      accumulation.py         # ZeroPressureAccumulation, the default buffer controller
      supervisors/            # central_replanner.py  spare_switchover.py
      examples/               # constant-speed belt, round-robin diverter, random actions
    faults/                   # pure Python fault models, schedules, repair times and fail modes
    baselines/                # plant_convention(): buffers + spares + replanning + repair as one preset
    metrics/                  # throughput, blocking and starving, utilization, spare idle time
    record/                   # episode recorder (obs, actions, faults, events) to Zarr/HDF5/Parquet
  assets/manifest.yaml        # external meshes: source URL, author, license (CC0 / CC BY only); meshes go in assets/cache/, never in git
  scripts/                    # check_env.py  import_mesh.py  download_assets.py  accept/ (long phase-acceptance runs)
  examples/                   # yaml layouts + scripts, including a singulation demo
  tests/unit/  tests/sim/     # tests/sim marked @pytest.mark.isaac
```

## The two interfaces that matter

### Layout spec (declarative and programmatic, same objects)

```python
@dataclass
class MachineSpec:
    machine_id: str
    kind: str                  # registered in layout.kinds.KINDS: robot, conveyor, buffer, diverter, source, sink, sensor
    asset: str                 # registry key, e.g. "ur20" or "conveyor/straight"
    pose: Pose                 # x, y, z, yaw in the layout frame
    params: dict[str, Any]     # kind-specific: speed limits, reach, payload, belt width
    ports: list[PortSpec] = field(default_factory=list)   # pose in the machine frame; yaw = flow direction
    footprint: Footprint | None = None                    # floor rectangle, for overlap checks
    cell: str | None = None
    standby: bool = False      # a spare: no actions, controller not called, until switched in
    covers: list[str] = field(default_factory=list)   # machine ids this spare can replace

@dataclass(frozen=True)
class ConnectionSpec:          # items pass from_machine -> to_machine
    from_machine: str
    to_machine: str
    exit_port: str | None = None    # both ports set: through ports (poses must meet)
    entry_port: str | None = None   # both None: by reach (a robot picks from or places onto a machine)

@dataclass
class LayoutSpec:
    machines: list[MachineSpec]
    connections: list[ConnectionSpec]
    metadata: dict[str, Any]   # generator, args, seed, per-cell parameters, library version
    schema_version: str = SCHEMA_VERSION
```

A YAML file and a Python call produce the same `LayoutSpec`. Generators compose `CellTemplate`s into layouts, for example `branched(8, cell=pick_cell(robot="ur10e"), seed=0)`. `layout.graph()` returns the machine graph so graph-based policies can read the topology without touching USD.

### Controller interface

```python
class Controller(Protocol):
    def spec(self) -> ControllerSpec: ...          # which machines it controls, its control period
    def reset(self, ctx: ControlContext) -> None: ...
    def act(self, obs: dict[str, Observation], ctx: ControlContext) -> dict[str, Action]: ...

runtime = Runtime(world)                          # world = built layout in Isaac Sim
runtime.attach(MyPlanner(), machines=["robot_3"])
runtime.attach(GraphPolicy(ckpt), machines=world.select(kind="robot"))   # one controller, many machines
runtime.attach(ConstantSpeed(0.6), machines=world.select(kind="conveyor"))
runtime.run(seconds=120, recorder=EpisodeRecorder("out/ep_000"))
```

- Every machine kind publishes an `observation_spec` and an `action_spec` (names, shapes, units, bounds) as plain dataclasses, so a learned model can be sized from them.
- Robot actions: `joint_position`, `joint_velocity`, `ee_pose` (through an IK backend the user can swap), and `gripper` (open/close). Conveyor actions: `speed` (m/s), `enabled`. Buffer actions: `zone_speed` (one per zone, m/s). Diverter actions: `route` (exit port name).
- Observations are local by default (own joint state, own belt speed, items in own zone). `ctx.neighbors(machine_id, hops=k)` and `ctx.graph` give access to neighbors; privileged state (all item poses, active faults) is opt-in through `ControllerSpec(privileged=True)`, so the same layout can produce local-only and privileged datasets.
- Controllers run at their own period (a planner at 10 Hz, a belt at 2 Hz) on top of a fixed physics step. A controller that needs time to plan can return `None`, and the runtime holds the last action.
- Controllers are plain Python objects. They may use PyTorch, a planner library, or ROS; the runtime never imports them.

## Items: boxes, flat packs, poly bags

- Items are generated procedurally from an `ItemSpec`, not loaded from a fixed asset pack. Each item samples size, mass, and friction from a seeded distribution, and the sampled values are recorded.
  ```python
  @dataclass
  class ItemSpec:
      kind: Literal["box", "flat_pack", "poly_bag"]
      size_m: tuple[float, float, float]
      mass_kg: float
      friction: tuple[float, float]           # static, dynamic
      fidelity: Literal["rigid", "jointed", "deformable"] = "rigid"
      mesh: str | None = None                 # optional USD/OBJ/FBX/glTF/STL override
      material: str | None = None             # cardboard, kraft, polyethylene
  ```
- Box: a rigid cuboid with optional bevelled edges and a cardboard material. Defaults: 0.15 to 0.60 m per side, 0.2 to 15 kg.
- Flat pack (a flat mailer or padded envelope): a thin rigid cuboid, 0.5 to 3 cm thick, with low mass and higher friction. The `jointed` variant chains 2 to 4 thin plates with stiff revolute joints so the pack can sag over a belt edge or a gap.
- Poly bag: by default a rigid, seeded, lumpy convex hull (a superellipsoid or pillow shape with randomized bulges), with high friction and low restitution. The `jointed` variant is a small grid of rigid cells linked by compliant 6-DOF joints. `deformable` uses a PhysX volume or surface deformable and is for visuals and grasp studies only.
- Do not rely on deformables on conveyors. NVIDIA staff said on the forum that PhysX does not support contact between deformable bodies and surface-velocity belts (Isaac Sim 4.5), so deformables sink through moving belts: https://forums.developer.nvidia.com/t/deformable-meshes-dont-collide-with-kinematics-objects-with-surface-velocity/334693. Items on belts default to `rigid` or `jointed`.
- External meshes are optional, through the `mesh` field. The library must add colliders, mass, and rigid-body APIs to every external mesh, because NVIDIA's warehouse props and most downloaded models are visual only.
- Mesh import tool, `scripts/import_mesh.py`:
  - takes OBJ, FBX, glTF/GLB, or STL and converts it to USD through Kit's asset converter (the converter that Isaac Lab's `convert_mesh.py` wraps; verify the extension name in the installed 6.2 package);
  - rescales to metres and recentres;
  - scales to a requested `size_m`, so one mesh can stand in for many sizes;
  - adds a convex-hull collider (convex decomposition as an option), mass, and rigid-body APIs;
  - writes an entry to `assets/manifest.yaml` with the source URL, author, and license.
- Licensing: the public repo ships only `scripts/download_assets.py` and `assets/manifest.yaml`, never the meshes. `assets/cache/` is git-ignored. The default manifest lists only CC0 and CC BY sources, and the manifest records attribution for CC BY. Non-commercial (CC BY-NC) and marketplace "royalty free" models may be used locally but must never be added to the default manifest.
- A mesh changes how an item looks, not how it moves. Its collider is a convex hull or a few convex pieces, so a poly bag built from a mesh still behaves as the rigid or jointed bag above.
- Starting manifest entries (verify each license on its page before adding it):
  - Poly Haven "Cardboard Box 01", CC0, glTF/USD: https://polyhaven.com/a/cardboard_box_01
  - Sketchfab "Envelope" by DrewA, CC BY 4.0: https://sketchfab.com/3d-models/envelope-196ab6a55cbd4b999beccbce3c7b92a0. Sketchfab downloads need an account; if the script cannot fetch it, document it as a manual download.

## Fault hooks

Faults sit between the controller's action and the actuator, so controllers cannot tell a fault apart from physics unless the observation exposes it. Built-in fault models: reduced joint position or velocity limits (a lock is the zero-width case), worn suction cup (grasp succeeds with reduced probability), failed suction cup; conveyor stopped or slowed; buffer zone blocked; diverter stuck on one exit. Faults are scheduled (`at=t`), random (a faulted share of time, seeded), or triggered by an event, and each has a `repair_time` and a `fail_mode` (see "Plant fault handling"). Whether a controller sees a fault is a per-controller setting. Users can register new fault models.

## Plant fault handling: buffers, spares, central replanning, repair

Plants absorb faults in four ways. Each one is either a layout feature or a plug-in, attached through the same interfaces as everything else, so it can be switched on or off per experiment and combined with any controller. The aim is to compare any controller against the plant as it actually runs, not against a stopped robot. Built in Phase 7b.

### 1. Repair and fail modes (an extension of the fault hooks)
- Every fault gets a `repair_time` (fixed, or sampled from a seeded distribution such as lognormal). When it elapses, the machine is restored. This models the wait for a maintenance worker.
- Every fault gets a `fail_mode`:
  - `freeze`: the machine stops and is locked out until repair (the usual plant practice);
  - `active`: the machine keeps working under the fault's limits.
  Fault models from Phase 7 stay as they are; `fail_mode` decides what the machine does until repair.
- Fault, repair, and lockout events go on an event bus (`ctx.events`) that supervisors and recorders can read.

### 2. Buffers (layout feature)
- Machine kind `buffer`: an accumulation conveyor split into zones. Each zone is its own belt drive with a photo eye at its end. `params`: `n_zones`, `zone_length_m`, `speed`, `release` (`fifo`).
- Default controller `ZeroPressureAccumulation`: a zone runs when its downstream zone is clear and stops when its photo eye is blocked and the next zone is occupied, so items queue without touching. It is an ordinary controller and can be replaced.
- A buffer's capacity is its number of zones. When it is full, it blocks its upstream machine, and the runtime records blocking and starving time for every machine.
- Generator option: `insert_buffers(layout, where="between_cells" | list_of_edges, n_zones=k)` returns a new `LayoutSpec`, so buffer size is a swept parameter.

### 3. Spare machines (layout feature + supervisor)
- `MachineSpec` has `standby: bool = False` and `covers: list[str] = []` (the machine ids this spare can replace). A spare robot is placed so that it reaches the covered machine's pick and place zones; a spare lane or cell is joined to the layout graph by a diverter. Validation checks reach and connectivity.
- A spare receives no actions and its controller is not called while it is on standby.
- `SpareSwitchover` supervisor: on a fault event for a covered machine, after `switchover_time` (seeded), it activates the spare and binds the covered machine's controller to the spare (or a controller the user names). On repair, it hands back and returns the spare to standby. Options: `hot` (spare powered and homed, short switchover) or `cold` (longer switchover).
- Metrics: spare idle time and spare utilization, so the hardware cost of spares can be reported.

### 4. Central replanning (supervisor)
- Interface, beside `Controller`:
  ```python
  class Supervisor(Protocol):
      def spec(self) -> SupervisorSpec: ...    # replanning period, detection delay, machines it may command
      def reset(self, ctx: ControlContext) -> None: ...
      def on_event(self, event: Event, ctx: ControlContext) -> None: ...
      def plan(self, state: PlantState, ctx: ControlContext) -> dict[str, Setpoint]: ...
  runtime.attach_supervisor(CentralReplanner(solver="maxflow"), period_s=5.0, detection_delay_s=2.0)
  ```
- Supervisors always see privileged state (`PlantState`: every machine's status, capacity, and fault; item counts per machine and edge; the layout graph). Faults reach them only after `detection_delay_s`.
- Setpoints are written to `ctx.setpoints[machine_id]` and appear in that machine's observation under `setpoint`. Lower-level controllers decide how to follow them. Default followers: a diverter follows a split ratio, a belt follows a speed, and a robot follows an assignment (which items or zone it serves).
- `CentralReplanner` (default supervisor): on each replanning period, or on a fault or repair event, it builds a flow network from the layout graph with each machine's capacity as its node capacity, solves for the maximum throughput (NetworkX max flow; min-cost flow as an option, with OR-Tools as an optional extra), and turns the flows into diverter splits, belt speeds, and robot assignments.
  - `degraded_capacity="remove"` (the default, as plants replan without the faulted machine): a faulted machine gets capacity zero until repair.
  - `degraded_capacity="estimate"`: a faulted machine gets a user-supplied estimate of its remaining capacity, so a replanner that knows the degraded capacity is also available as a reference.
- Machine capacities come from the registry (nominal rates per machine kind) and can be overridden in the layout spec.
- Supervisor plans and setpoints are recorded in episodes, so a learned policy can be trained or distilled from them.

### 5. The plant convention as one preset
`baselines.plant_convention(layout, buffers=..., spares=..., replanning=..., fail_mode="freeze")` returns the modified layout, the supervisors, and the default controllers, so an experiment compares a user's controllers against the plant as it runs with one call. Each of the four parts can be switched off for ablations.

## Open items Claude Code must report on, not decide silently

- How diverters are built: **decided (Phase 2)**: switchable split belts. The junction is one kinematic surface; each exit has its own surface motion and `route` selects which runs, after `switch_time`. 50 items alternate 25/25 with none lost.
- OmniGraph vs direct surface velocity: **decided (Phase 2)**: `BeltDrive` writes `PhysxSurfaceVelocityAPI` directly (default). The `IsaacConveyor` node does not tick under raw physics stepping (`SimulationManager.step`), which headless data generation uses; it is kept as the `omnigraph` drive for `step_mode="app"` (GUI) runs.
- Any robot in the registry whose asset path or articulation differs from the 6.2 docs.
