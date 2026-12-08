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
- **All Isaac Sim imports live in `src/isaac_cells/sim/`.** Nothing in `layout/`, `control/`, `faults/` or `record/` imports `isaacsim`, `omni`, or `pxr`. Those modules must import and unit-test on a machine with no GPU (enforced by `tests/unit/test_import_boundary.py`).
- **`SimulationApp` is created once, before any other Isaac import**, in `sim/app.py`. Expose `launch(headless: bool, **kit_args)`.
- **Do not commit NVIDIA assets.** Reference robots and conveyor pieces by path relative to the asset root (`get_assets_root_path()` or a user-configured local mirror). User-supplied robots come in as URDF/MJCF/USD paths.
- **Deterministic by default:** fixed physics `dt`, seeded random generators passed explicitly, stable prim paths (`/World/Layout/<machine_id>`).
- **One term per concept.** Use the glossary below in code, docs, and messages. Do not introduce synonyms.
- **Phases end at their acceptance tests.** At the end of each phase, stop, run the tests, and report what passed, what failed, and any API that differed from the docs.
- **Tests stay fast:** `tests/unit` in seconds; the whole `tests/sim` tier in a few minutes. Launch Kit once per test module (one subprocess), keep simulated durations to what the check needs, and run only the tests for code you changed.
- Type hints everywhere, `ruff` and `pyright` clean, docstrings on public API, `pytest` for tests.

## Glossary

- **Layout:** the full arrangement of machines and connections. A layout is a directed graph.
- **Cell:** a reusable group of machines (for example, one belt, one robot, one output belt) placed as a unit.
- **Machine:** anything a controller can command: a robot, a conveyor, a buffer, a diverter. Each has a unique `machine_id` and a `kind`.
- **Port:** a named entry or exit on a machine, with a pose. Connections join an exit port to an entry port.
- **Buffer:** a conveyor split into zones that accumulates items: each zone holds at most one item and advances only when the zone ahead is free (zero-pressure accumulation). Its capacity is its zone count. A full buffer blocks the machine feeding it, so a stopped machine backs up the line upstream.
- **Central controller:** the library's standard controller, a planner attached to every machine with privileged state. Each tick it solves a minimum-cost flow of items through the whole layout over the time items take to cross it, then turns the flow into robot pick assignments, belt and buffer speeds, and diverter routes; a scripted pick-and-place layer executes the robot assignments. It generates demonstrations and drives the demo.
- **Item:** a moving object carried by the layout (a box, a parcel). Items are not machines.
- **Source / Sink:** spawn items into the layout (piles dumped onto a belt, or a stream) / remove and count them. In the layout graph a source counts as a diverter: it decides how much to admit.
- **Sensor:** a read-only device (for example, a photo eye: a beam that reports when an item breaks it).
- **Controller:** user code that maps observations to actions for one or more machines.
- **Fault:** a change to what a machine can physically do (reduced joint position or velocity limits, a worn or failed suction cup, a slower belt, a stuck diverter), applied by the library below the controller. A fault lasts until a worker repairs it after a wait.
- **Layout graph:** machines as nodes; a directed edge wherever items pass from one machine to the next, and an undirected edge between two robots whose pick areas overlap.

## Repository layout

```
isaac-cells/
  CLAUDE.md
  LICENSE                     # Apache-2.0
  pyproject.toml              # extras: [sim] (isaacsim), [lab], [dev]
  docs/BUILD_PLAN.md  docs/isaac_api_notes.md  docs/*.md
  src/isaac_cells/
    layout/                   # pure Python, no Isaac imports
      spec.py                 # dataclasses: LayoutSpec, MachineSpec, ConnectionSpec, CellTemplate
      io.py                   # YAML/JSON load and save, schema version
      generators.py           # line(n), branched(n_cells, ...), grid(...), from seeds
      validate.py             # overlap, dangling ports, graph checks
      graph.py                # export to networkx / edge lists / adjacency
    registry.py               # robot, conveyor-piece, item, controller registries
    sim/                      # the only place that imports Isaac Sim
      app.py  stage.py  builder.py  clone.py
      machines/               # conveyors.py  buffers.py  diverters.py  robots.py  grippers.py
      items/                  # pool.py (fixed pool, never delete rigid prims)  source.py  sink.py
      sensors/                # photo_eye.py  zone.py
    control/                  # pure Python
      interface.py            # Controller protocol, specs, ControlContext
      runtime.py              # Runtime: binds controllers to machines, steps the loop
      central/                # the standard central controller: item assignment, belt indexing, routing
      examples/               # constant-speed belt, round-robin diverter, random actions
    faults/                   # pure Python fault models + schedules
    record/                   # episode recorder (obs, actions, faults, events) to Zarr/HDF5/Parquet
  examples/                   # yaml layouts + scripts, including a singulation demo
  tests/unit/  tests/sim/     # tests/sim marked @pytest.mark.isaac
```

## The two interfaces that matter

### Layout spec (declarative and programmatic, same objects)

```python
@dataclass
class MachineSpec:
    machine_id: str
    kind: Literal["robot", "conveyor", "buffer", "diverter", "source", "sink", "sensor"]
    asset: str                 # registry key, e.g. "ur10e" or "conveyor/straight_2m"
    pose: Pose                 # x, y, z, yaw in the layout frame
    params: dict[str, Any]     # kind-specific: speed limits, reach, payload, belt width
    ports: list[PortSpec] = field(default_factory=list)

@dataclass
class LayoutSpec:
    schema_version: str
    machines: list[MachineSpec]
    connections: list[ConnectionSpec]   # (from_machine, exit_port) -> (to_machine, entry_port)
    metadata: dict[str, Any]
```

A YAML file and a Python call produce the same `LayoutSpec`. Generators compose `CellTemplate`s into layouts, for example `branched(trunk_cells=8, cell=pick_cell(robot="ur10e"), seed=0)`. `layout.graph()` returns the machine graph so graph-based policies can read the topology without touching USD.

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
- Robot actions: `joint_position`, `joint_velocity`, `ee_pose` (through an IK backend the user can swap), and `gripper` (open/close). Conveyor actions: `speed` (m/s), `enabled`. Buffer actions: `release` (let the head item leave), `speed`. Diverter actions: `route` (exit port name).
- Observations are local by default (own joint state, own belt speed, items in own zone). `ctx.neighbors(machine_id, hops=k)` and `ctx.graph` give access to neighbors; privileged state (all item poses, active faults) is opt-in through `ControllerSpec(privileged=True)`, so the same layout can produce local-only and privileged datasets.
- Controllers run at their own period (a planner at 10 Hz, a belt at 2 Hz) on top of a fixed physics step. A controller that needs time to plan can return `None`, and the runtime holds the last action.
- Controllers are plain Python objects. They may use PyTorch, a planner library, or ROS; the runtime never imports them.

## Fault hooks

Faults sit between the controller's action and the actuator, so controllers cannot tell a fault apart from physics unless the observation exposes it. Built-in fault models: reduced joint position or velocity limits (a lock is the zero-width case), worn suction cup (grasp succeeds with reduced probability), failed suction cup; conveyor stopped or slowed; buffer zone blocked; diverter stuck on one exit. Faults are scheduled (`at=t`), random (a faulted share of time, seeded), or triggered by an event, and each lasts until repair after a worker wait (fixed or drawn). Whether a controller sees a fault is a per-controller setting. Users can register new fault models.

## Open items Claude Code must report on, not decide silently

- How diverters are built from Isaac Sim's split track pieces (see Phase 2).
- Whether the conveyor OmniGraph node ticks reliably in the headless step loop, or whether belts should set surface velocity directly from Python.
- Any robot in the registry whose asset path or articulation differs from the 6.2 docs.
