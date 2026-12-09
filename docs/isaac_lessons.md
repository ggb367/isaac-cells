# Isaac Sim lessons carried into this library

Hard-won behaviour seen on Isaac Sim 6.0 with conveyors, boxes and a UR arm. Each item names the phase that must design around it. Re-check each against 6.2 when that phase starts; move confirmed calls into `isaac_api_notes.md`.

## App and stage (Phase 0, 4)
- Import nothing from `omni`, `pxr`, `isaacsim.*` before `SimulationApp` exists.
- GUI mode with no `DISPLAY` exits silently after a few seconds. Scripts default to headless when `DISPLAY` is unset.
- Kit takes over the root logger. Attach handlers to the `isaac_cells` logger with `propagate=False`.
- Enable extensions (`isaacsim.asset.gen.conveyor`, `omni.replicator.core`) at runtime before opening the stage.
- Create `World` after `open_stage()`, or it binds to the old stage.
- `world.step(render=False)` at the physics rate; render only when a camera frame is needed.

## Conveyors (Phase 2)
- On the `IsaacConveyor` node, `inputs:enabled=False` does not stop the belt: the node returns early and leaves the last surface velocity authored. Stopping must also zero `PhysxSurfaceVelocityAPI` `surfaceVelocity` and `surfaceAngularVelocity`. This is the main argument for `BeltDrive` writing surface velocity directly.
- When the graph feeds `inputs:velocity` from a variable, writing the input is overwritten; set the graph variable instead.
- Baked `inputs:direction` values on hand-edited scenes were wrong, with a sign flip for belts rotated 180°. Derive belt direction from the machine pose in the layout spec, never from the asset.
- Commands written to the node take effect one physics substep later.
- Speed: about 1 m/s made boxes overshoot and stalled grasps. A 30 Hz belt control rate let boxes drift past hold points; 120 Hz did not.
- No physics materials were authored before. Phase 2 sets friction explicitly on belts and items.

## Items (Phase 2)
- Never delete or `SetActive(False)` a rigid prim mid-run: it invalidates the shared PhysX simulation view that every rigid-prim view, articulation and planner uses. Use a fixed pool: disable, hide, park far away; respawn by pose, enable, `wake_up()`, show.
- Do not author `rigidBodyEnabled=False` before play (no PhysX actor is created; the tensor view fails with "Pattern did not match"). Disable only after the first step.
- A re-enabled body needs `wake_up()`, or the renderer shows a stale pose.
- Overlapping spawns get flung by depenetration. Cap `maxDepenetrationVelocity` (0.5 worked) and keep spawn poses apart.
- Mass from bounding box times density (150 kg/m³ worked for cardboard).
- NVIDIA CubeBox assets are in centimetres (`unitsResolve` scale 0.01), and `get_world_poses()` returns the bottom face, not the centre. Prefer library-made boxes (`UsdGeom.Cube` with explicit size) so units and origin are ours.
- Read all item poses with one batched view per tick.
- Occupancy: `get_physics_scene_query_interface().overlap_box(...)` over a column above a belt works as a zone sensor.

## Robots (Phase 3)
- `World.reset()` does not reset `isaacsim.core.experimental` articulations; call `reset_to_default_state()` explicitly.
- Articulation views, rigid-prim views and planners need a live physics view: build them after `world.reset()` / `timeline.play()`.
- UR20 USD has no `tool0`; the tool frame is `wrist_3_link/flange`. Expect per-robot tool-frame names in the registry.
- Gripper: a `UsdPhysics.FixedJoint` from tool to item ("attach") is simple and reliable. With non-unit item scale, normalise the relative transform. Disable item collisions with the robot when it is selected, not at attach, or the approach shoves it.
- Planning-only collision proxies must not carry `CollisionAPI`, or they push items.
- Quaternions: Isaac Sim uses wxyz; scipy uses xyzw. Convert in one module.
- cuMotion on 6.0 needed a NumPy ≥ 2.1 shim (`np.reshape(shape=...)`); check on 6.2.

## Design
- Avoid: one large run loop with per-robot copy-pasted variables, hardcoded counts and prim paths, environment variables read deep in modules, external control bolted on as an override after the autonomous step, absolute host paths, hand-edited scene USDs as the source of truth.
- Keep: a latest-value command bridge per controller, a background recorder with a bounded queue and sim-time stamps, run metadata (seed, git SHA, config) per episode, seeded spawners that expose their seed, simulator-free geometry and state-machine modules, clean flush on SIGTERM.
- Assets: mirror the remote asset root locally with `UsdUtils.ComputeAllDependencies` + `omni.client.read_file`, keeping the directory layout, and point the asset root at the mirror.
- A rigid body at rest on a stopped belt falls asleep and stays put when the belt's surface velocity is restarted; so does one held still against a stopped machine on a running belt. Wake items (set a zero velocity) when a belt restarts.
- Kit's shutdown exits the process with code 0 even after `sys.exit(1)`; acceptance scripts report pass or fail in their JSON lines, which tests read.
- pip `opencv-python` builds may have no ffmpeg backend: `VideoWriter` with `mp4v` silently writes nothing. OpenCV's built-in MJPEG writer (`.avi`, `MJPG`) always works.
