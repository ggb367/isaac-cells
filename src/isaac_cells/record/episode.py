"""Episode recorder and replay: observations, actions, events and the layout, one Zarr group per episode.

Why Zarr: an episode is many small arrays of different lengths (one per machine and field), written by one
process and read by many. Zarr stores each array as its own chunked files in a directory, so a crashed run
leaves the finished arrays readable, workers never share a file handle, and the same layout reads from a
local disk or a cloud bucket. HDF5 keeps everything in one file that a crash can corrupt and that needs
locking for concurrent readers; Parquet suits tables, not per-machine tensors.

Layout of ``<dir>`` (a Zarr v3 group):

- attrs: ``layout`` (the layout spec as a dict), ``meta`` (seed, config, command; anything JSON-able),
  ``summary`` (written at close, e.g. sink counts and metrics);
- ``obs/<machine>/time`` and ``obs/<machine>/<field>``: one row per controller call that observed the machine;
  numeric fields of fixed shape are numeric arrays, anything else (dicts, None, varying shapes) is JSON text;
- ``actions/time``, ``actions/machine``, ``actions/json``: every action a controller returned, in order;
- ``events/json``: every event on ``ctx.events``;
- ``plans/time``, ``plans/json``: every supervisor plan (its setpoints);
- ``samples/time`` and ``samples/<name>``: periodic plant samples (items in transit, sink counts).

Recording buffers in memory and writes at ``close()``; episodes are minutes long.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from isaac_cells.control.events import Event
from isaac_cells.control.interface import Action, ControlContext, ControllerSpec, Observation
from isaac_cells.layout.io import from_dict, to_dict
from isaac_cells.layout.spec import LayoutSpec

if TYPE_CHECKING:
    from isaac_cells.control.runtime import Binding, Runtime


def jsonable(x: Any) -> Any:
    """``x`` with numpy values, tuples and int keys made JSON-able (floats keep their exact value)."""
    if isinstance(x, Mapping):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def _zarr() -> Any:
    try:
        import zarr
    except ImportError as e:  # an optional extra
        raise ImportError("the episode recorder needs zarr: pip install 'isaac-cells[record]'") from e
    return zarr


@dataclass
class EpisodeRecorder:
    """Pass to ``Runtime.run(..., recorder=...)`` or ``Runtime.add_recorder``; call ``close()`` at the end."""

    path: str | Path
    meta: dict[str, Any] = field(default_factory=dict)
    sample_period: float = 1.0
    _obs: dict[str, dict[str, list[Any]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(list))
    )
    _actions: list[tuple[float, str, str]] = field(default_factory=list)
    _events: list[str] = field(default_factory=list)
    _plans: list[tuple[float, str]] = field(default_factory=list)
    _samples: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    _layout: LayoutSpec | None = None
    _next_sample: float = 0.0

    def start(self, runtime: Runtime) -> None:
        """Bind to a runtime (called by ``Runtime.add_recorder``)."""
        self._layout = runtime.plant.layout
        runtime.ctx.events.subscribe(self.on_event)

    def on_act(
        self,
        time: float,
        binding: Binding,
        obs: Mapping[str, Observation],
        actions: Mapping[str, Action] | None,
    ) -> None:
        """Record what one controller saw and returned."""
        for mid, o in obs.items():
            rows = self._obs[mid]
            rows["time"].append(time)
            for k, v in o.items():
                rows[k].append(v)
        for mid, a in (actions or {}).items():
            self._actions.append((time, mid, json.dumps(jsonable(a))))

    def on_plan(self, time: float, binding: Any, setpoints: Mapping[str, Any] | None) -> None:
        """Record one supervisor plan (its setpoints)."""
        if setpoints:
            name = type(binding.supervisor).__name__
            self._plans.append((time, json.dumps({"supervisor": name, "setpoints": jsonable(setpoints)})))

    def on_event(self, event: Event) -> None:
        """Record one event."""
        self._events.append(json.dumps(jsonable(event.as_dict())))

    def on_tick(self, runtime: Runtime) -> None:
        """Sample plant counts every ``sample_period``."""
        now = runtime.plant.time
        if now + 1e-9 < self._next_sample:
            return
        self._next_sample = now + self.sample_period
        state = runtime.plant.state()
        self._samples["time"].append(now)
        self._samples["items_in_transit"].append(len(state.items))
        for mid, st in state.machines.items():
            if "count" in st:
                self._samples[f"count/{mid}"].append(int(st["count"]))

    def close(self, summary: Mapping[str, Any] | None = None) -> Path:
        """Write the episode; returns its directory."""
        zarr = _zarr()
        root = zarr.open_group(str(self.path), mode="w")
        root.attrs["layout"] = to_dict(self._layout) if self._layout is not None else None
        root.attrs["meta"] = jsonable(dict(self.meta))
        root.attrs["summary"] = jsonable(dict(summary or {}))
        for mid, rows in self._obs.items():
            for name, values in rows.items():
                _write(root, f"obs/{mid}/{name}", values)
        n = len(self._actions)
        _write(root, "actions/time", [a[0] for a in self._actions], numeric=n > 0)
        _write(root, "actions/machine", [a[1] for a in self._actions], numeric=False)
        _write(root, "actions/json", [a[2] for a in self._actions], numeric=False)
        _write(root, "events/json", self._events, numeric=False)
        _write(root, "plans/time", [p[0] for p in self._plans], numeric=True)
        _write(root, "plans/json", [p[1] for p in self._plans], numeric=False)
        for name, values in self._samples.items():
            _write(root, f"samples/{name}", values)
        return Path(self.path)


def _write(root: Any, name: str, values: list[Any], numeric: bool | None = None) -> None:
    """A numeric array when every value is a number array of one shape; otherwise JSON text per row."""
    if numeric is not False and values:
        try:
            arr = np.asarray(values, dtype=float)
            if arr.dtype != object:
                root.create_array(name, data=arr)
                return
        except (ValueError, TypeError):
            pass
    if numeric is True and not values:
        root.create_array(name, data=np.zeros(0))
        return
    text = np.array([v if isinstance(v, str) else json.dumps(jsonable(v)) for v in values], dtype=str)
    arr = root.create_array(name, shape=(len(values),), dtype=str)
    if values:
        arr[:] = text


@dataclass
class Episode:
    """A recorded episode, loaded."""

    layout: LayoutSpec | None
    meta: dict[str, Any]
    summary: dict[str, Any]
    actions: list[tuple[float, str, dict[str, Any]]]
    events: list[dict[str, Any]]
    group: Any

    @staticmethod
    def load(path: str | Path) -> Episode:
        """Open an episode directory."""
        root = _zarr().open_group(str(path), mode="r")
        layout = from_dict(root.attrs["layout"]) if root.attrs.get("layout") else None
        times = root["actions/time"][:]
        machines = root["actions/machine"][:]
        texts = root["actions/json"][:]
        actions = [
            (float(t), str(m), json.loads(str(a))) for t, m, a in zip(times, machines, texts, strict=True)
        ]
        events = [json.loads(str(e)) for e in root["events/json"][:]]
        return Episode(layout, dict(root.attrs["meta"]), dict(root.attrs["summary"]), actions, events, root)

    def obs(self, machine_id: str, name: str) -> np.ndarray:
        """One recorded observation field of one machine (JSON fields come back decoded, as objects)."""
        arr = self.group[f"obs/{machine_id}/{name}"][:]
        if arr.dtype.kind in "fiub":
            return arr
        return np.array([json.loads(str(v)) for v in arr], dtype=object)

    def sample(self, name: str) -> np.ndarray:
        """A periodic sample series (``time``, ``items_in_transit``, ``count/<sink>``)."""
        return self.group[f"samples/{name}"][:]


@dataclass
class Replay:
    """A controller that re-sends an episode's actions at their recorded times.

    Attach it to every machine the episode commanded, with ``period`` equal to the plant tick, on a plant
    built with the same seed.
    """

    episode: Episode
    period: float
    _i: int = 0

    def spec(self) -> ControllerSpec:
        """Called every tick."""
        return ControllerSpec(period=self.period)

    def reset(self, ctx: ControlContext) -> None:
        """Start from the first action."""
        self._i = 0

    def act(self, obs: Mapping[str, Observation], ctx: ControlContext) -> dict[str, Action] | None:
        """Every recorded action due by now; the last one per machine wins, as it did when recorded."""
        out: dict[str, Action] = {}
        acts = self.episode.actions
        while self._i < len(acts) and acts[self._i][0] <= ctx.time + self.period / 2:
            _, mid, a = acts[self._i]
            out[mid] = a
            self._i += 1
        return out or None

    def machines(self) -> list[str]:
        """Machines the episode sent actions to."""
        return sorted({mid for _, mid, _ in self.episode.actions})
