"""Pick cycles: time per phase and outcome of every pick attempt, from a robot's phase and counters.

Pure Python. A cycle starts when a robot leaves ``idle`` and ends when it returns to it. Its outcome:
- ``placed``: the item was set down on its target (the ``placed`` counter rose);
- ``grip_failed``: the robot gave up before it held the item (``aborts`` rose, ``picks`` did not);
- ``dropped``: the robot held the item and lost it before placing it;
- ``open``: the run ended mid-cycle.
Cycles are rows (``rows()``), so analyses read them, not logs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class PickCycle:
    """One pick attempt: when it ran, seconds spent in each phase, and what came of it."""

    robot: str
    item: int | None
    start: float
    end: float | None = None
    phases: dict[str, float] = field(default_factory=dict)
    outcome: str = "open"
    gave_up_in: str | None = None  # the phase a failed cycle ended from

    @property
    def duration(self) -> float | None:
        """Seconds from leaving idle to returning to it (None while open)."""
        return None if self.end is None else self.end - self.start


@dataclass
class _Track:
    phase: str
    since: float
    cycle: PickCycle | None
    picks: int
    placed: int
    aborts: int


@dataclass
class PickCycleLog:
    """Call ``update`` every tick for every robot; finished cycles collect in ``cycles``."""

    idle: str = "idle"
    cycles: list[PickCycle] = field(default_factory=list)
    _tracks: dict[str, _Track] = field(default_factory=dict)

    def update(
        self, t: float, robot: str, phase: str, item: int | None, picks: int, placed: int, aborts: int
    ) -> None:
        """Record ``robot``'s phase at time ``t`` with its cumulative pick, place and abort counters."""
        tr = self._tracks.get(robot)
        if tr is None:
            self._tracks[robot] = _Track(phase, t, self._open(robot, item, t, phase), picks, placed, aborts)
            return
        if tr.cycle is not None and aborts > tr.aborts and tr.cycle.gave_up_in is None:
            tr.cycle.gave_up_in = tr.phase  # the phase it was in when it gave up
        if phase == tr.phase:
            if tr.cycle is not None and tr.cycle.item is None:
                tr.cycle.item = item
            return
        if tr.cycle is not None:
            tr.cycle.phases[tr.phase] = tr.cycle.phases.get(tr.phase, 0.0) + (t - tr.since)
        if phase == self.idle and tr.cycle is not None:
            self._close(tr, t, picks, placed, aborts)
        if tr.phase == self.idle and phase != self.idle:
            tr.cycle = self._open(robot, item, t, phase)
            tr.picks, tr.placed, tr.aborts = picks, placed, aborts
        tr.phase, tr.since = phase, t

    def _open(self, robot: str, item: int | None, t: float, phase: str) -> PickCycle | None:
        return None if phase == self.idle else PickCycle(robot, item, t)

    def _close(self, tr: _Track, t: float, picks: int, placed: int, aborts: int) -> None:
        c = tr.cycle
        assert c is not None
        c.end = t
        if placed > tr.placed:
            c.outcome = "placed"
        else:
            c.outcome = "dropped" if picks > tr.picks else "grip_failed"
            c.gave_up_in = c.gave_up_in or tr.phase
        self.cycles.append(c)
        tr.cycle = None

    def finish(self, t: float) -> None:
        """Close the books at the end of a run: cycles still running are kept as ``open``."""
        for tr in self._tracks.values():
            if tr.cycle is not None:
                tr.cycle.phases[tr.phase] = tr.cycle.phases.get(tr.phase, 0.0) + (t - tr.since)
                self.cycles.append(tr.cycle)
                tr.cycle = None

    def rows(self) -> list[dict[str, Any]]:
        """One dict per cycle, with its duration."""
        return [asdict(c) | {"duration": c.duration} for c in self.cycles]

    def summary(self) -> dict[str, Any]:
        """Counts by outcome; mean, median and 90th percentile seconds per phase over placed cycles."""
        done = [c for c in self.cycles if c.outcome != "open"]
        placed = [c for c in done if c.outcome == "placed"]
        out: dict[str, Any] = {"attempts": len(done), "outcomes": {}}
        for c in done:
            out["outcomes"][c.outcome] = out["outcomes"].get(c.outcome, 0) + 1
        names = sorted({p for c in placed for p in c.phases})
        stats: dict[str, dict[str, float]] = {}
        for p in [*names, "total"]:
            xs = np.array([c.duration if p == "total" else c.phases.get(p, 0.0) for c in placed], float)
            if len(xs):
                stats[p] = {
                    "mean": float(xs.mean()),
                    "median": float(np.median(xs)),
                    "p90": float(np.percentile(xs, 90)),
                }
        out["placed_seconds"] = stats
        out["grip_failure_share"] = (out["outcomes"].get("grip_failed", 0) / len(done)) if done else None
        return out
