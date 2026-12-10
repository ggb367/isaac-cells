"""The event bus (``ctx.events``): faults, repairs, lockouts, switchovers. Pure Python.

Anything may publish; supervisors, recorders and metrics read. Every event is kept in ``history`` in order,
so a recorder can write them all and a test can check the sequence.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Event:
    """Something that happened at ``time`` to ``machine``.

    ``kind`` is ``fault``, ``repair``, ``lockout``, ``switchover``, ``handback`` or any user string; ``data``
    carries the details (JSON-able).
    """

    time: float
    kind: str
    machine: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """JSON-able form."""
        return {"time": self.time, "kind": self.kind, "machine": self.machine, "data": dict(self.data)}


Listener = Callable[[Event], None]


class EventBus:
    """Publish events; subscribers are called in subscription order; ``history`` keeps them all."""

    def __init__(self) -> None:
        self.history: list[Event] = []
        self._listeners: list[Listener] = []

    def subscribe(self, listener: Listener) -> None:
        """Call ``listener`` on every later event."""
        self._listeners.append(listener)

    def publish(self, event: Event) -> None:
        """Record and broadcast ``event``."""
        self.history.append(event)
        for listener in list(self._listeners):
            listener(event)

    def since(self, time: float) -> list[Event]:
        """Events at or after ``time``."""
        return [e for e in self.history if e.time >= time]
