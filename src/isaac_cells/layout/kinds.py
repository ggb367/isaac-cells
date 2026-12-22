"""Machine kinds and the structural rules each one must satisfy.

A kind moves items either through named ports (belts, diverters, sources, sinks) or by reach (robots pick
from and place onto machines without ports). New kinds are added with ``KINDS.add``.
"""

from __future__ import annotations

from dataclasses import dataclass

from isaac_cells.registry import Registry


@dataclass(frozen=True)
class KindRule:
    """Port counts and connection counts a machine of this kind must have.

    ``max_*`` of None means unbounded. ``min_in`` / ``min_out`` count port-less (reach) connections.
    """

    entry_ports: tuple[int, int | None] = (0, 0)
    exit_ports: tuple[int, int | None] = (0, 0)
    min_in: int = 0
    min_out: int = 0
    by_reach: bool = False


KINDS: Registry[KindRule] = Registry("machine kind")
# A belt fed only by robots placing onto it has no entry port.
KINDS.add("conveyor", KindRule(entry_ports=(0, 1), exit_ports=(1, 1)))
KINDS.add("buffer", KindRule(entry_ports=(1, 1), exit_ports=(1, 1)))
KINDS.add("diverter", KindRule(entry_ports=(1, 1), exit_ports=(2, None)))
KINDS.add("source", KindRule(exit_ports=(1, None)))
KINDS.add("sink", KindRule(entry_ports=(1, None)))
# A bin holds a pile: items fall in through its entry (or are dumped in) and leave only when robots pick them.
KINDS.add("bin", KindRule(entry_ports=(0, 1), min_out=1))
KINDS.add("robot", KindRule(min_in=1, min_out=1, by_reach=True))
KINDS.add("sensor", KindRule())
