"""Default setpoint followers."""

from .pick_place import ScriptedPickPlace
from .setpoints import BeltSpeedFollower, LocalPickPlace, SplitFollower

__all__ = ["BeltSpeedFollower", "LocalPickPlace", "ScriptedPickPlace", "SplitFollower"]
