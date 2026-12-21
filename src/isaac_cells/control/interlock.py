"""Back-pressure interlock: a carrier stops while an item waits at its exit and the next machine is stopped.

A plant's conveyors are interlocked this way (a photo eye at each belt's end, wired to the next machine's
run signal), so a stopped machine holds a queue behind it instead of having items pushed into it. Without
it, a running belt keeps pushing items into the queue on a stopped one and squeezes them off its sides.
Pure Python: the simulator calls ``exit_occupied`` with item positions.
"""

from __future__ import annotations

import numpy as np

from isaac_cells.layout.geometry import Pose


def exit_occupied(exit_pose: Pose, half_width: float, zone: float, xyz: np.ndarray, max_z: float) -> bool:
    """Whether an item centre (rows of ``xyz``, layout frame) waits within ``zone`` m before the exit plane.

    Only items within the carrier's half width and on it (``z <= max_z``) count. The exit pose faces the flow.
    """
    if len(xyz) == 0:
        return False
    inv = exit_pose.inverse()
    c, s = np.cos(inv.yaw), np.sin(inv.yaw)
    lx = c * xyz[:, 0] - s * xyz[:, 1] + inv.x
    ly = s * xyz[:, 0] + c * xyz[:, 1] + inv.y
    hit = (lx >= -zone) & (lx <= 0.0) & (np.abs(ly) <= half_width) & (xyz[:, 2] <= max_z)
    return bool(hit.any())


__all__ = ["exit_occupied"]
