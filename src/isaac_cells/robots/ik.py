"""Inverse kinematics backends: turn an end-effector target into arm joint targets.

A backend is called once per control update with the robot's ``KinematicState`` and returns joint position
targets. The default, ``jacobian``, takes one damped-least-squares step on the Jacobian the physics engine
reports, so it works for any robot (URDF imports included) without a kinematics config. Register your own
(a cuMotion or analytic solver, say) in ``IK_BACKENDS``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from isaac_cells.registry import Registry
from isaac_cells.spatial import Transform, rotation_error


@dataclass
class KinematicState:
    """What an IK backend sees: arm joint positions and limits, tool pose and tool Jacobian (world frame).

    ``jacobian`` is 6 x n: rows are linear (x, y, z) then angular velocity of the tool frame.
    """

    q: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    tool: Transform
    jacobian: np.ndarray


class IKBackend(Protocol):
    """Maps a target tool pose to arm joint position targets."""

    def __call__(self, state: KinematicState, target: Transform) -> np.ndarray:
        """Joint position targets (same length as ``state.q``)."""
        ...


IK_BACKENDS: Registry[Callable[..., IKBackend]] = Registry("IK backend")


def shift_jacobian(jacobian: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Jacobian of a point ``offset`` (world frame) away from the point ``jacobian`` describes."""
    out = jacobian.copy()
    ox, oy, oz = offset
    skew = np.array([[0.0, -oz, oy], [oz, 0.0, -ox], [-oy, ox, 0.0]])
    out[:3] -= skew @ jacobian[3:]
    return out


@IK_BACKENDS.register("jacobian")
@dataclass
class DampedLeastSquares:
    """One damped-least-squares step per call: ``dq = J^T (J J^T + damping^2 I)^-1 e``.

    ``max_step`` caps each joint's change per call (rad); ``position_only`` ignores orientation.
    """

    damping: float = 0.05
    max_step: float = 0.2
    position_only: bool = False

    def __call__(self, state: KinematicState, target: Transform) -> np.ndarray:
        """Joint targets one step closer to ``target``, clipped to the joint limits."""
        err = target.p - state.tool.p
        jac = state.jacobian
        if self.position_only:
            jac = jac[:3]
        else:
            err = np.concatenate([err, rotation_error(target.q, state.tool.q)])
        lam2 = self.damping**2 * np.eye(len(err))
        dq = jac.T @ np.linalg.solve(jac @ jac.T + lam2, err)
        dq = np.clip(dq, -self.max_step, self.max_step)
        return np.clip(state.q + dq, state.lower, state.upper)


def make_ik(name: str, **params: Any) -> IKBackend:
    """Instantiate a registered backend."""
    return IK_BACKENDS[name](**params)
