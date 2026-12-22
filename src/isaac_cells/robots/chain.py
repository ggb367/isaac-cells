"""A serial chain of revolute joints: forward kinematics and a multi-start inverse-kinematics reach test.

Pure NumPy. A chain is read from a robot asset once (``isaac_cells.sim.machines.chain``) and then answers,
without moving the simulated robot, whether a tool pose can be reached inside given joint limits. Used to
check whether an item a robot passed over was really out of its reach. Collisions are not checked.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

type Vec = Sequence[float] | np.ndarray


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s, t = np.cos(angle), np.sin(angle), 1.0 - np.cos(angle)
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
    )


@dataclass(frozen=True)
class ChainJoint:
    """``origin``: the joint frame in the parent link (4x4) at zero angle; ``axis``: unit axis there."""

    origin: np.ndarray
    axis: np.ndarray


@dataclass(frozen=True)
class Reach:
    """Result of a reach test: the joint angles found (None if none) and the remaining errors."""

    q: np.ndarray | None
    position_error: float
    axis_error: float
    seed: int | None = None  # index of the seed the solution came from


@dataclass
class Chain:
    """``base``: world pose of the first joint's parent link; ``tool``: tool frame in the last link."""

    base: np.ndarray
    joints: Sequence[ChainJoint]
    tool: np.ndarray

    def frames(self, q: Vec) -> list[np.ndarray]:
        """World pose of each joint frame (after its rotation), then of the tool."""
        t = self.base.copy()
        out = []
        for j, a in zip(self.joints, q, strict=True):
            t = t @ j.origin
            r = np.eye(4)
            r[:3, :3] = _rot(j.axis, float(a))
            t = t @ r
            out.append(t)
        out.append(t @ self.tool)
        return out

    def fk(self, q: Vec) -> np.ndarray:
        """World pose of the tool (4x4)."""
        return self.frames(q)[-1]

    def reach(
        self,
        position: Vec,
        z_axis: Vec | None,
        lower: Vec,
        upper: Vec,
        seeds: Sequence[Vec],
        *,
        axis: int = 2,
        tol: float = 0.005,
        axis_tol: float = 0.02,
        iters: int = 200,
        damping: float = 0.05,
    ) -> Reach:
        """Damped least squares from each seed: tool at ``position``, its ``axis`` column along ``z_axis``.

        ``axis`` 2 is the tool's +z; ``z_axis`` None leaves the orientation free.
        Angles stay inside [lower, upper]. Returns the first solution within ``tol`` (m) and ``axis_tol``
        (1 - cos of the angle between the axes), else the best attempt with ``q=None``.
        """
        p_goal = np.asarray(position, float)
        z_goal = None if z_axis is None else np.asarray(z_axis, float) / np.linalg.norm(z_axis)
        lo, hi = np.asarray(lower, float), np.asarray(upper, float)
        best = (np.inf, np.inf)
        for k, seed in enumerate(seeds):
            q = np.clip(np.asarray(seed, float), lo, hi)
            for _ in range(iters):
                fr = self.frames(q)
                tool = fr[-1]
                e_p = p_goal - tool[:3, 3]
                z = tool[:3, axis]
                e_z = np.zeros(3) if z_goal is None else np.cross(z, z_goal)
                ep, ez = float(np.linalg.norm(e_p)), 0.0 if z_goal is None else float(1.0 - z @ z_goal)
                if ep < tol and ez < axis_tol:
                    return Reach(q, ep, ez, k)
                jac = np.zeros((6, len(q)))
                for i, f in enumerate(fr[:-1]):
                    w = f[:3, :3] @ self.joints[i].axis
                    jac[:3, i] = np.cross(w, tool[:3, 3] - f[:3, 3])
                    jac[3:, i] = w
                rows = slice(0, 6) if z_goal is not None else slice(0, 3)
                err = np.concatenate([e_p, e_z])[rows]
                jj = jac[rows]
                dq = jj.T @ np.linalg.solve(jj @ jj.T + damping**2 * np.eye(jj.shape[0]), err)
                dq = np.clip(dq, -0.3, 0.3)
                q = np.clip(q + dq, lo, hi)
            fr = self.frames(q)
            ep = float(np.linalg.norm(p_goal - fr[-1][:3, 3]))
            ez = 0.0 if z_goal is None else float(1.0 - fr[-1][:3, axis] @ z_goal)
            if (ep, ez) < best:
                best = (ep, ez)
        return Reach(None, best[0], best[1])
