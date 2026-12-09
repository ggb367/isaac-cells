"""3D transforms with quaternions in (w, x, y, z) order, the order Isaac Sim uses.

Every quaternion conversion in the library lives here; use ``to_xyzw``/``from_xyzw`` at the boundary
with libraries such as SciPy that use (x, y, z, w).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from isaac_cells.layout.geometry import Pose

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]
VecLike = Sequence[float] | np.ndarray


def quat_mul(a: VecLike, b: VecLike) -> np.ndarray:
    """Hamilton product ``a * b``."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_conj(q: VecLike) -> np.ndarray:
    """Conjugate (the inverse of a unit quaternion)."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_from_yaw(yaw: float) -> np.ndarray:
    """Rotation about +z."""
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def quat_from_axis_angle(axis: VecLike, angle: float) -> np.ndarray:
    """Rotation of ``angle`` (rad) about ``axis``."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    return np.concatenate([[math.cos(angle / 2)], math.sin(angle / 2) * a])


def quat_to_matrix(q: VecLike) -> np.ndarray:
    """3x3 rotation matrix."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotation_error(target: VecLike, current: VecLike) -> np.ndarray:
    """Rotation vector (axis times angle, rad) that turns ``current`` into ``target``, in the world frame."""
    d = quat_mul(target, quat_conj(current))
    if d[0] < 0:
        d = -d
    s = np.linalg.norm(d[1:])
    if s < 1e-12:
        return 2.0 * d[1:]
    return 2.0 * math.atan2(s, d[0]) * d[1:] / s


def to_xyzw(q: VecLike) -> np.ndarray:
    """(w, x, y, z) -> (x, y, z, w)."""
    return np.array([q[1], q[2], q[3], q[0]])


def from_xyzw(q: VecLike) -> np.ndarray:
    """(x, y, z, w) -> (w, x, y, z)."""
    return np.array([q[3], q[0], q[1], q[2]])


@dataclass(frozen=True)
class Transform:
    """A rigid transform: position (m) and unit quaternion (w, x, y, z)."""

    position: Vec3 = (0.0, 0.0, 0.0)
    orientation: Quat = (1.0, 0.0, 0.0, 0.0)

    @classmethod
    def of(cls, position: VecLike, orientation: VecLike = (1.0, 0.0, 0.0, 0.0)) -> Transform:
        """Build from any sequences (arrays included); normalises the quaternion."""
        q = np.asarray(orientation, float)
        q = q / np.linalg.norm(q)
        p = np.asarray(position, float)
        return cls(
            (float(p[0]), float(p[1]), float(p[2])), (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        )

    @classmethod
    def from_pose(cls, pose: Pose) -> Transform:
        """A layout pose (x, y, z, yaw) as a transform."""
        return cls.of((pose.x, pose.y, pose.z), quat_from_yaw(pose.yaw))

    @property
    def p(self) -> np.ndarray:
        """Position as an array."""
        return np.array(self.position)

    @property
    def q(self) -> np.ndarray:
        """Orientation as an array."""
        return np.array(self.orientation)

    def __matmul__(self, child: Transform) -> Transform:
        """Compose: ``parent @ child`` expresses ``child`` (given in this frame) in the parent's frame."""
        return Transform.of(self.p + quat_to_matrix(self.q) @ child.p, quat_mul(self.q, child.q))

    def inverse(self) -> Transform:
        """The transform that undoes this one."""
        r = quat_to_matrix(self.q)
        return Transform.of(-r.T @ self.p, quat_conj(self.q))

    def apply(self, point: VecLike) -> np.ndarray:
        """Map a point from this frame to the parent frame."""
        return self.p + quat_to_matrix(self.q) @ np.asarray(point, float)

    def close_to(self, other: Transform, tol: float = 1e-6) -> bool:
        """Same position and rotation within ``tol``."""
        return bool(
            np.linalg.norm(self.p - other.p) <= tol and np.linalg.norm(rotation_error(self.q, other.q)) <= tol
        )
