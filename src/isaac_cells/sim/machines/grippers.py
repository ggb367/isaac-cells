"""Grippers: ``suction`` (attach by fixed joint) and ``parallel`` (finger joints), in ``GRIPPERS``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import omni.usd
from pxr import Gf, UsdPhysics

from isaac_cells.registry import Registry
from isaac_cells.spatial import Transform, quat_to_matrix

from ..items.pool import ItemPool

if TYPE_CHECKING:
    from .robots import Robot


class Gripper(Protocol):
    """What a robot needs from its gripper."""

    closed: bool

    def start(self, robot: Robot) -> None:
        """Bind to a started robot."""
        ...

    def command(self, close: bool) -> None:
        """Close (grip) or open."""
        ...

    def update(self, now: float, pool: ItemPool | None) -> None:
        """Advance contact and attachment logic."""
        ...

    @property
    def holding(self) -> int | None:
        """Item-pool slot held, if any."""
        ...


GRIPPERS: Registry[Callable[..., Gripper]] = Registry("gripper")


@GRIPPERS.register("suction")
@dataclass
class SuctionGripper:
    """A suction cup at the tool frame.

    While closed, an item whose upward face is within ``contact_tolerance`` (m) of the tool point for
    ``contact_time`` (s) is attached with a fixed joint, with probability ``success_probability`` (lower it to
    model a worn cup; a failed attempt waits for the next open/close). Opening releases the item.
    """

    contact_tolerance: float = 0.02
    contact_time: float = 0.1
    success_probability: float = 1.0
    seed: int = 0
    closed: bool = False
    attempts: int = 0
    failures: int = 0
    _robot: Robot | None = field(default=None, repr=False)
    _holding: int | None = None
    _contact: tuple[int, float] | None = None
    _failed: bool = False
    _joint: str | None = None
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    @property
    def holding(self) -> int | None:
        """Item-pool slot held, if any."""
        return self._holding

    def start(self, robot: Robot) -> None:
        """Bind to a started robot."""
        self._robot = robot

    def command(self, close: bool) -> None:
        """Close (start sucking) or open (release)."""
        if not close:
            self._contact, self._failed = None, False
        self.closed = close

    def update(self, now: float, pool: ItemPool | None) -> None:
        """Attach after sustained contact while closed; release when opened."""
        if pool is None or self._robot is None:
            return
        if not self.closed:
            if self._holding is not None:
                self._release(pool)
            return
        if self._holding is not None or self._failed:
            return
        slot = self._touching(pool)
        if slot is None:
            self._contact = None
            return
        if self._contact is None or self._contact[0] != slot:
            self._contact = (slot, now)
        if now - self._contact[1] + 1e-9 >= self.contact_time:
            self.attempts += 1
            if self._rng.random() < self.success_probability:
                self._attach(pool, slot)
            else:
                self.failures += 1
                self._failed = True

    def _touching(self, pool: ItemPool) -> int | None:
        assert self._robot is not None
        tool = self._robot.tool_pose().p
        pos, quat = pool.poses()
        best, best_top = None, -np.inf
        for slot in pool.active():
            rot = quat_to_matrix(quat[slot])
            local = rot.T @ (tool - pos[slot])
            size = np.asarray(pool.size_m[slot], float)
            up = int(np.argmax(np.abs(rot[2])))  # the item axis nearest vertical: its top face (any face)
            sign = 1.0 if rot[2, up] >= 0 else -1.0
            on_top = abs(sign * local[up] - size[up] / 2) <= self.contact_tolerance
            others = [i for i in range(3) if i != up]
            top = float(pos[slot][2]) + abs(float(rot[2, up])) * size[up] / 2
            if on_top and all(abs(local[i]) <= size[i] / 2 for i in others) and top > best_top:
                best, best_top = (
                    slot,
                    top,
                )  # in a pile a thin item can lie on one within tolerance: take the top one
        return best

    def _attach(self, pool: ItemPool, slot: int) -> None:
        assert self._robot is not None
        stage = omni.usd.get_context().get_stage()
        pos, quat = pool.poses()
        item_in_link = self._robot.link_pose().inverse() @ Transform.of(pos[slot], quat[slot])
        self._joint = f"{self._robot.path}/suction_joint"
        joint = UsdPhysics.FixedJoint.Define(stage, self._joint)
        joint.CreateBody0Rel().SetTargets([self._robot.link_path])
        joint.CreateBody1Rel().SetTargets([pool.paths[slot]])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*item_in_link.position))
        joint.CreateLocalRot0Attr(Gf.Quatf(*item_in_link.orientation))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        self._holding = slot

    def _release(self, pool: ItemPool) -> None:
        """Disable and remove the joint, then wake the item (a still, held item sleeps and would hang)."""
        stage = omni.usd.get_context().get_stage()
        if self._joint is not None:
            stage.GetPrimAtPath(self._joint).GetAttribute("physics:jointEnabled").Set(False)
            stage.RemovePrim(self._joint)
            self._joint = None
        if self._holding is not None:
            pool.wake(self._holding, (0.0, 0.0, -0.01))
        self._holding = None


@GRIPPERS.register("parallel")
@dataclass
class ParallelGripper:
    """Finger joints driven to the robot's ``gripper_open`` / ``gripper_closed`` positions."""

    seed: int = 0
    closed: bool = False
    _robot: Robot | None = field(default=None, repr=False)
    _dofs: list[int] = field(default_factory=list, repr=False)

    @property
    def holding(self) -> int | None:
        """Grasps are by friction; the gripper does not track a held item."""
        return None

    def start(self, robot: Robot) -> None:
        """Find the finger joints and open."""
        self._robot = robot
        names = robot.articulation.dof_names
        self._dofs = [names.index(j) for j in robot.model.gripper_joints]
        self.command(False)

    def command(self, close: bool) -> None:
        """Drive the fingers to closed or open."""
        self.closed = close
        if self._robot is None:
            return
        target: Any = self._robot.model.gripper_closed if close else self._robot.model.gripper_open
        self._robot.articulation.set_dof_position_targets(np.array(target)[None], dof_indices=self._dofs)

    def update(self, now: float, pool: ItemPool | None) -> None:
        """Nothing to do between commands."""
