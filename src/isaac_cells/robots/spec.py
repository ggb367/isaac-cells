"""``RobotSpec``: what the simulator needs to load and command one robot model. Pure data."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

GRIPPER_TYPES = ("suction", "parallel", "none")


@dataclass(frozen=True)
class RobotSpec:
    """One robot model, referenced from layouts by ``name`` (``MachineSpec.asset``).

    ``asset``: a path under the Isaac asset root (``Isaac/...``), a USD path or URL, or a ``.urdf`` file
    (imported to USD once and cached). ``tool_frame``: a link name, or ``<link>/<child prim>`` for a frame
    fixed to a link (UR robots have no ``tool0``; their flange is ``wrist_3_link/flange``).
    ``tool_offset``: an extra offset (m) along the tool frame, for example a suction cup's length.
    ``drive``: optional ``stiffness``/``damping`` applied to every arm joint (needed when an asset has none).
    ``urdf``: options for the URDF importer (``fix_base``, ``joint_target_type``, ...).
    """

    name: str
    asset: str
    arm_joints: tuple[str, ...]
    home: tuple[float, ...]
    tool_frame: str
    reach: float
    payload_kg: float = 0.0
    gripper: str = "suction"
    gripper_joints: tuple[str, ...] = ()
    gripper_open: tuple[float, ...] = ()
    gripper_closed: tuple[float, ...] = ()
    tool_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mount_height: float = 0.0
    drive: dict[str, float] = field(default_factory=dict)
    urdf: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.home) != len(self.arm_joints):
            raise ValueError(
                f"robot {self.name!r}: home has {len(self.home)} values for {len(self.arm_joints)} joints"
            )
        if self.gripper not in GRIPPER_TYPES:
            raise ValueError(f"robot {self.name!r}: gripper {self.gripper!r} not in {GRIPPER_TYPES}")
        n = len(self.gripper_joints)
        if self.gripper == "parallel" and not (n and len(self.gripper_open) == n == len(self.gripper_closed)):
            raise ValueError(
                f"robot {self.name!r}: a parallel gripper needs joints with open/closed positions"
            )

    @property
    def tool_link(self) -> str:
        """The link the tool frame is fixed to."""
        return self.tool_frame.split("/", 1)[0]

    @property
    def is_urdf(self) -> bool:
        """Whether the asset must go through the URDF importer."""
        return self.asset.lower().endswith(".urdf")

    def to_dict(self) -> dict[str, Any]:
        """Plain data (tuples become lists)."""
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RobotSpec:
        """Inverse of ``to_dict``; unknown keys are an error."""
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown robot fields: {sorted(unknown)}")
        args: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
        return cls(**args)
