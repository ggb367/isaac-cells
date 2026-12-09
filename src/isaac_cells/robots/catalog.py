"""Built-in robots and the ``ROBOTS`` registry. Add your own with ``ROBOTS.add`` or ``load_robots(yaml)``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from isaac_cells.registry import Registry

from .spec import RobotSpec

ROBOTS: Registry[RobotSpec] = Registry("robot")

_UR_HOME = (0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0)  # upper arm up, forearm level, tool pointing down
_UR_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

for _spec in (
    RobotSpec(
        name="ur20",
        asset="Isaac/Robots_Multiphysics/UniversalRobots/ur20/ur20.usda",
        arm_joints=_UR_JOINTS,
        home=_UR_HOME,
        tool_frame="wrist_3_link/flange",
        reach=1.75,
        payload_kg=20.0,
        mount_height=0.4,
    ),
    RobotSpec(
        name="ur10e",
        asset="Isaac/Robots_Multiphysics/UniversalRobots/ur10e/ur10e.usda",
        arm_joints=_UR_JOINTS,
        home=_UR_HOME,
        tool_frame="wrist_3_link/flange",
        reach=1.3,
        payload_kg=12.5,
        mount_height=0.5,
    ),
    RobotSpec(
        name="franka",
        asset="Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda",
        arm_joints=tuple(f"panda_joint{i}" for i in range(1, 8)),
        home=(0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785),
        tool_frame="panda_hand/tool_center",
        reach=0.855,
        payload_kg=3.0,
        gripper="parallel",
        gripper_joints=("panda_finger_joint1",),
        gripper_open=(0.04,),
        gripper_closed=(0.0,),
        mount_height=0.7,
    ),
):
    ROBOTS.add(_spec.name, _spec)


def load_robots(path: str | Path, *, replace: bool = False) -> list[str]:
    """Register every robot in a YAML file (``robots: [ {name: ..., asset: ...}, ... ]``).

    A relative ``asset`` that does not start with ``Isaac/`` is resolved against the YAML file's folder.
    Returns the names registered.
    """
    path = Path(path)
    data: dict[str, Any] = yaml.safe_load(path.read_text())
    names = []
    for entry in data.get("robots", []):
        entry = dict(entry)
        asset = str(entry["asset"])
        if not (asset.startswith(("Isaac/", "/")) or "://" in asset):
            entry["asset"] = str((path.parent / asset).resolve())
        spec = RobotSpec.from_dict(entry)
        ROBOTS.add(spec.name, spec, replace=replace)
        names.append(spec.name)
    return names
