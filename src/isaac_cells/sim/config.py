"""Simulation settings: one object per run, with defaults that every value can override."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class SimConfig:
    """Physics, belt and item settings for building and stepping a layout.

    ``step_mode``: ``physics`` steps PhysX directly (fast; no rendering, OmniGraph does not tick);
    ``app`` runs the Kit app loop every step (renders, ticks OmniGraph).
    """

    physics_dt: float = 1.0 / 120.0
    step_mode: Literal["physics", "app"] = "physics"
    gpu_dynamics: bool = False
    belt_drive: str = "surface_velocity"
    belt_visual: str = "box"
    belt_track_asset: str = "Isaac/Props/Conveyors/ConveyorBelt_A06.usd"
    belt_track_surface: str = "Belt"
    belt_track_post_cut: float | None = 0.06
    belt_top_z: float = 0.8
    belt_thickness: float = 0.1
    belt_friction: tuple[float, float] = (0.8, 0.7)
    curve_segments_per_rad: float = 12.0
    interlocks: bool = True  # back-pressure: carriers stop at a stopped machine (control.interlock)
    rails: bool = True  # side guide rails on belts, buffers and diverters (layout.rails)
    rail_height: float = 0.15  # above the belt top
    rail_thickness: float = 0.03
    rail_friction: tuple[float, float] = (0.2, 0.15)
    item_pool_size: int = 40
    item_park_origin: tuple[float, float] = (-500.0, -500.0)
    item_park_spacing: float = 1.5
    item_max_depenetration: float = 0.5
    item_update_every: int = 2
    spawn_gap: float = 0.05
    lost_below_z: float = 0.3
    fault_drop_window: float = 5.0  # s: a fall this soon after a fault drop is caused by it
    asset_root: str | None = None
    robot_cache_dir: str = "~/.cache/isaac_cells/robots"
    ik_backend: str = "jacobian"
    robot_physics_variant: str = "physx"
    item_visuals: bool = True
    ground: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Plain data, for run records."""
        return asdict(self)
