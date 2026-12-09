"""Camera frames for videos and figures: a look-at camera rendered through a Replicator ``rgb`` annotator.

Frames need Kit to render, so the world must step in ``app`` mode (``SimConfig.step_mode="app"``) while
recording; ``physics`` mode never renders.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import omni.replicator.core as rep
from pxr import Gf, Usd, UsdGeom, UsdLux

from .stage import WORLD

RENDER_ROOT = f"{WORLD}/Render"


GROUND_COLOR = (0.22, 0.23, 0.25)


def add_lights(
    stage: Usd.Stage, intensity: float = 1.0, ground_color: tuple[float, float, float] | None = GROUND_COLOR
) -> None:
    """A dome light and a sun, under ``/World/Render`` (new stages have none).

    ``ground_color`` tints the ground so belts stand out against it (None leaves it).
    """
    ground = stage.GetPrimAtPath(f"{WORLD}/Ground")
    if ground_color is not None and ground.IsValid():
        UsdGeom.Gprim(ground).CreateDisplayColorAttr([Gf.Vec3f(*ground_color)])
    dome = UsdLux.DomeLight.Define(stage, f"{RENDER_ROOT}/Dome")
    dome.CreateIntensityAttr(900.0 * intensity)
    sun = UsdLux.DistantLight.Define(stage, f"{RENDER_ROOT}/Sun")
    sun.CreateIntensityAttr(2500.0 * intensity)
    sun.CreateAngleAttr(1.0)
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-40.0, 25.0, 0.0))


class VideoCamera:
    """A camera that looks from ``eye`` at ``target`` (stage frame, metres) and returns RGB frames."""

    def __init__(
        self,
        stage: Usd.Stage,
        eye: Sequence[float],
        target: Sequence[float],
        resolution: tuple[int, int] = (1280, 720),
        focal_length: float = 18.0,
        name: str = "Camera",
    ) -> None:
        self.path = f"{RENDER_ROOT}/{name}"
        self.camera = UsdGeom.Camera.Define(stage, self.path)
        self.camera.CreateFocalLengthAttr(focal_length)
        self.camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000.0))
        self._op = UsdGeom.Xformable(self.camera.GetPrim()).AddTransformOp()
        self.look_at(eye, target)
        self.resolution = resolution
        self._product = rep.create.render_product(self.path, resolution)
        self._rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self._rgb.attach([self._product])

    def look_at(self, eye: Sequence[float], target: Sequence[float]) -> None:
        """Move the camera (z up)."""
        view = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)), Gf.Vec3d(0, 0, 1)
        )
        self._op.Set(view.GetInverse())

    def frame(self) -> np.ndarray | None:
        """The last rendered frame, (H, W, 3) uint8, or None before the first render."""
        data = np.asarray(self._rgb.get_data())
        if data.ndim != 3 or data.size == 0:
            return None
        return data[..., :3].copy()

    def close(self) -> None:
        """Detach the annotator and free the render product."""
        self._rgb.detach([self._product])
        self._product.destroy()
