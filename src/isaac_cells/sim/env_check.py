"""Environment report: Isaac Sim version, GPU, asset root, conveyor extension.

Call ``check`` after ``isaac_cells.sim.launch``.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
from dataclasses import asdict, dataclass, field
from pathlib import Path

CONVEYOR_EXTENSION = "isaacsim.asset.gen.conveyor"
EXPECTED_VERSION = "6.2.0"


@dataclass
class EnvReport:
    """What ``check`` found. ``ok`` is True when every required check passed."""

    isaacsim_package: str = ""
    kit_build: str = ""
    gpu: str = ""
    asset_root: str = ""
    asset_root_reachable: bool = False
    conveyor_extension: bool = False
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Version matches, asset root reachable, conveyor extension loads."""
        return (
            self.isaacsim_package.startswith(EXPECTED_VERSION)
            and self.asset_root_reachable
            and self.conveyor_extension
        )

    def as_dict(self) -> dict[str, object]:
        """Plain dict, including ``ok``."""
        return {**asdict(self), "ok": self.ok}


def check(asset_root: str | None = None) -> EnvReport:
    """Collect the report from the running app.

    Args:
        asset_root: Override the asset root (a local mirror path or URL) before checking it.
    """
    report = EnvReport(isaacsim_package=importlib.metadata.version("isaacsim"))
    report.kit_build = _kit_build()
    report.gpu = _gpu_name()

    import carb
    from isaacsim.storage.native.nucleus import DEFAULT_ASSET_ROOT_PATH_SETTING, get_assets_root_path

    if asset_root:
        carb.settings.get_settings().set(DEFAULT_ASSET_ROOT_PATH_SETTING, asset_root)
    try:
        report.asset_root = get_assets_root_path()
        report.asset_root_reachable = True
    except RuntimeError as err:
        report.asset_root = str(carb.settings.get_settings().get(DEFAULT_ASSET_ROOT_PATH_SETTING) or "")
        report.errors.append(f"asset root: {err}")

    from isaacsim.core.experimental.utils.app import enable_extension

    try:
        enabled = enable_extension(CONVEYOR_EXTENSION)
        from isaacsim.asset.gen.conveyor import create_conveyor_belt  # noqa: F401

        report.conveyor_extension = bool(enabled)
    except Exception as err:  # report any load failure, do not crash the check
        report.errors.append(f"{CONVEYOR_EXTENSION}: {err!r}")
    return report


def _kit_build() -> str:
    spec = importlib.util.find_spec("isaacsim")
    if spec is None or spec.origin is None:
        return ""
    version_file = Path(spec.origin).parent / "VERSION"
    return version_file.read_text().strip() if version_file.exists() else ""


def _gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return "unknown"
