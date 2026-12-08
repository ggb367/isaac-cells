"""The one Isaac Sim application per process.

``launch`` must run before any other ``isaacsim``, ``omni`` or ``pxr`` import: Kit loads those modules
when the app starts. Every other ``isaac_cells.sim`` module imports Isaac Sim inside its functions, so
importing this package never starts Kit.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from isaacsim.simulation_app import SimulationApp

EULA_ENV = "OMNI_KIT_ACCEPT_EULA"

_app: SimulationApp | None = None
_headless: bool | None = None


class EulaNotAcceptedError(RuntimeError):
    """Raised when NVIDIA's Omniverse EULA has not been accepted in the environment."""


def launch(headless: bool = True, **kit_args: Any) -> SimulationApp:
    """Start Isaac Sim once and return the app; later calls return the same app.

    Args:
        headless: Run without a window. A window needs a display (``DISPLAY``); without one Kit exits.
        **kit_args: Extra ``SimulationApp`` launch-config keys (for example ``width``, ``renderer``,
            ``extra_args``), passed through unchanged.

    Raises:
        EulaNotAcceptedError: ``OMNI_KIT_ACCEPT_EULA`` is not ``YES``. This library never accepts the EULA
            on the user's behalf.
        RuntimeError: The app is already running with a different ``headless`` setting.
    """
    global _app, _headless
    if _app is not None:
        if headless != _headless:
            raise RuntimeError(f"Isaac Sim already running with headless={_headless}; one app per process.")
        return _app
    if os.environ.get(EULA_ENV, "").upper() not in {"YES", "Y"}:
        raise EulaNotAcceptedError(
            f"Set {EULA_ENV}=YES to accept NVIDIA's Omniverse EULA before launching Isaac Sim: "
            "https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html"
        )

    import isaacsim  # first Isaac import in the process; bootstraps Kit's module paths

    # isaacsim binds SimulationApp at import time; its stub declares it None.
    app_cls = cast("type[SimulationApp]", isaacsim.SimulationApp)
    _app = app_cls({"headless": headless, **kit_args})
    _headless = headless
    _isolate_logger()
    return _app


def get_app() -> SimulationApp:
    """Return the running app.

    Raises:
        RuntimeError: ``launch`` has not been called.
    """
    if _app is None:
        raise RuntimeError("Isaac Sim is not running; call isaac_cells.sim.launch() first.")
    return _app


def close() -> None:
    """Shut the app down. The process should exit afterwards; Kit cannot restart in the same process."""
    global _app, _headless
    if _app is not None:
        _app.close()
    _app, _headless = None, None


def _isolate_logger() -> None:
    # Kit takes over the root logger; keep this library's records on its own handler.
    logger = logging.getLogger("isaac_cells")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    logger.propagate = False
