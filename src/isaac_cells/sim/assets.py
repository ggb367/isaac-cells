"""Resolve asset paths. NVIDIA assets are referenced by path, never copied into this repository.

Paths starting with ``Isaac/`` are relative to the Isaac Sim asset root (for example
``.../Assets/Isaac/6.2``); other paths are relative to the content root that holds it (``.../Assets``),
where NVIDIA keeps packs such as ``DigitalTwin/``. A local mirror keeps the same layout.
"""

from __future__ import annotations

from functools import cache

import carb
from isaacsim.storage.native.nucleus import DEFAULT_ASSET_ROOT_PATH_SETTING, get_assets_root_path


def set_asset_root(root: str) -> None:
    """Point Isaac Sim at another asset root (a local mirror)."""
    carb.settings.get_settings().set(DEFAULT_ASSET_ROOT_PATH_SETTING, root)
    _roots.cache_clear()


@cache
def _roots() -> tuple[str, str]:
    isaac_root = get_assets_root_path().rstrip("/")
    marker = "/Assets/"
    content_root = (
        isaac_root[: isaac_root.index(marker) + len(marker) - 1] if marker in isaac_root else isaac_root
    )
    return isaac_root, content_root


def resolve(path: str) -> str:
    """A full URL or file path for an asset path (absolute paths and URLs pass through)."""
    if "://" in path or path.startswith("/"):
        return path
    isaac_root, content_root = _roots()
    return f"{isaac_root}/{path}" if path.startswith("Isaac/") else f"{content_root}/{path}"
