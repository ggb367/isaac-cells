import importlib.util

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip @pytest.mark.isaac tests when Isaac Sim is not installed (CPU-only CI)."""
    if importlib.util.find_spec("isaacsim") is not None:
        return
    skip = pytest.mark.skip(reason="Isaac Sim not installed")
    for item in items:
        if "isaac" in item.keywords:
            item.add_marker(skip)
