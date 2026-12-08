import pytest

from isaac_cells.sim import app


def test_launch_refuses_without_eula(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(app.EULA_ENV, raising=False)
    with pytest.raises(app.EulaNotAcceptedError):
        app.launch(headless=True)


def test_get_app_before_launch_raises() -> None:
    with pytest.raises(RuntimeError, match="launch"):
        app.get_app()
