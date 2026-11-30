"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _private_database(tmp_path, monkeypatch):
    """Every test (and every program a test starts) uses its own empty database
    in a temporary folder - tests never touch the real one in %LOCALAPPDATA%."""
    monkeypatch.setenv("EIS_DB_PATH", str(tmp_path / "test_eis.db"))
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
