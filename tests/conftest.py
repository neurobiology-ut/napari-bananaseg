import pytest


@pytest.fixture(autouse=True)
def _log_to_tmp(tmp_path, monkeypatch):
    """Never write request logs into the real home folder during tests."""
    monkeypatch.setenv("BANANASEG_LOG_DIR", str(tmp_path / "logs"))
