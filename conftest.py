"""Keep API tests offline and separate from an operator's configured data directory."""

import os
import sys
from tempfile import TemporaryDirectory
import pytest


def pytest_configure(config):
    config._vectorforge_data = TemporaryDirectory(prefix="vectorforge-pytest-")
    overrides = {
        "VECTORFORGE_DATA": config._vectorforge_data.name,
        "VECTORFORGE_EMBEDDER": "hash",
        "VECTORFORGE_RERANK": "0",
        "VECTORFORGE_SECURE_COOKIE": "0",
        "VECTORFORGE_ALLOWED_ORIGINS": "",
    }
    config._vectorforge_environment = {key: os.environ.get(key) for key in overrides}
    config._vectorforge_existing_api = sys.modules.get("vectorforge.api")
    os.environ.update(overrides)


def pytest_unconfigure(config):
    api = sys.modules.get("vectorforge.api")
    if api is not None and config._vectorforge_existing_api is None:
        api.manager.db.close()
    for key, previous in config._vectorforge_environment.items():
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
    config._vectorforge_data.cleanup()


@pytest.fixture(autouse=True)
def isolated_api_state(tmp_path, monkeypatch):
    from vectorforge import api
    from vectorforge.collections import CollectionManager

    manager = CollectionManager(tmp_path / "api.sqlite3")
    monkeypatch.setattr(api, "manager", manager)
    monkeypatch.setattr(api, "rate_windows", {})
    try:
        yield
    finally:
        manager.db.close()
