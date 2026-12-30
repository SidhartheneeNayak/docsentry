import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
POLICY = str(ROOT / "data/policies/icici_group_health_floater.pdf")

# Tests never touch the network or a paid API.
os.environ.setdefault("LLM_PROVIDER", "fake")
os.environ.setdefault("EMBEDDINGS_PROVIDER", "hashing")
os.environ.setdefault("VERIFY_EXTERNAL", "false")


@pytest.fixture(autouse=True)
def _chdir_root(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("DOCSENTRY_CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture
def settings():
    from docsentry.config import get_settings

    return get_settings()


def pytest_collection_modifyitems(config, items):
    if os.environ.get("DATABASE_URL"):
        return
    skip = pytest.mark.skip(reason="set DATABASE_URL to run Postgres integration tests")
    for item in items:
        if "db" in item.keywords:
            item.add_marker(skip)
