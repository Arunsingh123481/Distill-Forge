from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "distill-forge-state"
    monkeypatch.setenv("DF_DATA_DIR", str(target))
    monkeypatch.setenv("DF_OFFLINE", "1")
    monkeypatch.chdir(PROJECT_ROOT)
    return target


@pytest.fixture()
def api_client(data_dir: Path):
    # app.main owns the process-level store. Reloading after DF_DATA_DIR is set
    # gives every test an isolated, disposable runtime.
    import app.main

    main = importlib.reload(app.main)
    with TestClient(main.app) as client:
        yield client
