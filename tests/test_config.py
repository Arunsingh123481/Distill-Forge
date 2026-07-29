"""Tests for the configuration module."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import AppConfig, load_config, DatabaseConfig, StorageConfig


def test_default_config():
    config = AppConfig()
    assert config.app_name == "Distill Forge"
    assert config.version == "1.0.0"
    assert config.debug is False
    assert config.database.url.startswith("sqlite")
    assert config.storage.max_upload_mb == 100
    assert config.storage.max_records == 100_000


def test_storage_max_upload_bytes():
    config = StorageConfig(max_upload_mb=50)
    assert config.max_upload_bytes == 50 * 1024 * 1024


def test_load_config_from_env():
    # Set minimal env vars
    old_runs = os.environ.get("DISTILL_FORGE_RUNS")
    old_debug = os.environ.get("DISTILL_FORGE_DEBUG")
    try:
        os.environ["DISTILL_FORGE_RUNS"] = "./test_runs"
        os.environ["DISTILL_FORGE_DEBUG"] = "true"
        config = load_config()
        assert config.debug is True
        assert config.storage.runs_dir == "./test_runs"
    finally:
        if old_runs is not None:
            os.environ["DISTILL_FORGE_RUNS"] = old_runs
        else:
            os.environ.pop("DISTILL_FORGE_RUNS", None)
        if old_debug is not None:
            os.environ["DISTILL_FORGE_DEBUG"] = old_debug
        else:
            os.environ.pop("DISTILL_FORGE_DEBUG", None)


def test_config_cors_origins():
    config = AppConfig(security={"cors_origins": ["http://localhost:3000", "http://example.com"]})
    assert len(config.security.cors_origins) == 2


def test_database_config():
    config = DatabaseConfig(url="postgresql://localhost/test", echo=True)
    assert config.url == "postgresql://localhost/test"
    assert config.echo is True


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
