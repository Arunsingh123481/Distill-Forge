from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_windows_launcher_is_project_local_and_order_independent() -> None:
    launcher = (ROOT / "start_distill_forge.bat").read_text(
        encoding="utf-8"
    )
    lowered = launcher.lower()

    assert r".venv\scripts\python.exe" in lowered
    assert "app.main:app" in lowered
    assert "--no-browser" in lowered
    assert "--offline" in lowered
    assert "--with-training" in lowered
    assert ":parse_args" in lowered
    assert lowered.index(":parse_args") < lowered.index("creating project-local")
    assert "http://%df_open_host%:%df_port%/" in lowered
    assert "requirements-training.txt" in lowered
    assert (
        r"%userprofile%\.cache\codex-runtimes\codex-primary-runtime"
        r"\dependencies\python\python.exe"
    ) in lowered
