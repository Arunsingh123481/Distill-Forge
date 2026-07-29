from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]


def test_main_workspace_is_the_root_document(api_client: TestClient) -> None:
    response = api_client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    page = response.text
    assert "DISTILL FORGE" in page
    assert "MODEL FOUNDRY" in page
    assert 'id="dataset-bay"' in page
    assert 'id="build-canvas"' in page
    assert 'id="live-rail"' in page


def test_linked_styles_and_scripts_are_real_assets(api_client: TestClient) -> None:
    index = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    asset_routes = re.findall(
        r"""(?:href|src)=["'](/[^"']+\.(?:css|js))["']""", index
    )
    assert asset_routes
    for route in asset_routes:
        response = api_client.get(route)
        assert response.status_code == 200, route
        assert "text/html" not in response.headers["content-type"], route
        assert not response.text.lstrip().lower().startswith("<!doctype html"), route


def test_frontend_is_one_workspace_not_a_wizard() -> None:
    index = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    styles = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    combined = "\n".join((index, styles, script)).lower()

    assert 'id="dataset-bay"' in index
    assert 'id="build-canvas"' in index
    assert 'id="live-rail"' in index
    assert 'id="dataset-file"' in index
    assert 'id="launch-job"' in index
    assert 'id="command-palette"' in index
    assert ".jsonl" in index
    assert "/wizard" not in combined
    assert "guided build" not in combined
    assert "step 1 of" not in combined


def test_frontend_calls_the_public_api_contract() -> None:
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    for endpoint in (
        "/api/health",
        "/api/system",
        "/api/overview",
        "/api/datasets",
        "/api/datasets/analyze",
        "/api/recipes/recommend",
        "/api/jobs",
        "/api/models",
        "/api/events",
    ):
        assert endpoint in script
    assert "/cancel" in script
    assert "execution_mode" in script
    assert '"validate"' in script or "'validate'" in script
    assert '"train"' in script or "'train'" in script
