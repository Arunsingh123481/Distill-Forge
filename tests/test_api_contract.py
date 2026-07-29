from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient


SAMPLE_RECORDS = [
    {
        "instruction": "How do I reset my password?",
        "output": "Open account settings, choose Reset password, and follow the email link.",
    },
    {
        "messages": [
            {"role": "system", "content": "Answer software support questions."},
            {"role": "user", "content": "Where can I export diagnostic logs?"},
            {
                "role": "assistant",
                "content": "Open Settings, choose Diagnostics, then select Export logs.",
            },
        ]
    },
]


def create_dataset(client: TestClient, name: str = "Support checks") -> dict:
    response = client.post(
        "/api/datasets",
        json={
            "name": name,
            "filename": "support-checks.json",
            "records": SAMPLE_RECORDS,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def wait_for_terminal_job(
    client: TestClient, job_id: str, timeout_seconds: float = 5.0
) -> dict:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_seconds}s")


def test_health_and_system_contract(
    api_client: TestClient, data_dir: Path
) -> None:
    health_response = api_client.get("/api/health")
    assert health_response.status_code == 200
    health = health_response.json()
    assert health["status"] == "ok"
    assert health["app"] == "Distill Forge"
    assert health["version"]
    datetime.fromisoformat(health["time"])

    system_response = api_client.get("/api/system")
    assert system_response.status_code == 200
    system = system_response.json()
    assert system["status"] == "ready"
    assert Path(system["data_dir"]).resolve() == data_dir.resolve()
    assert system["runtime"]["python"]
    assert system["hardware"]["cpu_count"] >= 1
    for capability in (
        "validate",
        "lora_training",
        "cuda",
        "offline_model_loading",
    ):
        assert isinstance(system["capabilities"][capability], bool)
    assert system["capabilities"]["validate"] is True


def test_dataset_create_list_fetch_and_delete(
    api_client: TestClient, data_dir: Path
) -> None:
    dataset = create_dataset(api_client)
    dataset_id = dataset["id"]

    assert dataset_id.startswith("ds_")
    assert dataset["record_count"] == 2
    assert dataset["valid_count"] == 2
    assert dataset["invalid_count"] == 0
    assert dataset["fields"] == ["prompt", "response"]
    assert 0 <= dataset["quality"]["quality_score"] <= 100
    assert len(dataset["preview"]) == 2

    listing = api_client.get("/api/datasets")
    assert listing.status_code == 200
    assert listing.json()["count"] == 1
    assert listing.json()["items"][0]["id"] == dataset_id

    fetched = api_client.get(f"/api/datasets/{dataset_id}")
    assert fetched.status_code == 200
    assert fetched.json()["fingerprint"] == dataset["fingerprint"]
    assert (data_dir / "datasets" / f"{dataset_id}.jsonl").is_file()

    deleted = api_client.delete(f"/api/datasets/{dataset_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert api_client.get(f"/api/datasets/{dataset_id}").status_code == 404
    assert not (data_dir / "datasets" / f"{dataset_id}.jsonl").exists()


def test_jsonl_upload_analysis_is_persisted(api_client: TestClient) -> None:
    payload = "\n".join(json.dumps(record) for record in SAMPLE_RECORDS).encode()
    response = api_client.post(
        "/api/datasets/analyze",
        data={"name": "Uploaded support set", "persist": "true"},
        files={"file": ("support.jsonl", payload, "application/x-ndjson")},
    )
    assert response.status_code == 201, response.text
    dataset = response.json()
    assert dataset["name"] == "Uploaded support set"
    assert dataset["format"] == "jsonl"
    assert dataset["valid_count"] == 2
    assert dataset["invalid_count"] == 0
    assert api_client.get(f"/api/datasets/{dataset['id']}").status_code == 200


def test_validate_job_plans_without_claiming_training(
    api_client: TestClient,
) -> None:
    dataset = create_dataset(api_client, "Validation-only support set")

    recommendation_response = api_client.post(
        "/api/recipes/recommend",
        json={
            "dataset_id": dataset["id"],
            "goal": "Build a concise software support assistant",
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "execution_mode": "validate",
            "epochs": 1,
            "rank": 4,
            "max_seq_length": 512,
        },
    )
    assert recommendation_response.status_code == 200
    recommendation = recommendation_response.json()
    assert recommendation["ready"] is True
    assert recommendation["recipe"]["execution_mode"] == "validate"
    assert recommendation["recipe"]["local_files_only"] is True
    assert recommendation["reasoning"]

    create_response = api_client.post(
        "/api/jobs",
        json={
            "name": "Contract validation",
            "dataset_id": dataset["id"],
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "execution_mode": "validate",
            "recipe": recommendation["recipe"],
        },
    )
    assert create_response.status_code == 202, create_response.text
    submitted = create_response.json()
    assert submitted["execution_mode"] == "validate"
    assert submitted["status"] in {"queued", "running", "completed"}

    completed = wait_for_terminal_job(api_client, submitted["id"])
    assert completed["status"] == "completed", completed.get("error")
    assert completed["progress"] == 100
    assert completed["result"]["mode"] == "validation_only"
    assert completed["result"]["trained"] is False
    assert completed["artifacts"] == []
    assert any(stage["name"] == "preflight" for stage in completed["stages"])
    assert all(stage["status"] != "failed" for stage in completed["stages"])

    jobs = api_client.get("/api/jobs").json()
    assert jobs["count"] == 1
    assert jobs["items"][0]["id"] == submitted["id"]

    events = api_client.get("/api/events").json()
    assert events["count"] >= 3
    assert any(event["type"] == "job.completed" for event in events["items"])


def test_train_mode_requires_explicit_rights_confirmation(
    api_client: TestClient,
) -> None:
    dataset = create_dataset(api_client, "Rights gate support set")
    response = api_client.post(
        "/api/jobs",
        json={
            "dataset_id": dataset["id"],
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "execution_mode": "train",
            "rights_confirmed": False,
        },
    )
    assert response.status_code == 403
    assert "rights confirmation" in response.json()["detail"].lower()


def test_overview_reports_persisted_counts(api_client: TestClient) -> None:
    create_dataset(api_client)
    response = api_client.get("/api/overview")
    assert response.status_code == 200
    overview = response.json()
    assert overview["stats"]["datasets"] == 1
    assert overview["stats"]["records"] == 2
    assert overview["stats"]["jobs"] == 0
    assert len(overview["recent_datasets"]) == 1
