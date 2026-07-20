"""FastAPI contract smoke test for the API-only dependency profile.

Run with a Python environment containing ``requirements-api.txt``.  This file
is intentionally not named ``test_*.py`` so the dependency-free unit-test loop
can continue to run without FastAPI installed.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    with tempfile.TemporaryDirectory() as run_dir:
        os.environ["DISTILL_FORGE_RUNS"] = run_dir
        os.environ["DISTILL_FORGE_MAX_RECORDS"] = "2"

        from app.main import app

        client = TestClient(app)

        for path in ("/", "/index.html", "/chat.html", "/api/models", "/api/system"):
            response = client.get(path)
            assert response.status_code == 200, (path, response.status_code, response.text)

        sample = json.dumps([
            {"instruction": "Say hello", "output": "Hello!"},
        ]).encode("utf-8")
        files = {"file": ("sample.json", sample, "application/json")}
        validation = client.post("/api/datasets/validate", files=files, data={"task": "chat"})
        assert validation.status_code == 200, validation.text
        report = validation.json()
        assert report["valid"] == 1, report
        assert report["dataset_shape"] == "alpaca", report
        assert report["invalid"] == 0, report

        too_many = json.dumps([
            {"prompt": "one"},
            {"prompt": "two"},
            {"prompt": "three"},
        ]).encode("utf-8")
        limited = client.post(
            "/api/datasets/validate",
            files={"file": ("too-many.json", too_many, "application/json")},
            data={"task": "chat"},
        )
        assert limited.status_code == 413, limited.text

        filtered_sample = json.dumps([{"prompt": "x"}]).encode("utf-8")
        filtered_files = {
            "file": ("filtered.json", filtered_sample, "application/json"),
        }
        filtered_validation = client.post(
            "/api/datasets/validate",
            files=filtered_files,
            data={"task": "chat"},
        )
        assert filtered_validation.status_code == 200, filtered_validation.text
        assert filtered_validation.json()["valid"] == 1, filtered_validation.json()
        assert filtered_validation.json()["train_records"] == 0, filtered_validation.json()
        filtered_job = client.post(
            "/api/jobs",
            files=filtered_files,
            data={
                "task": "chat",
                "student_size": "compact",
                "mode": "sft",
                "teacher_provider": "dataset",
                "teacher_model": "",
                "formats": "adapter",
                "peft_mode": "qlora",
                "lora_r": "16",
                "epochs": "3",
                "max_seq_len": "512",
                "terms_accepted": "true",
            },
        )
        assert filtered_job.status_code == 400, filtered_job.text
        assert "no trainable rows" in filtered_job.json()["detail"], filtered_job.json()

        rejected = client.post(
            "/api/jobs",
            files=files,
            data={
                "task": "chat",
                "student_size": "compact",
                "mode": "sft",
                "teacher_provider": "dataset",
                "teacher_model": "",
                "formats": "adapter,gguf:Q4_K_M",
                "peft_mode": "qlora",
                "lora_r": "16",
                "epochs": "3",
                "max_seq_len": "512",
                "terms_accepted": "true",
            },
        )
        assert rejected.status_code == 503, rejected.text
        assert "detail" in rejected.json(), rejected.json()

        print("ok  5 public pages/API routes")
        print("ok  JSON validation and normalized schema response")
        print("ok  dataset record limit returns HTTP 413")
        print("ok  post-filter empty datasets are rejected before queuing")
        print("ok  unavailable training/export runtime returns HTTP 503 before queuing")


if __name__ == "__main__":
    main()
