from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from . import __version__
from .catalog import models_payload, system_payload
from .datasets import (
    MAX_UPLOAD_BYTES,
    DatasetError,
    analyze_records,
    create_dataset,
    normalize_records,
    parse_dataset,
)
from .jobs import JobManager, TERMINAL_STATUSES
from .recipes import recommend_recipe
from .schemas import DatasetCreate, JobCreate, RecipeRequest
from .store import JsonStore, utc_now

PROJECT_ROOT = Path(__file__).resolve().parents[1]
configured_data_dir = os.environ.get("DF_DATA_DIR")
DATA_DIR = (
    Path(configured_data_dir).expanduser()
    if configured_data_dir
    else PROJECT_ROOT / "var"
)
if not DATA_DIR.is_absolute():
    DATA_DIR = (PROJECT_ROOT / DATA_DIR).resolve()
else:
    DATA_DIR = DATA_DIR.resolve()

store = JsonStore(DATA_DIR)
store.recover_interrupted_jobs()
jobs = JobManager(store)

app = FastAPI(
    title="Distill Forge API",
    summary="Local-first dataset validation and optional LoRA training.",
    version=__version__,
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1",
        "http://localhost",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", tags=["system"])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "app": "Distill Forge",
        "version": __version__,
        "time": utc_now(),
    }


@app.get("/api/system", tags=["system"])
def system() -> dict[str, Any]:
    return system_payload(DATA_DIR)


@app.get("/api/overview", tags=["system"])
def overview() -> dict[str, Any]:
    state = store.read()
    datasets = sorted(
        state["datasets"].values(), key=lambda item: item["created_at"], reverse=True
    )
    job_items = sorted(
        state["jobs"].values(), key=lambda item: item["created_at"], reverse=True
    )
    return {
        "stats": {
            "datasets": len(datasets),
            "records": sum(int(item.get("valid_count") or 0) for item in datasets),
            "jobs": len(job_items),
            "running": sum(
                1
                for item in job_items
                if item["status"] in {"queued", "running", "cancelling"}
            ),
            "completed": sum(1 for item in job_items if item["status"] == "completed"),
            "failed": sum(1 for item in job_items if item["status"] == "failed"),
        },
        "recent_jobs": job_items[:6],
        "recent_datasets": datasets[:6],
    }


@app.get("/api/models", tags=["models"])
def list_models() -> dict[str, Any]:
    items = models_payload()
    return {"items": items, "count": len(items)}


@app.get("/api/datasets", tags=["datasets"])
def list_datasets() -> dict[str, Any]:
    state = store.read()
    items = sorted(
        state["datasets"].values(), key=lambda item: item["created_at"], reverse=True
    )
    return {"items": items, "count": len(items)}


@app.get("/api/datasets/{dataset_id}", tags=["datasets"])
def get_dataset(dataset_id: str) -> dict[str, Any]:
    dataset = store.read()["datasets"].get(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return dataset


@app.post("/api/datasets", status_code=201, tags=["datasets"])
def add_dataset(payload: DatasetCreate) -> dict[str, Any]:
    try:
        return create_dataset(
            store,
            name=payload.name,
            filename=payload.filename,
            source_format="json",
            raw_records=payload.records,
        )
    except DatasetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/datasets/analyze", status_code=201, tags=["datasets"])
async def analyze_dataset(
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    persist: bool = Form(default=True),
) -> dict[str, Any]:
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    filename = file.filename or "dataset.json"
    try:
        raw_records, source_format = parse_dataset(raw, filename)
        if persist:
            return create_dataset(
                store,
                name=name or Path(filename).stem,
                filename=filename,
                source_format=source_format,
                raw_records=raw_records,
            )
        normalized, issues = normalize_records(raw_records)
        if not normalized:
            raise DatasetError("No trainable prompt/response pairs were found.")
        analysis = analyze_records(
            normalized, total_count=len(raw_records), issues=issues
        )
        return {
            "id": None,
            "name": name or Path(filename).stem,
            "filename": Path(filename).name,
            "format": source_format,
            "record_count": len(raw_records),
            "valid_count": len(normalized),
            "invalid_count": len(raw_records) - len(normalized),
            "fields": ["prompt", "response"],
            "quality": analysis,
            "preview": [
                {"prompt": row["prompt"][:300], "response": row["response"][:300]}
                for row in normalized[:3]
            ],
            "persisted": False,
        }
    except DatasetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        await file.close()


@app.delete("/api/datasets/{dataset_id}", tags=["datasets"])
def delete_dataset(dataset_id: str) -> dict[str, Any]:
    state = store.read()
    dataset = state["datasets"].get(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    active = [
        job
        for job in state["jobs"].values()
        if job["dataset_id"] == dataset_id and job["status"] not in TERMINAL_STATUSES
    ]
    if active:
        raise HTTPException(
            status_code=409,
            detail="Cancel the active job before deleting this dataset.",
        )

    def mutate(current: dict[str, Any]) -> dict[str, Any] | None:
        return current["datasets"].pop(dataset_id, None)

    removed = store.update(mutate)
    store.remove_records(dataset_id)
    store.add_event(
        "dataset.deleted",
        f"Dataset “{dataset['name']}” was deleted.",
        entity_id=dataset_id,
    )
    return {"deleted": True, "dataset": removed}


@app.post("/api/recipes/recommend", tags=["recipes"])
def recipe_recommendation(payload: RecipeRequest) -> dict[str, Any]:
    dataset = None
    if payload.dataset_id:
        dataset = store.read()["datasets"].get(payload.dataset_id)
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found.")
    recommendation = recommend_recipe(
        dataset=dataset,
        goal=payload.goal,
        requested_model=payload.model_id,
        execution_mode=payload.execution_mode,
        epochs=payload.epochs,
        rank=payload.rank,
        max_seq_length=payload.max_seq_length,
        local_files_only=payload.offline,
    )
    if payload.deployment_target:
        recommendation["recipe"]["deployment_target"] = payload.deployment_target
    if payload.priority:
        recommendation["recipe"]["priority"] = payload.priority
    return recommendation


@app.get("/api/jobs", tags=["jobs"])
def list_jobs(
    status: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    items = list(store.read()["jobs"].values())
    if status:
        items = [job for job in items if job["status"] == status]
    items.sort(key=lambda item: item["created_at"], reverse=True)
    items = items[:limit]
    return {"items": items, "count": len(items)}


@app.post("/api/jobs", status_code=202, tags=["jobs"])
def create_job(payload: JobCreate) -> dict[str, Any]:
    dataset = store.read()["datasets"].get(payload.dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    supported_ids = {item["id"] for item in models_payload()}
    if payload.model_id not in supported_ids:
        raise HTTPException(status_code=422, detail="Unsupported model_id.")
    if payload.execution_mode == "train" and not payload.rights_confirmed:
        raise HTTPException(
            status_code=403,
            detail="Train mode requires explicit dataset and model rights confirmation.",
        )
    overrides = dict(payload.recipe)
    if payload.method is not None:
        overrides["method"] = payload.method
    if payload.lora_rank is not None:
        overrides["rank"] = payload.lora_rank
    if payload.epochs is not None:
        overrides["epochs"] = payload.epochs
    if payload.max_seq_length is not None:
        overrides["max_seq_length"] = payload.max_seq_length
    if payload.deployment_target is not None:
        overrides["deployment_target"] = payload.deployment_target
    if payload.offline is not None:
        overrides["local_files_only"] = payload.offline
    return jobs.create(
        dataset=dataset,
        model_id=payload.model_id,
        execution_mode=payload.execution_mode,
        name=payload.name,
        overrides=overrides,
        rights_confirmed=payload.rights_confirmed,
    )


@app.get("/api/jobs/{job_id}", tags=["jobs"])
def get_job(job_id: str) -> dict[str, Any]:
    job = store.read()["jobs"].get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.post("/api/jobs/{job_id}/cancel", tags=["jobs"])
def cancel_job(job_id: str) -> dict[str, Any]:
    job = jobs.cancel(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get("/api/jobs/{job_id}/artifacts/{artifact_name}", tags=["jobs"])
def download_artifact(job_id: str, artifact_name: str) -> FileResponse:
    job = store.read()["jobs"].get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    artifact = next(
        (item for item in job.get("artifacts", []) if item["name"] == artifact_name),
        None,
    )
    if not artifact:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    path = (DATA_DIR / artifact["path"]).resolve()
    artifacts_root = store.artifacts_dir.resolve()
    try:
        path.relative_to(artifacts_root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Artifact not found.") from exc
    if not path.is_file():
        raise HTTPException(status_code=410, detail="Artifact file is no longer available.")
    return FileResponse(path, filename=artifact["name"], media_type="application/zip")


@app.get("/api/events", tags=["events"])
def list_events(
    limit: int = Query(default=100, ge=1, le=500),
    event_type: str | None = Query(default=None),
) -> dict[str, Any]:
    items = store.read()["events"]
    if event_type:
        items = [event for event in items if event["type"] == event_type]
    items = sorted(items, key=lambda item: item["created_at"], reverse=True)[:limit]
    return {"items": items, "count": len(items)}


@app.exception_handler(413)
async def payload_too_large(_request: Any, _exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=413, content={"detail": "The upload is too large."})


WEB_DIR = PROJECT_ROOT / "web"


@app.get("/", include_in_schema=False)
def frontend_root() -> Any:
    index = WEB_DIR / "index.html"
    if index.is_file():
        return FileResponse(index)
    return {
        "app": "Distill Forge",
        "version": __version__,
        "message": "The API is running. Add web/index.html to serve the interface.",
        "docs": "/api/docs",
    }


@app.get("/{asset_path:path}", include_in_schema=False)
def frontend_asset(asset_path: str) -> Any:
    if asset_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found.")
    web_root = WEB_DIR.resolve()
    candidate = (WEB_DIR / asset_path).resolve()
    try:
        candidate.relative_to(web_root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="File not found.") from exc
    if candidate.is_file():
        return FileResponse(candidate)
    index = WEB_DIR / "index.html"
    if index.is_file():
        return FileResponse(index)
    raise HTTPException(status_code=404, detail="File not found.")
