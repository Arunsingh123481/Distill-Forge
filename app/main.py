"""Distill Forge API and single-page conversational setup experience.

The control plane deliberately stays small and explicit: the browser gathers a
structured job specification, this module validates it against a curated model
catalog, and the injected pipeline performs data preparation, training,
evaluation, and export.  A successful ``ready`` state always points at files
that were produced by the real pipeline; there is no simulated model path.

Run locally with::

    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import importlib.util
import hashlib
import json
import os
import re
import threading
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from . import data_pipeline, eval_gate, schema_detect
from .jobs import Job, JobState, JobStore, Orchestrator, PipelineSteps


PROJECT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = PROJECT_DIR / "web"
BASE_DIR = Path(os.environ.get("DISTILL_FORGE_RUNS", str(PROJECT_DIR / "runs")))
MAX_UPLOAD_BYTES = int(os.environ.get("DISTILL_FORGE_MAX_UPLOAD_MB", "100")) * 1024 * 1024
MAX_RECORDS = int(os.environ.get("DISTILL_FORGE_MAX_RECORDS", "100000"))

MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "tiny": {
        "key": "tiny",
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "label": "Qwen 2.5 0.5B",
        "parameters_b": 0.5,
        "family": "Qwen 2.5",
        "license": "Apache-2.0",
        "qlora_vram_gb": 4,
        "cpu_ram_q4_gb": 2,
        "lora_parameters_per_rank": 549888,
        "best_for": "classification, extraction, and narrow assistants",
    },
    "compact": {
        "key": "compact",
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "label": "Qwen 2.5 1.5B",
        "parameters_b": 1.5,
        "family": "Qwen 2.5",
        "license": "Apache-2.0",
        "qlora_vram_gb": 6,
        "cpu_ram_q4_gb": 3,
        "lora_parameters_per_rank": 1154048,
        "best_for": "local chat, structured support, and tool selection",
        "recommended": True,
    },
    "small": {
        "key": "small",
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "label": "Qwen 2.5 3B",
        "parameters_b": 3.0,
        "family": "Qwen 2.5",
        "license": "Qwen Research",
        "qlora_vram_gb": 8,
        "cpu_ram_q4_gb": 5,
        "lora_parameters_per_rank": 1870848,
        "best_for": "balanced quality and laptop-friendly deployment",
    },
    "medium": {
        "key": "medium",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "label": "Qwen 2.5 7B",
        "parameters_b": 7.0,
        "family": "Qwen 2.5",
        "license": "Apache-2.0",
        "qlora_vram_gb": 14,
        "cpu_ram_q4_gb": 9,
        "lora_parameters_per_rank": 2523136,
        "best_for": "higher-quality support and domain reasoning",
    },
    "large": {
        "key": "large",
        "model_id": "Qwen/Qwen2.5-14B-Instruct",
        "label": "Qwen 2.5 14B",
        "parameters_b": 14.0,
        "family": "Qwen 2.5",
        "license": "Apache-2.0",
        "qlora_vram_gb": 24,
        "cpu_ram_q4_gb": 16,
        "lora_parameters_per_rank": 4300800,
        "best_for": "server deployment where quality matters more than size",
    },
}

TRAINING_PROFILES: dict[str, dict[str, Any]] = {
    "fast": {
        "key": "fast", "label": "Fast", "peft_mode": "qlora", "lora_r": 8,
        "epochs": 2.0, "max_seq_len": 1024,
        "description": "quick experiments with the smallest trainable footprint",
    },
    "balanced": {
        "key": "balanced", "label": "Balanced", "peft_mode": "qlora", "lora_r": 16,
        "epochs": 3.0, "max_seq_len": 2048,
        "description": "recommended starting point for most datasets",
    },
    "quality": {
        "key": "quality", "label": "High quality", "peft_mode": "qlora", "lora_r": 32,
        "epochs": 4.0, "max_seq_len": 4096,
        "description": "more adapter capacity and longer examples; needs more compute",
    },
}

SUPPORTED_FORMATS = {
    "adapter": {"id": "adapter", "label": "LoRA adapter ZIP", "runtime": "PEFT / Transformers"},
    "safetensors": {"id": "safetensors", "label": "Merged safetensors ZIP", "runtime": "vLLM / TGI"},
    "gguf:Q4_K_M": {"id": "gguf:Q4_K_M", "label": "GGUF Q4_K_M", "runtime": "llama.cpp / Ollama / LM Studio"},
    "gguf:Q5_K_M": {"id": "gguf:Q5_K_M", "label": "GGUF Q5_K_M", "runtime": "llama.cpp / Ollama / LM Studio"},
    "gguf:Q8_0": {"id": "gguf:Q8_0", "label": "GGUF Q8_0", "runtime": "llama.cpp / Ollama / LM Studio"},
}
SUPPORTED_MODES = {"sft", "kd", "grpo"}
SUPPORTED_PROVIDERS = {"dataset", "anthropic", "openai", "local_hf"}
SUPPORTED_PEFT = {"lora", "qlora"}
ALLOWED_LORA_RANKS = {4, 8, 16, 32, 64}
ALLOWED_CONTEXT_LENGTHS = {512, 1024, 2048, 4096}


app = FastAPI(
    title="Distill Forge",
    description="AI model-engineering platform for knowledge distillation and model specialization",
    version="1.0.0",
)

# Mount versioned API router
try:
    from .api.v1.endpoints import router as v1_router
    app.include_router(v1_router)
except ImportError:
    pass  # v1 endpoints have optional dependencies

cors_origins = [item.strip() for item in os.environ.get("DISTILL_FORGE_CORS_ORIGINS", "").split(",") if item.strip()]
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

store = JobStore(str(BASE_DIR / "jobs.db"))
_GPU_JOB_LOCK = threading.Lock()


def _package_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _system_capabilities() -> dict[str, Any]:
    packages = {name: _package_available(name) for name in ("torch", "transformers", "peft", "bitsandbytes")}
    cuda_available = False
    if packages["torch"]:
        try:
            import torch
            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    llama_dir = Path(os.environ.get("LLAMA_CPP_DIR", "")) if os.environ.get("LLAMA_CPP_DIR") else None
    llama_ready = bool(
        llama_dir
        and (llama_dir / "convert_hf_to_gguf.py").exists()
        and any((llama_dir / p).exists() for p in ("build/bin/llama-quantize", "build/bin/llama-quantize.exe", "build/bin/Release/llama-quantize.exe", "llama-quantize", "llama-quantize.exe"))
    )
    openai_base_url = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
    openai_configured = bool(
        os.environ.get("OPENAI_API_KEY")
        or (openai_base_url and openai_base_url != "https://api.openai.com/v1")
    )
    return {
        "mode": "single-user-local",
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "max_records": MAX_RECORDS,
        "packages": packages,
        "cuda_available": cuda_available,
        "training_ready": all(packages[name] for name in ("torch", "transformers", "peft", "bitsandbytes")) and cuda_available,
        "lora_training_ready": all(packages[name] for name in ("torch", "transformers", "peft")),
        "qlora_training_ready": all(packages[name] for name in ("torch", "transformers", "peft", "bitsandbytes")) and cuda_available,
        "gguf_export_ready": llama_ready,
        "teacher_providers": {
            "dataset": True,
            "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "openai": openai_configured,
            "local_hf": packages["transformers"] and cuda_available,
        },
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    """Return both rich metadata and the original key -> model mapping."""
    return {
        "students": {key: item["model_id"] for key, item in MODEL_CATALOG.items()},
        "catalog": list(MODEL_CATALOG.values()),
        "profiles": list(TRAINING_PROFILES.values()),
        "formats": list(SUPPORTED_FORMATS.values()),
        "distillation_modes": [
            {
                "id": "sft",
                "label": "Response distillation (recommended)",
                "description": "Fine-tune on teacher answers already in JSON, or generate answers through a teacher API.",
            },
            {
                "id": "kd",
                "label": "Logit KD (advanced)",
                "description": "Requires open teacher weights and an exactly compatible tokenizer family.",
            },
        ],
    }


@app.get("/api/system")
def system_capabilities() -> dict[str, Any]:
    return _system_capabilities()


@app.get("/api/hardware")
def get_hardware_legacy() -> dict[str, Any]:
    from .planner.hardware import detect_hardware
    return detect_hardware().to_dict()


@app.post("/api/hardware/estimate")
def estimate_hardware_legacy(payload: dict[str, Any]) -> dict[str, Any]:
    from .planner.hardware import estimate_training_resources
    params_b = float(payload.get("model_params_b", payload.get("params", 0.5)))
    peft = str(payload.get("peft_mode", payload.get("peft", "qlora")))
    method = str(payload.get("method", "sft"))
    return estimate_training_resources(model_params_b=params_b, peft_mode=peft, method=method).to_dict()


async def _read_upload(file: UploadFile) -> bytes:
    if file.filename and not file.filename.lower().endswith(".json"):
        raise HTTPException(400, "upload must be a .json file")
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"dataset exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit")
        chunks.append(chunk)
    if not chunks:
        raise HTTPException(400, "dataset is empty")
    return b"".join(chunks)


def _parse_payload(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise HTTPException(400, "dataset must be UTF-8 encoded JSON") from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}") from exc


def _validation_summary(payload: Any) -> dict[str, Any]:
    candidate_records = payload
    if isinstance(payload, dict):
        candidate_records = next(
            (payload[key] for key in ("data", "records", "examples") if isinstance(payload.get(key), list)),
            payload,
        )
    if isinstance(candidate_records, list) and len(candidate_records) > MAX_RECORDS:
        raise HTTPException(413, f"dataset exceeds the {MAX_RECORDS:,}-record limit")
    report = schema_detect.detect(payload)
    shape_counts = Counter(record["shape"] for record in report.records)
    train_records: list[dict] = []
    validation_records: list[dict] = []
    pipeline_stats: dict[str, Any] = {}
    if report.records:
        train_records, validation_records, stats = data_pipeline.build_dataset(report.records)
        pipeline_stats = asdict(stats)

    warnings: list[str] = []
    if report.errors:
        warnings.append(f"{len(report.errors)} invalid row(s) will be excluded; review the row errors before training.")
    if len(shape_counts) > 1:
        warnings.append("Mixed valid JSON shapes were detected; every valid row will be normalized and retained.")
    if report.needs_teacher_generation:
        warnings.append("Some prompts do not contain teacher answers; a configured teacher provider is required.")
    if report.valid and report.valid < 20:
        warnings.append("This is a very small dataset. The result will be experimental and may overfit.")
    if report.valid and not train_records:
        warnings.append("Every schema-valid row was removed by length or duplicate filtering; no training job can be created.")
    if report.valid and not validation_records:
        warnings.append("There are too few unique records for a held-out split; evaluation will be a training-data smoke test only.")

    sensitive_counts = _sensitive_data_counts(report.records)
    if any(sensitive_counts.values()):
        warnings.append("Possible personal data or secrets were detected. Review and redact the source before sending prompts to an external teacher.")

    return {
        "dataset_shape": report.dataset_shape.value,
        "shape_counts": dict(shape_counts),
        "total": report.total,
        "valid": report.valid,
        "invalid": len(report.errors),
        "needs_teacher_generation": report.needs_teacher_generation,
        "errors": [asdict(error) for error in report.errors[:50]],
        "inconsistent": report.inconsistent,
        "train_records": len(train_records),
        "validation_records": len(validation_records),
        "pipeline_stats": pipeline_stats,
        "sensitive_data": sensitive_counts,
        "warnings": warnings,
    }


def _sensitive_data_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    def strings(value: Any):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for child in value.values():
                yield from strings(child)
        elif isinstance(value, list):
            for child in value:
                yield from strings(child)

    text = "\n".join(part for record in records for part in strings(record.get("data")))
    return {
        "email_like": len(re.findall(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", text, re.IGNORECASE)),
        "api_key_like": len(re.findall(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16})\b", text)),
        "private_key_block": len(re.findall(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", text)),
    }


@app.post("/api/datasets/validate")
async def validate_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await _read_upload(file)
    return _validation_summary(_parse_payload(raw))


def _parse_formats(value: str) -> list[str]:
    formats = list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    if not formats:
        raise HTTPException(400, "choose at least one export format")
    invalid = [item for item in formats if item not in SUPPORTED_FORMATS]
    if invalid:
        raise HTTPException(400, f"unsupported export format(s): {', '.join(invalid)}")
    return formats


def _validate_job_config(
    *, student_size: str, mode: str, teacher_provider: str, teacher_model: str,
    peft_mode: str, lora_r: int, epochs: float, max_seq_len: int,
    terms_accepted: bool, task: str,
) -> None:
    if student_size not in MODEL_CATALOG:
        raise HTTPException(400, "choose a student from the curated model catalog")
    if mode not in SUPPORTED_MODES:
        raise HTTPException(400, "mode must be 'sft', 'kd', or 'grpo'")
    if teacher_provider not in SUPPORTED_PROVIDERS:
        raise HTTPException(400, "unsupported teacher provider")
    if mode == "kd" and (teacher_provider != "local_hf" or not teacher_model.strip()):
        raise HTTPException(400, "logit KD requires an open local teacher model ID")
    if peft_mode not in SUPPORTED_PEFT:
        raise HTTPException(400, "tuning method must be LoRA or QLoRA")
    if lora_r not in ALLOWED_LORA_RANKS:
        raise HTTPException(400, f"LoRA rank must be one of {sorted(ALLOWED_LORA_RANKS)}")
    if not 1.0 <= epochs <= 10.0:
        raise HTTPException(400, "epochs must be between 1 and 10")
    if max_seq_len not in ALLOWED_CONTEXT_LENGTHS:
        raise HTTPException(400, f"context length must be one of {sorted(ALLOWED_CONTEXT_LENGTHS)}")
    if not terms_accepted:
        raise HTTPException(400, "confirm that you may use the dataset, student base, and teacher outputs")
    if not task.strip() or len(task.strip()) > 120:
        raise HTTPException(400, "describe the task in 1–120 characters")


def _ensure_runtime_ready(*, formats: list[str], peft_mode: str, mode: str, teacher_provider: str, needs_teacher: bool) -> None:
    capabilities = _system_capabilities()
    packages = capabilities["packages"]
    missing = [name for name in ("torch", "transformers", "peft") if not packages[name]]
    if missing:
        raise HTTPException(503, f"training worker is missing: {', '.join(missing)}; install requirements.txt")
    if peft_mode == "qlora" and (not packages["bitsandbytes"] or not capabilities["cuda_available"]):
        raise HTTPException(503, "QLoRA requires bitsandbytes and a CUDA GPU; choose LoRA or configure the GPU worker")
    if mode == "kd" and not capabilities["cuda_available"]:
        raise HTTPException(503, "logit KD requires a CUDA GPU that can hold both teacher and student")
    if any(item.startswith("gguf:") for item in formats) and not capabilities["gguf_export_ready"]:
        raise HTTPException(503, "GGUF export is not ready; configure a built LLAMA_CPP_DIR or choose adapter/safetensors")
    if needs_teacher and not capabilities["teacher_providers"].get(teacher_provider, False):
        raise HTTPException(503, f"teacher provider '{teacher_provider}' is not configured on the server")


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    student_size: str = Form("compact"),
    mode: str = Form("sft"),
    teacher_provider: str = Form("dataset"),
    teacher_model: str = Form(""),
    formats: str = Form("adapter,gguf:Q4_K_M"),
    task: str = Form("domain assistant"),
    peft_mode: str = Form("qlora"),
    lora_r: int = Form(16),
    epochs: float = Form(3.0),
    max_seq_len: int = Form(2048),
    terms_accepted: bool = Form(False),
    hf_token: str = Form(""),
) -> dict[str, Any]:
    if hf_token.strip():
        os.environ["HF_TOKEN"] = hf_token.strip()
        try:
            from huggingface_hub import login
            login(token=hf_token.strip())
        except ImportError:
            pass
    selected_formats = _parse_formats(formats)
    _validate_job_config(
        student_size=student_size,
        mode=mode,
        teacher_provider=teacher_provider,
        teacher_model=teacher_model,
        peft_mode=peft_mode,
        lora_r=lora_r,
        epochs=epochs,
        max_seq_len=max_seq_len,
        terms_accepted=terms_accepted,
        task=task,
    )
    raw = await _read_upload(file)
    payload = _parse_payload(raw)
    summary = _validation_summary(payload)
    if summary["valid"] == 0:
        first_error = summary["errors"][0]["reason"] if summary["errors"] else "no supported records"
        raise HTTPException(400, f"dataset has no usable records: {first_error}")
    if summary["train_records"] == 0:
        raise HTTPException(400, "dataset has no trainable rows after length and duplicate filtering")
    if summary["needs_teacher_generation"] and teacher_provider == "dataset":
        raise HTTPException(400, "prompt-only rows need an Anthropic, OpenAI-compatible, or local teacher")
    if summary["needs_teacher_generation"] and not teacher_model.strip():
        raise HTTPException(400, "enter the exact teacher model ID for prompt-only rows")
    _ensure_runtime_ready(
        formats=selected_formats,
        peft_mode=peft_mode,
        mode=mode,
        teacher_provider=teacher_provider,
        needs_teacher=summary["needs_teacher_generation"],
    )

    catalog_item = MODEL_CATALOG[student_size]
    config = {
        "student_key": student_size,
        "student_model": catalog_item["model_id"],
        "student_parameters_b": catalog_item["parameters_b"],
        "student_license": catalog_item["license"],
        "mode": mode,
        "teacher_provider": teacher_provider,
        "teacher_model": teacher_model.strip() or "teacher outputs in uploaded JSON",
        "formats": selected_formats,
        "task": task.strip(),
        "peft_mode": peft_mode,
        "lora_r": lora_r,
        "epochs": epochs,
        "max_seq_len": max_seq_len,
        "dataset_summary": summary,
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
    }
    job = store.create(config)
    run_dir = BASE_DIR / job.id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "upload.json").write_bytes(raw)
    (run_dir / "job_spec.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    _launch(job.id, run_dir)
    return {"job_id": job.id, "state": job.state.value, "dataset": summary}


def _launch(job_id: str, run_dir: Path) -> None:
    def worker() -> None:
        # One local GPU job at a time prevents accidental overcommit. Jobs
        # waiting for the lock remain in the uploaded/queued state.
        with _GPU_JOB_LOCK:
            Orchestrator(store, _build_steps(run_dir)).run(job_id)

    threading.Thread(target=worker, name=f"distill-{job_id[:8]}", daemon=True).start()


def _artifact_items(job: Job) -> list[dict[str, Any]]:
    items = []
    for artifact_id, raw_path in job.artifacts.items():
        path = Path(raw_path)
        if path.is_file():
            items.append({
                "id": artifact_id,
                "filename": path.name,
                "size_bytes": path.stat().st_size,
                "download_url": f"/api/jobs/{job.id}/download?format={artifact_id}",
            })
    return items


def _public_error(error: str | None) -> str | None:
    if not error:
        return None
    # jobs.py retains a short traceback for the local operator; the browser
    # receives only the useful first line, never filesystem paths or secrets.
    return error.splitlines()[0][:500]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return {
        "id": job.id,
        "state": job.state.value,
        "error": _public_error(job.error),
        "artifacts": _artifact_items(job),
        "updated_at": job.updated_at,
        "config": {
            key: job.config.get(key)
            for key in ("task", "student_key", "student_model", "student_parameters_b", "mode", "peft_mode", "lora_r", "epochs", "max_seq_len", "formats", "parameter_counts", "evaluation")
            if key in job.config
        },
    }


@app.get("/api/jobs/{job_id}/download")
def download(job_id: str, format: str) -> FileResponse:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    if job.state != JobState.READY:
        raise HTTPException(409, "job is not ready")
    raw_path = job.artifacts.get(format)
    if not raw_path:
        raise HTTPException(404, "artifact not found")
    path = Path(raw_path)
    if not path.is_file():
        raise HTTPException(404, "artifact file is missing")
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _teacher_client(job: Job):
    from .teacher_client import AnthropicTeacherClient, LocalHFTeacherClient, OpenAICompatibleTeacherClient

    provider = job.config["teacher_provider"]
    model = job.config["teacher_model"]
    if provider == "anthropic":
        return AnthropicTeacherClient(model=model)
    if provider == "openai":
        return OpenAICompatibleTeacherClient(
            model=model,
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    if provider == "local_hf":
        return LocalHFTeacherClient(model_path=model)
    raise ValueError("the uploaded prompts need a configured teacher provider")


def _fill_teacher_answers(path: Path, client: Any) -> int:
    from .teacher_client import ChatPrompt

    rows = _read_jsonl(path)
    pending_indexes: list[int] = []
    prompts: list[ChatPrompt] = []
    for index, row in enumerate(rows):
        messages = row["messages"]
        if any(message["role"] == "assistant" for message in messages):
            continue
        user_turns = [message["content"] for message in messages if message["role"] == "user"]
        if not user_turns:
            raise ValueError(f"row {index} has no user prompt")
        system_turn = next((message["content"] for message in messages if message["role"] == "system"), None)
        pending_indexes.append(index)
        prompts.append(ChatPrompt(user=user_turns[-1], system=system_turn))

    if not prompts:
        return 0
    answers: list[str] = []
    for offset in range(0, len(prompts), 64):
        answers.extend(client.generate_batch(prompts[offset:offset + 64]))
    if len(answers) != len(prompts):
        raise RuntimeError("teacher returned an incomplete batch")
    for row_index, answer in zip(pending_indexes, answers):
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError(f"teacher returned an empty answer for row {row_index}")
        rows[row_index]["messages"].append({"role": "assistant", "content": answer.strip()})
    data_pipeline.write_jsonl(path, [row["messages"] for row in rows])
    return len(answers)


def _generate_evaluation_samples(base_model: str, adapter_dir: Path, source: Path, limit: int = 8) -> list[str]:
    return eval_gate.generate_adapter_samples(
        base_model=base_model,
        adapter_dir=str(adapter_dir),
        jsonl_path=str(source),
        limit=limit,
    )


def _artifact_key(path: Path) -> str:
    lower = path.name.lower()
    if path.suffix.lower() == ".gguf":
        match = re.search(r"(q\d(?:_[a-z0-9]+)+|f16)\.gguf$", lower)
        return match.group(1).upper() if match else path.stem
    if "adapter" in lower and path.suffix.lower() == ".zip":
        return "adapter"
    if "safetensor" in lower and path.suffix.lower() == ".zip":
        return "safetensors"
    if "manifest" in lower:
        return "manifest"
    return path.stem


def _build_steps(run_dir: Path) -> PipelineSteps:
    def validate(job: Job, jstore: JobStore) -> None:
        payload = json.loads((run_dir / "upload.json").read_text(encoding="utf-8-sig"))
        report = schema_detect.detect(payload)
        if report.valid == 0:
            raise ValueError(f"no usable records: {[error.reason for error in report.errors[:3]]}")
        train_rows, val_rows, stats = data_pipeline.build_dataset(report.records)
        if not train_rows:
            raise ValueError("all valid rows were removed by length or duplicate filters")
        data_pipeline.write_jsonl(run_dir / "train.jsonl", train_rows)
        data_pipeline.write_jsonl(run_dir / "val.jsonl", val_rows)
        detection = {
            **_validation_summary(payload),
            "pipeline_stats": asdict(stats),
        }
        _write_json(run_dir / "detection_report.json", detection)
        jstore.update(
            job.id,
            config={**job.config, "needs_teacher": report.needs_teacher_generation, "dataset_summary": detection},
        )

    def generate_teacher_data(job: Job, jstore: JobStore) -> None:
        if not job.config.get("needs_teacher"):
            return
        client = _teacher_client(job)
        generated = _fill_teacher_answers(run_dir / "train.jsonl", client)
        generated += _fill_teacher_answers(run_dir / "val.jsonl", client)
        jstore.update(job.id, config={**job.config, "teacher_answers_generated": generated})

    def train_step(job: Job, jstore: JobStore) -> None:
        from . import train as train_mod

        config = train_mod.TrainConfig(
            student_model=job.config["student_model"],
            train_jsonl=str(run_dir / "train.jsonl"),
            val_jsonl=str(run_dir / "val.jsonl"),
            output_dir=str(run_dir / "adapter"),
            mode=job.config["mode"],
            teacher_model=job.config["teacher_model"] if job.config["mode"] == "kd" else None,
            peft_mode=job.config["peft_mode"],
            lora_r=job.config["lora_r"],
            lora_alpha=job.config["lora_r"] * 2,
            max_seq_len=job.config["max_seq_len"],
            num_train_epochs=job.config["epochs"],
        )
        train_mod.run(config)
        metrics_path = run_dir / "training_metrics.json"
        if metrics_path.exists():
            training_metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
            jstore.update(
                job.id,
                config={**job.config, "parameter_counts": training_metadata.get("parameter_counts", {})},
            )

    def evaluate(job: Job, jstore: JobStore) -> None:
        validation_rows = _read_jsonl(run_dir / "val.jsonl")
        source = run_dir / "val.jsonl" if validation_rows else run_dir / "train.jsonl"
        outputs = _generate_evaluation_samples(job.config["student_model"], run_dir / "adapter", source)
        report = eval_gate.run_heuristic_gate(outputs)
        result = {
            "passed": report.passed,
            "validated": bool(validation_rows),
            "scope": "held_out" if validation_rows else "training_smoke_only",
            "sample_count": len(outputs),
            "metrics": report.metrics,
            "reasons": report.reasons,
            "note": None if validation_rows else "Dataset was too small for a held-out split; run a larger independent evaluation before deployment.",
        }
        _write_json(run_dir / "evaluation.json", result)
        jstore.update(job.id, config={**job.config, "evaluation": result})
        if not report.passed:
            raise ValueError(f"generated-output gate failed: {report.reasons}")

    def export_step(job: Job, jstore: JobStore) -> None:
        from . import export_gguf

        exported = export_gguf.export(
            base_model=job.config["student_model"],
            adapter_dir=str(run_dir / "adapter"),
            work_dir=str(run_dir),
            out_dir=str(run_dir / "export"),
            formats=job.config["formats"],
            llama_cpp_dir=os.environ.get("LLAMA_CPP_DIR"),
            teacher_label=job.config.get("teacher_model", "uploaded teacher outputs"),
            task=job.config.get("task", "domain assistant"),
        )
        if hasattr(exported, "as_job_artifacts"):
            artifacts = exported.as_job_artifacts()
        elif isinstance(exported, dict):
            artifacts = {str(key): str(path) for key, path in exported.items()}
        else:
            artifacts = {_artifact_key(Path(path)): str(path) for path in exported}
        evaluation_path = run_dir / "evaluation.json"
        detection_path = run_dir / "detection_report.json"
        training_metrics_path = run_dir / "training_metrics.json"
        if evaluation_path.exists():
            artifacts["evaluation"] = str(evaluation_path)
        if detection_path.exists():
            artifacts["dataset-report"] = str(detection_path)
        if training_metrics_path.exists():
            artifacts["training-metrics"] = str(training_metrics_path)
        provenance_path = run_dir / "export" / "PROVENANCE.json"
        provenance = {
            "task": job.config.get("task"),
            "student_model": job.config.get("student_model"),
            "student_license": job.config.get("student_license"),
            "teacher": job.config.get("teacher_model"),
            "teacher_provider": job.config.get("teacher_provider"),
            "dataset_sha256": job.config.get("dataset_sha256"),
            "training": {
                key: job.config.get(key)
                for key in ("mode", "peft_mode", "lora_r", "epochs", "max_seq_len")
            },
            "evaluation": job.config.get("evaluation"),
            "artifacts": {},
            "notice": (
                "Exports remain subject to the base model license, dataset rights, "
                "and the teacher provider's current terms. This record is provenance, not legal advice."
            ),
        }
        for artifact_id, raw_path in artifacts.items():
            artifact_path = Path(raw_path)
            if artifact_path.is_file():
                digest = hashlib.sha256()
                with artifact_path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                provenance["artifacts"][artifact_id] = {
                    "filename": artifact_path.name,
                    "size_bytes": artifact_path.stat().st_size,
                    "sha256": digest.hexdigest(),
                }
        _write_json(provenance_path, provenance)
        artifacts["provenance"] = str(provenance_path)
        jstore.update(job.id, artifacts=artifacts)

    return PipelineSteps(
        validate=validate,
        generate_teacher_data=generate_teacher_data,
        train=train_step,
        evaluate=evaluate,
        export=export_step,
    )


@app.get("/", include_in_schema=False)
def web_index() -> FileResponse:
    workspace_path = WEB_DIR / "workspace.html"
    if workspace_path.exists():
        return FileResponse(workspace_path, media_type="text/html")
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.get("/workspace", include_in_schema=False)
@app.get("/workspace.html", include_in_schema=False)
def web_workspace() -> FileResponse:
    workspace_path = WEB_DIR / "workspace.html"
    if workspace_path.exists():
        return FileResponse(workspace_path, media_type="text/html")
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.get("/index.html", include_in_schema=False)
def web_index_alias() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.get("/chat.html", include_in_schema=False)
def web_chat_alias() -> FileResponse:
    return FileResponse(WEB_DIR / "chat.html", media_type="text/html")

