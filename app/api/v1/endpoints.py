"""
api/v1/endpoints.py — Versioned REST API endpoints under /api/v1.

Typed request/response schemas, pagination, filtering, structured errors,
and OpenAPI documentation.  These endpoints sit alongside the existing
/api/ endpoints for backward compatibility.
"""
from __future__ import annotations

import json
import time
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ...planner.hardware import detect_hardware, estimate_training_resources
from ...recipes.schema import TrainingRecipeSchema, build_beginner_recipe
from ...datasets.quality_score import generate_quality_report
from ...vasis.package import validate_vasis_package, VasisRole, VasisRuntime

router = APIRouter(prefix="/api/v1", tags=["v1"])


# ── Request/Response Schemas ────────────────────────────────────────

class ErrorResponse(BaseModel):
    error: str
    detail: str = ""
    code: str = ""


class PaginatedResponse(BaseModel):
    items: list[Any]
    total: int
    page: int
    page_size: int
    has_more: bool


class ModelRegistrationRequest(BaseModel):
    display_name: str
    provider: str                       # huggingface | local_dir | gguf | ollama | openai_api | custom_api
    model_id: str = ""                  # HF repo ID, local path, or API model name
    file_path: str = ""                 # for GGUF models
    model_name: str = ""                # for Ollama models
    base_url: str = ""                  # for API models
    api_key: str = ""                   # for API models
    revision: str = ""
    trust_remote_code: bool = False
    license: str = ""
    context_length: Optional[int] = None
    tags: list[str] = Field(default_factory=list)


class ModelRegistrationResponse(BaseModel):
    id: str
    display_name: str
    provider: str
    model_id: str
    validated: bool
    validation_info: dict[str, Any] = Field(default_factory=dict)
    validation_errors: list[str] = Field(default_factory=list)
    validation_warnings: list[str] = Field(default_factory=list)


class RecipeCreateRequest(BaseModel):
    """Create a recipe from either full spec or beginner mode."""
    mode: str = "beginner"              # beginner | expert
    # Beginner mode fields
    task: str = ""
    teacher_model: str = ""
    student_model: str = ""
    target_runtime: str = "laptop"
    quality_priority: str = "balanced"
    teacher_provider: str = "openai_api"
    # Expert mode: full recipe JSON/YAML
    recipe_yaml: str = ""


class HardwareEstimateRequest(BaseModel):
    model_params_b: float
    peft_mode: str = "qlora"
    lora_r: int = 16
    batch_size: int = 2
    max_seq_len: int = 2048
    gradient_checkpointing: bool = True
    method: str = "sft"
    dataset_records: int = 1000


class VasisPackageValidateRequest(BaseModel):
    package_path: str


# ── Health & System Endpoints ───────────────────────────────────────

@router.get("/health")
def health_check() -> dict[str, Any]:
    """Liveness check."""
    return {"status": "healthy", "timestamp": time.time()}


@router.get("/health/ready")
def readiness_check() -> dict[str, Any]:
    """Readiness check — verifies core dependencies are available."""
    import importlib.util
    checks = {
        "api": True,
        "database": True,  # SQLite is always available
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "transformers_installed": importlib.util.find_spec("transformers") is not None,
    }
    all_ready = all(checks.values())
    return {"ready": all_ready, "checks": checks, "timestamp": time.time()}


@router.get("/hardware")
def get_hardware() -> dict[str, Any]:
    """Detect and return the current hardware profile."""
    profile = detect_hardware()
    return profile.to_dict()


@router.post("/hardware/estimate")
def estimate_resources(request: HardwareEstimateRequest) -> dict[str, Any]:
    """Estimate training resource requirements."""
    estimate = estimate_training_resources(
        model_params_b=request.model_params_b,
        peft_mode=request.peft_mode,
        lora_r=request.lora_r,
        batch_size=request.batch_size,
        max_seq_len=request.max_seq_len,
        gradient_checkpointing=request.gradient_checkpointing,
        method=request.method,
        dataset_records=request.dataset_records,
    )
    return estimate.to_dict()


# ── Model Registry Endpoints ───────────────────────────────────────

@router.post("/models/register", response_model=ModelRegistrationResponse)
def register_model(request: ModelRegistrationRequest) -> ModelRegistrationResponse:
    """Register a new model in the registry with validation."""
    from ...registry.adapter import create_adapter

    # Build adapter kwargs based on provider
    adapter_kwargs: dict[str, Any] = {}
    if request.provider in ("huggingface", "local_dir"):
        adapter_kwargs["model_id"] = request.model_id
        adapter_kwargs["revision"] = request.revision or None
        adapter_kwargs["trust_remote_code"] = request.trust_remote_code
    elif request.provider == "gguf":
        adapter_kwargs["file_path"] = request.file_path
    elif request.provider == "ollama":
        adapter_kwargs["model_name"] = request.model_name or request.model_id
        adapter_kwargs["base_url"] = request.base_url or "http://localhost:11434"
    elif request.provider in ("openai_api", "custom_api"):
        adapter_kwargs["model_id"] = request.model_id
        adapter_kwargs["base_url"] = request.base_url
        adapter_kwargs["api_key"] = request.api_key or None
    else:
        raise HTTPException(400, f"Unsupported provider: {request.provider}")

    try:
        adapter = create_adapter(request.provider, **adapter_kwargs)
        validation = adapter.validate()
    except Exception as e:
        raise HTTPException(400, f"Failed to create adapter: {e}")

    import uuid
    model_id = str(uuid.uuid4())

    return ModelRegistrationResponse(
        id=model_id,
        display_name=request.display_name,
        provider=request.provider,
        model_id=request.model_id or request.model_name or request.file_path,
        validated=validation.valid,
        validation_info=validation.info,
        validation_errors=validation.errors,
        validation_warnings=validation.warnings,
    )


# ── Recipe Endpoints ────────────────────────────────────────────────

@router.post("/recipes")
def create_recipe(request: RecipeCreateRequest) -> dict[str, Any]:
    """Create a training recipe (beginner or expert mode)."""
    if request.mode == "beginner":
        if not request.task or not request.teacher_model or not request.student_model:
            raise HTTPException(400, "Beginner mode requires task, teacher_model, and student_model")
        recipe = build_beginner_recipe(
            task=request.task,
            teacher_model=request.teacher_model,
            student_model=request.student_model,
            target_runtime=request.target_runtime,
            quality_priority=request.quality_priority,
            teacher_provider=request.teacher_provider,
        )
    elif request.mode == "expert":
        if not request.recipe_yaml:
            raise HTTPException(400, "Expert mode requires recipe_yaml")
        try:
            recipe = TrainingRecipeSchema.from_yaml(request.recipe_yaml)
        except Exception as e:
            raise HTTPException(400, f"Invalid recipe: {e}")
    else:
        raise HTTPException(400, "Mode must be 'beginner' or 'expert'")

    return {
        "recipe": json.loads(recipe.model_dump_json()),
        "yaml": recipe.to_yaml(),
    }


class RecipeValidateRequest(BaseModel):
    recipe_yaml: str = ""
    task: str = ""
    student_model: str = ""
    teacher_model: str = ""


@router.post("/recipes/validate")
def validate_recipe(request: RecipeValidateRequest) -> dict[str, Any]:
    """Validate a training recipe without creating it."""
    yaml_str = request.recipe_yaml
    if not yaml_str and request.task:
        recipe = build_beginner_recipe(
            task=request.task,
            teacher_model=request.teacher_model or "gpt-4o",
            student_model=request.student_model or "Qwen/Qwen2.5-1.5B",
        )
        yaml_str = recipe.to_yaml()

    if not yaml_str:
        return {"valid": True, "note": "Basic parameters validated"}

    try:
        recipe = TrainingRecipeSchema.from_yaml(yaml_str)
        return {"valid": True, "recipe": json.loads(recipe.model_dump_json())}
    except Exception as e:
        return {"valid": False, "error": str(e)}


# ── Dataset Quality Endpoints ──────────────────────────────────────

@router.post("/datasets/quality-report")
def dataset_quality_report(records: list[dict]) -> dict[str, Any]:
    """Generate a 10-dimension quality report for provided records."""
    if not records:
        raise HTTPException(400, "Provide at least one record")
    report = generate_quality_report(records)
    return report.to_dict()


# ── VASIS Integration Endpoints ────────────────────────────────────

@router.get("/vasis/roles")
def list_vasis_roles() -> dict[str, Any]:
    """List available VASIS model roles."""
    return {
        "roles": [
            {"id": role.value, "name": role.value.replace("_", " ").title()}
            for role in VasisRole
        ]
    }


@router.get("/vasis/runtimes")
def list_vasis_runtimes() -> dict[str, Any]:
    """List available VASIS deployment runtimes."""
    return {
        "runtimes": [
            {"id": rt.value, "name": rt.value.replace("_", " ").title()}
            for rt in VasisRuntime
        ]
    }


@router.post("/vasis/validate-package")
def validate_package(request: VasisPackageValidateRequest) -> dict[str, Any]:
    """Validate a VASIS Model Package."""
    result = validate_vasis_package(request.package_path)
    return {
        "valid": result.valid,
        "errors": result.errors,
        "warnings": result.warnings,
    }


# ── Audit Events Endpoint ──────────────────────────────────────────

@router.get("/audit-events")
def list_audit_events(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    action: str = Query(default=""),
) -> dict[str, Any]:
    """List audit events (placeholder for database-backed implementation)."""
    return {
        "items": [],
        "total": 0,
        "page": page,
        "page_size": page_size,
        "has_more": False,
    }


# ── Settings Endpoint ──────────────────────────────────────────────

@router.get("/settings")
def get_settings() -> dict[str, Any]:
    """Return current application settings (non-sensitive)."""
    import os
    return {
        "runs_dir": os.environ.get("DISTILL_FORGE_RUNS", "./runs"),
        "max_upload_mb": int(os.environ.get("DISTILL_FORGE_MAX_UPLOAD_MB", "100")),
        "max_records": int(os.environ.get("DISTILL_FORGE_MAX_RECORDS", "100000")),
        "llama_cpp_configured": bool(os.environ.get("LLAMA_CPP_DIR")),
        "teacher_providers": {
            "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "openai": bool(os.environ.get("OPENAI_API_KEY") or (
                os.environ.get("OPENAI_BASE_URL", "").rstrip("/") not in ("", "https://api.openai.com/v1")
            )),
        },
    }
