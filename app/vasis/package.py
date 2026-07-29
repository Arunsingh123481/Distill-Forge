"""
vasis/package.py — VASIS Model Package creation and validation.

Creates versioned model packages for deployment into VASIS AI with
full metadata, training lineage, benchmark summaries, and checksums.

The VASIS integration is deliberately separate from the core training
engine so Distill Forge remains useful independently.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from ..observability import get_logger

log = get_logger("vasis.package")


class VasisRole(str, Enum):
    ROUTER = "router"
    QUERY_REWRITE = "query_rewrite"
    RETRIEVAL_SUPPORT = "retrieval_support"
    SCIENTIFIC_REASONING = "scientific_reasoning"
    CODING = "coding"
    CITATION_VERIFICATION = "citation_verification"
    CRITIC = "critic"
    DATASET_GENERATION = "dataset_generation"
    DOMAIN_EXPERT = "domain_expert"
    JUDGE = "judge"


class VasisRuntime(str, Enum):
    OLLAMA = "ollama"
    LLAMA_CPP = "llama_cpp"
    VLLM = "vllm"
    HF_TRANSFORMERS = "hf_transformers"
    ONNX_RUNTIME = "onnx_runtime"
    OPENAI_COMPATIBLE = "openai_compatible"
    CUSTOM = "custom"


@dataclass
class VasisHardwareRequirements:
    minimum_ram_gb: int = 8
    recommended_vram_gb: int = 4
    minimum_disk_gb: int = 5


@dataclass
class VasisModelPackageSpec:
    """The complete VASIS Model Package specification."""
    package_version: str = "1.0"
    model_id: str = ""
    model_version: str = "1.0.0"
    display_name: str = ""
    role: str = VasisRole.DOMAIN_EXPERT.value
    runtime: str = VasisRuntime.OLLAMA.value
    artifact_path: str = ""
    tokenizer_path: Optional[str] = None
    context_length: int = 8192
    recommended_temperature: float = 0.2
    supported_tasks: list[str] = field(default_factory=list)
    hardware_requirements: VasisHardwareRequirements = field(default_factory=VasisHardwareRequirements)
    benchmark_summary: dict[str, Any] = field(default_factory=dict)
    training_lineage: dict[str, Any] = field(default_factory=dict)
    checksum: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "package_version": self.package_version,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "display_name": self.display_name,
            "role": self.role,
            "runtime": self.runtime,
            "artifact_path": self.artifact_path,
            "tokenizer_path": self.tokenizer_path,
            "context_length": self.context_length,
            "recommended_temperature": self.recommended_temperature,
            "supported_tasks": self.supported_tasks,
            "hardware_requirements": {
                "minimum_ram_gb": self.hardware_requirements.minimum_ram_gb,
                "recommended_vram_gb": self.hardware_requirements.recommended_vram_gb,
                "minimum_disk_gb": self.hardware_requirements.minimum_disk_gb,
            },
            "benchmark_summary": self.benchmark_summary,
            "training_lineage": self.training_lineage,
            "checksum": self.checksum,
            "created_at": self.created_at,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


@dataclass
class PackageValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 checksum without loading entire file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_vasis_package(
    *,
    artifact_path: str,
    display_name: str,
    role: str,
    runtime: str = "ollama",
    model_version: str = "1.0.0",
    context_length: int = 8192,
    recommended_temperature: float = 0.2,
    supported_tasks: list[str] | None = None,
    hardware_requirements: dict[str, int] | None = None,
    benchmark_summary: dict[str, Any] | None = None,
    training_lineage: dict[str, Any] | None = None,
    output_dir: str | None = None,
) -> tuple[VasisModelPackageSpec, Path]:
    """Create a VASIS Model Package from an exported model artifact.

    Returns the package specification and the path to the saved JSON.
    """
    artifact = Path(artifact_path)
    if not artifact.exists():
        raise FileNotFoundError(f"Artifact not found: {artifact_path}")

    # Compute checksum
    checksum = f"sha256-{_sha256_file(artifact)}"

    hw_req = VasisHardwareRequirements()
    if hardware_requirements:
        hw_req.minimum_ram_gb = hardware_requirements.get("minimum_ram_gb", 8)
        hw_req.recommended_vram_gb = hardware_requirements.get("recommended_vram_gb", 4)
        hw_req.minimum_disk_gb = hardware_requirements.get("minimum_disk_gb", 5)

    model_id = f"distill-forge-{display_name.lower().replace(' ', '-')}"

    package = VasisModelPackageSpec(
        model_id=model_id,
        model_version=model_version,
        display_name=display_name,
        role=role,
        runtime=runtime,
        artifact_path=str(artifact.name),
        context_length=context_length,
        recommended_temperature=recommended_temperature,
        supported_tasks=supported_tasks or [],
        hardware_requirements=hw_req,
        benchmark_summary=benchmark_summary or {},
        training_lineage=training_lineage or {},
        checksum=checksum,
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )

    # Save the package JSON
    out_dir = Path(output_dir) if output_dir else artifact.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    package_path = out_dir / f"{model_id}-vasis-package.json"
    package_path.write_text(package.to_json(), encoding="utf-8")
    log.info(f"Created VASIS package: {package_path}")

    return package, package_path


def validate_vasis_package(package_path: str) -> PackageValidationResult:
    """Validate a VASIS Model Package JSON file."""
    errors = []
    warnings = []

    path = Path(package_path)
    if not path.exists():
        return PackageValidationResult(valid=False, errors=[f"Package file not found: {package_path}"])

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return PackageValidationResult(valid=False, errors=[f"Invalid JSON: {e}"])

    # Required fields
    required = ["model_id", "display_name", "role", "runtime", "artifact_path", "checksum"]
    for field_name in required:
        if not data.get(field_name):
            errors.append(f"Missing required field: {field_name}")

    # Validate role
    valid_roles = [r.value for r in VasisRole]
    if data.get("role") and data["role"] not in valid_roles:
        warnings.append(f"Non-standard role: {data['role']}. Standard roles: {valid_roles}")

    # Validate runtime
    valid_runtimes = [r.value for r in VasisRuntime]
    if data.get("runtime") and data["runtime"] not in valid_runtimes:
        warnings.append(f"Non-standard runtime: {data['runtime']}")

    # Validate artifact exists
    artifact_path = data.get("artifact_path", "")
    if artifact_path:
        # Check relative to package directory
        full_path = path.parent / artifact_path
        if not full_path.exists():
            warnings.append(f"Artifact file not found at: {full_path}")

    # Validate checksum format
    checksum = data.get("checksum", "")
    if checksum and not checksum.startswith("sha256-"):
        warnings.append("Checksum should be in format: sha256-<hex>")

    # Check benchmark summary
    if not data.get("benchmark_summary"):
        warnings.append("No benchmark summary provided — model quality is not evaluated")

    return PackageValidationResult(valid=not errors, errors=errors, warnings=warnings)
