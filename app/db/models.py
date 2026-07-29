"""
db/models.py — SQLAlchemy ORM models for all Distill Forge entities.

Design principles:
- Large binary artifacts (model weights, datasets) are stored on disk;
  the DB holds references, checksums, and metadata only.
- JSON columns store flexible config/metadata that varies per method.
- All timestamps are UTC floats (time.time()) for SQLite compatibility.
- Foreign keys enforce referential integrity.
"""
from __future__ import annotations

import time
import uuid

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    Index,
)
from sqlalchemy.orm import DeclarativeBase, relationship


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> float:
    return time.time()


class Base(DeclarativeBase):
    pass


# ── Users & Workspaces ──────────────────────────────────────────────

class User(Base):
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=_uuid)
    username = Column(String(128), unique=True, nullable=False)
    email = Column(String(256), nullable=True)
    role = Column(String(32), default="admin")  # admin | operator | viewer
    created_at = Column(Float, default=_now)

    workspaces = relationship("Workspace", back_populates="owner")


class Workspace(Base):
    __tablename__ = "workspaces"

    id = Column(String(36), primary_key=True, default=_uuid)
    name = Column(String(256), nullable=False)
    owner_id = Column(String(36), ForeignKey("users.id"), nullable=True)
    created_at = Column(Float, default=_now)

    owner = relationship("User", back_populates="workspaces")


# ── Model Registry ──────────────────────────────────────────────────

class RegisteredModel(Base):
    __tablename__ = "registered_models"

    id = Column(String(36), primary_key=True, default=_uuid)
    display_name = Column(String(256), nullable=False)
    provider = Column(String(64), nullable=False)          # huggingface | local | gguf | ollama | openai_api | custom_api
    model_family = Column(String(64), nullable=True)       # qwen | llama | mistral | gemma | phi | deepseek
    model_id = Column(String(512), nullable=False)         # HF repo ID, local path, or API endpoint
    revision = Column(String(128), nullable=True)          # git commit / tag
    architecture = Column(String(128), nullable=True)
    parameter_count = Column(Float, nullable=True)         # billions
    context_length = Column(Integer, nullable=True)
    tokenizer_id = Column(String(512), nullable=True)
    precision = Column(String(32), nullable=True)          # fp32 | fp16 | bf16 | int8 | int4
    quantization_format = Column(String(64), nullable=True)
    license = Column(String(256), nullable=True)
    commercial_use = Column(Boolean, nullable=True)
    supported_methods = Column(Text, nullable=True)        # JSON array: ["sft","kd","grpo","dpo"]
    min_ram_gb = Column(Float, nullable=True)
    min_vram_gb = Column(Float, nullable=True)
    trust_remote_code = Column(Boolean, default=False)
    checksum = Column(String(128), nullable=True)
    validated = Column(Boolean, default=False)
    validation_error = Column(Text, nullable=True)
    created_at = Column(Float, default=_now)
    updated_at = Column(Float, default=_now, onupdate=_now)

    revisions = relationship("ModelRevision", back_populates="model")

    __table_args__ = (
        Index("ix_models_provider", "provider"),
        Index("ix_models_family", "model_family"),
    )


class ModelRevision(Base):
    __tablename__ = "model_revisions"

    id = Column(String(36), primary_key=True, default=_uuid)
    model_id = Column(String(36), ForeignKey("registered_models.id"), nullable=False)
    revision_tag = Column(String(128), nullable=False)
    checksum = Column(String(128), nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(Float, default=_now)

    model = relationship("RegisteredModel", back_populates="revisions")


# ── Datasets ────────────────────────────────────────────────────────

class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String(36), primary_key=True, default=_uuid)
    name = Column(String(256), nullable=False)
    source_type = Column(String(64), nullable=False)       # json | jsonl | csv | parquet | huggingface | text
    description = Column(Text, nullable=True)
    created_at = Column(Float, default=_now)

    versions = relationship("DatasetVersion", back_populates="dataset")


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"

    id = Column(String(36), primary_key=True, default=_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id"), nullable=False)
    version_number = Column(Integer, nullable=False)
    file_path = Column(String(1024), nullable=False)       # path to immutable JSONL snapshot
    record_count = Column(Integer, nullable=True)
    checksum = Column(String(128), nullable=True)
    schema_mapping = Column(Text, nullable=True)           # JSON: field mapping config
    quality_report = Column(Text, nullable=True)           # JSON: 10-dimension quality scores
    cleaning_config = Column(Text, nullable=True)          # JSON: cleaning ops applied
    provenance = Column(Text, nullable=True)               # JSON: teacher, generation params
    parent_version_id = Column(String(36), ForeignKey("dataset_versions.id"), nullable=True)
    created_at = Column(Float, default=_now)

    dataset = relationship("Dataset", back_populates="versions")
    cleaning_runs = relationship("CleaningRun", back_populates="dataset_version")

    __table_args__ = (
        Index("ix_dsv_dataset", "dataset_id"),
    )


class CleaningRun(Base):
    __tablename__ = "cleaning_runs"

    id = Column(String(36), primary_key=True, default=_uuid)
    dataset_version_id = Column(String(36), ForeignKey("dataset_versions.id"), nullable=False)
    operations = Column(Text, nullable=False)              # JSON array of ops applied
    records_before = Column(Integer, nullable=True)
    records_after = Column(Integer, nullable=True)
    removed_count = Column(Integer, nullable=True)
    removal_reasons = Column(Text, nullable=True)          # JSON breakdown
    started_at = Column(Float, default=_now)
    completed_at = Column(Float, nullable=True)

    dataset_version = relationship("DatasetVersion", back_populates="cleaning_runs")


# ── Training Recipes & Runs ─────────────────────────────────────────

class TrainingRecipe(Base):
    __tablename__ = "training_recipes"

    id = Column(String(36), primary_key=True, default=_uuid)
    name = Column(String(256), nullable=False)
    description = Column(Text, nullable=True)
    recipe_yaml = Column(Text, nullable=False)             # full YAML recipe content
    teacher_model_id = Column(String(36), ForeignKey("registered_models.id"), nullable=True)
    student_model_id = Column(String(36), ForeignKey("registered_models.id"), nullable=True)
    dataset_version_id = Column(String(36), ForeignKey("dataset_versions.id"), nullable=True)
    method = Column(String(64), nullable=False)            # sft | kd | grpo | dpo | response_distill
    config_json = Column(Text, nullable=True)              # JSON: full hyperparameter config
    created_at = Column(Float, default=_now)
    updated_at = Column(Float, default=_now, onupdate=_now)


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(String(36), primary_key=True, default=_uuid)
    recipe_id = Column(String(36), ForeignKey("training_recipes.id"), nullable=True)
    status = Column(String(32), default="queued")          # queued | validating | generating | training | evaluating | exporting | ready | failed | paused | cancelled
    teacher_model_id = Column(String(36), ForeignKey("registered_models.id"), nullable=True)
    student_model_id = Column(String(36), ForeignKey("registered_models.id"), nullable=True)
    dataset_version_id = Column(String(36), ForeignKey("dataset_versions.id"), nullable=True)
    method = Column(String(64), nullable=True)
    config_json = Column(Text, nullable=True)              # JSON: runtime config snapshot
    current_step = Column(Integer, default=0)
    total_steps = Column(Integer, nullable=True)
    current_loss = Column(Float, nullable=True)
    current_reward = Column(Float, nullable=True)
    current_lr = Column(Float, nullable=True)
    gpu_utilization = Column(Float, nullable=True)
    ram_usage_gb = Column(Float, nullable=True)
    vram_usage_gb = Column(Float, nullable=True)
    error = Column(Text, nullable=True)
    metrics_json = Column(Text, nullable=True)             # JSON: training metrics
    hardware_info = Column(Text, nullable=True)            # JSON: detected hardware
    random_seed = Column(Integer, nullable=True)
    git_commit = Column(String(64), nullable=True)
    parent_run_id = Column(String(36), ForeignKey("training_runs.id"), nullable=True)
    started_at = Column(Float, nullable=True)
    completed_at = Column(Float, nullable=True)
    created_at = Column(Float, default=_now)
    updated_at = Column(Float, default=_now, onupdate=_now)

    checkpoints = relationship("TrainingCheckpoint", back_populates="training_run")
    evaluations = relationship("EvaluationRun", back_populates="training_run")
    exports = relationship("ExportArtifact", back_populates="training_run")

    __table_args__ = (
        Index("ix_runs_status", "status"),
    )


class TrainingCheckpoint(Base):
    __tablename__ = "training_checkpoints"

    id = Column(String(36), primary_key=True, default=_uuid)
    training_run_id = Column(String(36), ForeignKey("training_runs.id"), nullable=False)
    step = Column(Integer, nullable=False)
    epoch = Column(Float, nullable=True)
    loss = Column(Float, nullable=True)
    path = Column(String(1024), nullable=False)
    size_bytes = Column(Integer, nullable=True)
    checksum = Column(String(128), nullable=True)
    created_at = Column(Float, default=_now)

    training_run = relationship("TrainingRun", back_populates="checkpoints")


# ── Evaluation ──────────────────────────────────────────────────────

class EvaluationSuite(Base):
    __tablename__ = "evaluation_suites"

    id = Column(String(36), primary_key=True, default=_uuid)
    name = Column(String(256), nullable=False)
    description = Column(Text, nullable=True)
    suite_type = Column(String(64), default="custom")      # standard | custom | domain
    config_json = Column(Text, nullable=True)              # JSON: benchmark config
    created_at = Column(Float, default=_now)


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id = Column(String(36), primary_key=True, default=_uuid)
    training_run_id = Column(String(36), ForeignKey("training_runs.id"), nullable=True)
    suite_id = Column(String(36), ForeignKey("evaluation_suites.id"), nullable=True)
    model_id = Column(String(36), ForeignKey("registered_models.id"), nullable=True)
    status = Column(String(32), default="pending")         # pending | running | completed | failed
    results_json = Column(Text, nullable=True)             # JSON: full evaluation results
    gate_passed = Column(Boolean, nullable=True)
    gate_config = Column(Text, nullable=True)              # JSON: regression gate thresholds
    started_at = Column(Float, nullable=True)
    completed_at = Column(Float, nullable=True)
    created_at = Column(Float, default=_now)

    training_run = relationship("TrainingRun", back_populates="evaluations")
    results = relationship("EvaluationResult", back_populates="evaluation_run")


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"

    id = Column(String(36), primary_key=True, default=_uuid)
    evaluation_run_id = Column(String(36), ForeignKey("evaluation_runs.id"), nullable=False)
    metric_name = Column(String(128), nullable=False)
    metric_value = Column(Float, nullable=True)
    details_json = Column(Text, nullable=True)
    created_at = Column(Float, default=_now)

    evaluation_run = relationship("EvaluationRun", back_populates="results")


class FailureRecord(Base):
    __tablename__ = "failure_records"

    id = Column(String(36), primary_key=True, default=_uuid)
    evaluation_run_id = Column(String(36), ForeignKey("evaluation_runs.id"), nullable=False)
    category = Column(String(64), nullable=False)          # missing_knowledge | hallucination | formatting | citation_failure | ...
    input_text = Column(Text, nullable=True)
    student_output = Column(Text, nullable=True)
    teacher_output = Column(Text, nullable=True)
    expected_output = Column(Text, nullable=True)
    judge_explanation = Column(Text, nullable=True)
    severity = Column(String(32), default="medium")        # low | medium | high | critical
    suggested_fix = Column(Text, nullable=True)
    created_at = Column(Float, default=_now)

    __table_args__ = (
        Index("ix_failures_category", "category"),
        Index("ix_failures_eval", "evaluation_run_id"),
    )


# ── Improvement Loop ───────────────────────────────────────────────

class ImprovementRun(Base):
    __tablename__ = "improvement_runs"

    id = Column(String(36), primary_key=True, default=_uuid)
    parent_training_run_id = Column(String(36), ForeignKey("training_runs.id"), nullable=False)
    status = Column(String(32), default="proposed")        # proposed | generating | reviewing | approved | training | completed | rejected
    iteration = Column(Integer, default=1)
    failure_categories = Column(Text, nullable=True)       # JSON: targeted categories
    generated_records = Column(Integer, default=0)
    max_records = Column(Integer, default=500)
    max_iterations = Column(Integer, default=5)
    dataset_version_id = Column(String(36), ForeignKey("dataset_versions.id"), nullable=True)
    child_run_id = Column(String(36), ForeignKey("training_runs.id"), nullable=True)
    improvement_delta = Column(Text, nullable=True)        # JSON: before/after metrics
    created_at = Column(Float, default=_now)
    updated_at = Column(Float, default=_now, onupdate=_now)


# ── Export & Deployment ─────────────────────────────────────────────

class ExportArtifact(Base):
    __tablename__ = "export_artifacts"

    id = Column(String(36), primary_key=True, default=_uuid)
    training_run_id = Column(String(36), ForeignKey("training_runs.id"), nullable=False)
    format = Column(String(64), nullable=False)            # adapter | safetensors | gguf | onnx | ollama | vllm
    file_path = Column(String(1024), nullable=False)
    file_size_bytes = Column(Integer, nullable=True)
    checksum = Column(String(128), nullable=True)
    model_card = Column(Text, nullable=True)               # Markdown model card
    inference_config = Column(Text, nullable=True)         # JSON: recommended settings
    smoke_test_passed = Column(Boolean, nullable=True)
    created_at = Column(Float, default=_now)

    training_run = relationship("TrainingRun", back_populates="exports")


class Deployment(Base):
    __tablename__ = "deployments"

    id = Column(String(36), primary_key=True, default=_uuid)
    export_artifact_id = Column(String(36), ForeignKey("export_artifacts.id"), nullable=False)
    target = Column(String(64), nullable=False)            # ollama | vllm | llama_cpp | hf_transformers | onnx_runtime | custom
    status = Column(String(32), default="pending")         # pending | deploying | active | shadow | inactive | rolled_back
    endpoint_url = Column(String(1024), nullable=True)
    health_status = Column(String(32), nullable=True)
    previous_deployment_id = Column(String(36), ForeignKey("deployments.id"), nullable=True)
    created_at = Column(Float, default=_now)
    updated_at = Column(Float, default=_now, onupdate=_now)


class VasisModelPackage(Base):
    __tablename__ = "vasis_model_packages"

    id = Column(String(36), primary_key=True, default=_uuid)
    export_artifact_id = Column(String(36), ForeignKey("export_artifacts.id"), nullable=False)
    package_version = Column(String(16), default="1.0")
    model_version = Column(String(32), nullable=False)
    display_name = Column(String(256), nullable=False)
    role = Column(String(64), nullable=False)              # router | query_rewrite | reasoning | coding | critic | judge | domain_expert
    runtime = Column(String(64), nullable=False)           # ollama | llama_cpp | vllm | hf_transformers | onnx_runtime
    artifact_path = Column(String(1024), nullable=False)
    context_length = Column(Integer, nullable=True)
    recommended_temperature = Column(Float, nullable=True)
    supported_tasks = Column(Text, nullable=True)          # JSON array
    hardware_requirements = Column(Text, nullable=True)    # JSON
    benchmark_summary = Column(Text, nullable=True)        # JSON
    training_lineage = Column(Text, nullable=True)         # JSON
    checksum = Column(String(128), nullable=True)
    status = Column(String(32), default="draft")           # draft | validated | shadow | active | rolled_back
    created_at = Column(Float, default=_now)
    updated_at = Column(Float, default=_now, onupdate=_now)

    __table_args__ = (
        Index("ix_vasis_role", "role"),
        Index("ix_vasis_status", "status"),
    )


# ── Hardware & Workers ──────────────────────────────────────────────

class HardwareWorker(Base):
    __tablename__ = "hardware_workers"

    id = Column(String(36), primary_key=True, default=_uuid)
    hostname = Column(String(256), nullable=False)
    os_info = Column(String(256), nullable=True)
    cpu_info = Column(String(256), nullable=True)
    ram_gb = Column(Float, nullable=True)
    gpu_model = Column(String(256), nullable=True)
    gpu_count = Column(Integer, default=0)
    vram_gb = Column(Float, nullable=True)
    cuda_version = Column(String(32), nullable=True)
    disk_free_gb = Column(Float, nullable=True)
    status = Column(String(32), default="available")       # available | busy | offline | error
    last_heartbeat = Column(Float, nullable=True)
    capabilities = Column(Text, nullable=True)             # JSON
    created_at = Column(Float, default=_now)


# ── Audit ───────────────────────────────────────────────────────────

class AuditEvent(Base):
    __tablename__ = "audit_events"

    id = Column(String(36), primary_key=True, default=_uuid)
    user_id = Column(String(36), ForeignKey("users.id"), nullable=True)
    action = Column(String(128), nullable=False)           # model.registered | run.started | deployment.activated | ...
    resource_type = Column(String(64), nullable=True)
    resource_id = Column(String(36), nullable=True)
    details_json = Column(Text, nullable=True)
    ip_address = Column(String(64), nullable=True)
    created_at = Column(Float, default=_now)

    __table_args__ = (
        Index("ix_audit_action", "action"),
        Index("ix_audit_resource", "resource_type", "resource_id"),
        Index("ix_audit_time", "created_at"),
    )
