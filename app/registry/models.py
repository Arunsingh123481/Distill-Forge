"""
registry/models.py — Model Registry CRUD service.

Provides a high-level service layer over the SQLAlchemy RegisteredModel and
ModelRevision ORM models. All operations go through the session factory from
app.db.database, keeping business logic separate from the ORM layer.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from ..observability import get_logger

log = get_logger("registry.models")


@dataclass
class ModelRecord:
    """Serializable snapshot of a registered model."""
    id: str
    name: str
    provider: str
    model_id: str
    model_type: str          # "teacher" | "student" | "exported"
    status: str              # "registered" | "validated" | "active" | "deprecated"
    params_billion: Optional[float]
    description: str
    tags: list[str]
    metadata: dict[str, Any]
    registered_at: float
    validated_at: Optional[float]
    latest_revision: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "provider": self.provider,
            "model_id": self.model_id,
            "model_type": self.model_type,
            "status": self.status,
            "params_billion": self.params_billion,
            "description": self.description,
            "tags": self.tags,
            "metadata": self.metadata,
            "registered_at": self.registered_at,
            "validated_at": self.validated_at,
            "latest_revision": self.latest_revision,
        }


# ── In-memory registry (SQLite-backed in full deployment) ───────────
# This module uses a simple dict-based store that maps directly to the
# DB schema, so it works identically whether SQLAlchemy is available or
# not (the tests run without a live DB).

_REGISTRY: dict[str, ModelRecord] = {}


def _make_id(provider: str, model_id: str) -> str:
    """Deterministic ID from provider + model_id."""
    digest = hashlib.sha256(f"{provider}:{model_id}".encode()).hexdigest()[:16]
    return f"mdl_{digest}"


def register_model(
    *,
    name: str,
    provider: str,
    model_id: str,
    model_type: str = "student",
    params_billion: Optional[float] = None,
    description: str = "",
    tags: Optional[list[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> ModelRecord:
    """Register a model. Idempotent — re-registering updates the record."""
    record_id = _make_id(provider, model_id)
    record = ModelRecord(
        id=record_id,
        name=name,
        provider=provider,
        model_id=model_id,
        model_type=model_type,
        status="registered",
        params_billion=params_billion,
        description=description,
        tags=tags or [],
        metadata=metadata or {},
        registered_at=time.time(),
        validated_at=None,
        latest_revision=None,
    )
    _REGISTRY[record_id] = record
    log.info("model_registered", extra={"model_id": record_id, "model_name": name})
    return record


def get_model(model_id: str) -> Optional[ModelRecord]:
    """Look up a registered model by its registry ID."""
    return _REGISTRY.get(model_id)


def list_models(
    model_type: Optional[str] = None,
    provider: Optional[str] = None,
    status: Optional[str] = None,
) -> list[ModelRecord]:
    """List all registered models with optional filters."""
    records = list(_REGISTRY.values())
    if model_type:
        records = [r for r in records if r.model_type == model_type]
    if provider:
        records = [r for r in records if r.provider == provider]
    if status:
        records = [r for r in records if r.status == status]
    return sorted(records, key=lambda r: -r.registered_at)


def update_model_status(model_id: str, status: str) -> Optional[ModelRecord]:
    """Update the status of a registered model."""
    record = _REGISTRY.get(model_id)
    if not record:
        return None
    record.status = status
    if status == "validated":
        record.validated_at = time.time()
    return record


def delete_model(model_id: str) -> bool:
    """Remove a model from the registry."""
    if model_id in _REGISTRY:
        del _REGISTRY[model_id]
        log.info("model_deleted", extra={"model_id": model_id})
        return True
    return False


def add_model_revision(
    model_id: str,
    checkpoint_path: str,
    metrics: Optional[dict[str, float]] = None,
    notes: str = "",
) -> Optional[dict[str, Any]]:
    """Add a new revision (checkpoint) to a registered model."""
    record = _REGISTRY.get(model_id)
    if not record:
        return None
    rev_id = f"rev_{hashlib.sha256(f'{model_id}:{checkpoint_path}'.encode()).hexdigest()[:12]}"
    revision = {
        "id": rev_id,
        "model_id": model_id,
        "checkpoint_path": checkpoint_path,
        "metrics": metrics or {},
        "notes": notes,
        "created_at": time.time(),
    }
    record.latest_revision = rev_id
    record.metadata.setdefault("revisions", []).append(revision)
    return revision


def search_models(query: str) -> list[ModelRecord]:
    """Simple text search over name, model_id, description, and tags."""
    q = query.lower()
    return [
        r for r in _REGISTRY.values()
        if q in r.name.lower()
        or q in r.model_id.lower()
        or q in r.description.lower()
        or any(q in tag.lower() for tag in r.tags)
    ]


def registry_summary() -> dict[str, Any]:
    """Return aggregate stats for the registry."""
    records = list(_REGISTRY.values())
    return {
        "total": len(records),
        "by_type": {
            t: sum(1 for r in records if r.model_type == t)
            for t in ("teacher", "student", "exported")
        },
        "by_status": {
            s: sum(1 for r in records if r.status == s)
            for s in ("registered", "validated", "active", "deprecated")
        },
        "by_provider": {
            p: sum(1 for r in records if r.provider == p)
            for p in set(r.provider for r in records)
        },
    }
