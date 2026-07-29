"""
config.py — Centralized, validated application configuration.

All settings are loaded from environment variables with sensible defaults
for local single-user mode.  Pydantic validates types and bounds at import
time so configuration errors surface before any request is served.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class DatabaseConfig(BaseModel):
    """SQLite for local-first; PostgreSQL URL overrides for production."""
    url: str = Field(default="sqlite:///./runs/distillforge.db")
    echo: bool = False


class StorageConfig(BaseModel):
    runs_dir: str = Field(default="./runs")
    max_upload_mb: int = Field(default=100, ge=1, le=10_000)
    max_records: int = Field(default=100_000, ge=1, le=10_000_000)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


class TeacherConfig(BaseModel):
    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_base_url: str = "https://api.openai.com/v1"
    hf_token: Optional[str] = None


class SecurityConfig(BaseModel):
    cors_origins: list[str] = Field(default_factory=list)
    trust_remote_code: bool = False
    max_request_size_mb: int = Field(default=200, ge=1)


class AppConfig(BaseModel):
    """Root configuration assembled from environment at startup."""
    app_name: str = "Distill Forge"
    version: str = "1.0.0"
    debug: bool = False

    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    teacher: TeacherConfig = Field(default_factory=TeacherConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)

    llama_cpp_dir: Optional[str] = None

    @field_validator("llama_cpp_dir", mode="before")
    @classmethod
    def _resolve_llama_dir(cls, v: Optional[str]) -> Optional[str]:
        if v and Path(v).is_dir():
            return str(Path(v).resolve())
        return v


def load_config() -> AppConfig:
    """Build config from environment variables, matching the existing .env
    variable names for backward compatibility."""
    runs_dir = os.environ.get("DISTILL_FORGE_RUNS", "./runs")
    db_path = os.path.join(runs_dir, "distillforge.db")
    db_url = os.environ.get("DATABASE_URL", f"sqlite:///{db_path}")

    cors_raw = os.environ.get("DISTILL_FORGE_CORS_ORIGINS", "")
    cors = [o.strip() for o in cors_raw.split(",") if o.strip()]

    return AppConfig(
        debug=os.environ.get("DISTILL_FORGE_DEBUG", "").lower() in ("1", "true", "yes"),
        database=DatabaseConfig(url=db_url),
        storage=StorageConfig(
            runs_dir=runs_dir,
            max_upload_mb=int(os.environ.get("DISTILL_FORGE_MAX_UPLOAD_MB", "100")),
            max_records=int(os.environ.get("DISTILL_FORGE_MAX_RECORDS", "100000")),
        ),
        teacher=TeacherConfig(
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY") or None,
            openai_api_key=os.environ.get("OPENAI_API_KEY") or None,
            openai_base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            hf_token=os.environ.get("HF_TOKEN") or None,
        ),
        security=SecurityConfig(cors_origins=cors),
        llama_cpp_dir=os.environ.get("LLAMA_CPP_DIR") or None,
    )
