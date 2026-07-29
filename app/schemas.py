from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DatasetCreate(BaseModel):
    name: str = Field(default="Untitled dataset", min_length=1, max_length=120)
    records: list[dict[str, Any]] = Field(min_length=1)
    filename: str = "dataset.json"


class RecipeRequest(BaseModel):
    dataset_id: str | None = None
    goal: str = Field(default="Build a helpful instruction-following assistant", max_length=500)
    model_id: str | None = None
    deployment_target: str | None = Field(default=None, max_length=80)
    priority: str | None = Field(default=None, max_length=80)
    offline: bool = True
    execution_mode: Literal["validate", "train"] = "validate"
    epochs: float | None = Field(default=None, ge=0.1, le=20)
    rank: int | None = Field(default=None, ge=1, le=256)
    max_seq_length: int | None = Field(default=None, ge=64, le=8192)


class JobCreate(BaseModel):
    dataset_id: str
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    execution_mode: Literal["validate", "train"] = "validate"
    name: str | None = Field(default=None, max_length=120)
    method: str | None = Field(default=None, max_length=40)
    lora_rank: int | None = Field(default=None, ge=1, le=256)
    epochs: float | None = Field(default=None, ge=0.1, le=20)
    max_seq_length: int | None = Field(default=None, ge=64, le=8192)
    deployment_target: str | None = Field(default=None, max_length=80)
    offline: bool | None = None
    rights_confirmed: bool = False
    recipe: dict[str, Any] = Field(default_factory=dict)
