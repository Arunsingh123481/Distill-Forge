"""
recipes/schema.py — Pydantic models for training recipes.

Recipes are the central configuration unit for a training run.  They
capture teacher, student, dataset, method, hyperparameters, hardware
requirements, evaluation criteria, and export targets in a single
serializable document that can be used from both the UI and CLI.
"""
from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class TrainingMethod(str, Enum):
    SFT = "sft"
    KD = "kd"
    GRPO = "grpo"
    DPO = "dpo"
    RESPONSE_DISTILL = "response_distill"
    FEATURE_DISTILL = "feature_distill"
    SFT_GRPO = "sft_grpo"


class PeftMode(str, Enum):
    LORA = "lora"
    QLORA = "qlora"
    FULL = "full"


class TeacherSpec(BaseModel):
    """Teacher model specification in a recipe."""
    provider: str = "huggingface"       # huggingface | openai_api | ollama | anthropic | local_hf
    model: str                          # model ID or endpoint
    model_id: Optional[str] = None      # registry ID (if registered)
    temperature: float = 0.7
    max_tokens: int = 1024


class StudentSpec(BaseModel):
    """Student model specification in a recipe."""
    provider: str = "huggingface"
    model: str
    model_id: Optional[str] = None      # registry ID (if registered)


class DatasetSpec(BaseModel):
    """Dataset reference in a recipe."""
    version_id: Optional[str] = None    # dataset version registry ID
    path: Optional[str] = None          # direct file path
    split_ratio: float = 0.05


class SFTConfig(BaseModel):
    """SFT-specific hyperparameters."""
    epochs: float = Field(default=3.0, ge=0.1, le=100)
    learning_rate: float = Field(default=2e-4, gt=0)
    warmup_ratio: float = Field(default=0.03, ge=0, le=1)
    weight_decay: float = Field(default=0.01, ge=0)
    scheduler: str = "cosine"           # linear | cosine | constant


class GRPOConfig(BaseModel):
    """GRPO-specific hyperparameters."""
    epochs: float = Field(default=2.0, ge=0.1, le=50)
    learning_rate: float = Field(default=5e-6, gt=0)
    generations_per_prompt: int = Field(default=4, ge=2, le=32)
    kl_coefficient: float = Field(default=0.05, ge=0)
    max_completion_length: int = Field(default=1024, ge=64)
    reward_functions: list[str] = Field(default_factory=lambda: ["format", "correctness"])
    reward_weights: list[float] = Field(default_factory=lambda: [1.0, 1.0])
    reward_normalization: bool = True
    invalid_output_penalty: float = -1.0
    format_compliance_reward: float = 1.0


class KDConfig(BaseModel):
    """Knowledge distillation hyperparameters."""
    temperature: float = Field(default=2.0, ge=0.1, le=20)
    alpha: float = Field(default=0.5, ge=0, le=1)      # hard-label weight
    top_k_logits: Optional[int] = None                  # store top-k for efficiency


class DPOConfig(BaseModel):
    """DPO preference optimization hyperparameters."""
    epochs: float = Field(default=1.0, ge=0.1, le=20)
    learning_rate: float = Field(default=5e-7, gt=0)
    beta: float = Field(default=0.1, ge=0)


class HardwareSpec(BaseModel):
    """Hardware requirements and training options."""
    precision: str = "bf16"              # fp32 | fp16 | bf16
    gradient_checkpointing: bool = True
    gradient_accumulation_steps: int = Field(default=8, ge=1)
    per_device_batch_size: int = Field(default=2, ge=1)
    max_seq_len: int = Field(default=2048, ge=64)
    deepspeed_config: Optional[str] = None
    fsdp_config: Optional[str] = None


class EvaluationSpec(BaseModel):
    """Evaluation and regression gate configuration."""
    benchmark_suite: Optional[str] = None
    regression_gates: dict[str, float] = Field(default_factory=dict)
    eval_samples: int = Field(default=50, ge=1)
    judge_model: Optional[str] = None


class ExportSpec(BaseModel):
    """Export format targets."""
    formats: list[str] = Field(default_factory=lambda: ["adapter", "gguf:Q4_K_M"])
    model_card: bool = True
    vasis_role: Optional[str] = None    # If exporting as VASIS package


class TrainingRecipeSchema(BaseModel):
    """Complete training recipe — serializable as YAML or JSON.

    This is the central document that captures everything needed to
    reproduce a training run.
    """
    name: str
    description: str = ""
    version: str = "1.0"

    teacher: TeacherSpec
    student: StudentSpec
    dataset: DatasetSpec

    method: TrainingMethod = TrainingMethod.SFT
    peft_mode: PeftMode = PeftMode.QLORA
    lora_r: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.05, ge=0, le=1)

    sft: Optional[SFTConfig] = None
    grpo: Optional[GRPOConfig] = None
    kd: Optional[KDConfig] = None
    dpo: Optional[DPOConfig] = None

    hardware: HardwareSpec = Field(default_factory=HardwareSpec)
    evaluation: EvaluationSpec = Field(default_factory=EvaluationSpec)
    export: ExportSpec = Field(default_factory=ExportSpec)

    seed: int = 42
    tags: list[str] = Field(default_factory=list)

    @field_validator("method", mode="after")
    @classmethod
    def _ensure_method_config(cls, v: TrainingMethod, info) -> TrainingMethod:
        # Validation happens at runtime, not here
        return v

    def to_yaml(self) -> str:
        """Serialize to YAML string."""
        try:
            import yaml
            return yaml.dump(
                json.loads(self.model_dump_json()),
                default_flow_style=False,
                sort_keys=False,
            )
        except ImportError:
            # Fallback to JSON if PyYAML not installed
            return self.model_dump_json(indent=2)

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    @classmethod
    def from_yaml(cls, yaml_str: str) -> "TrainingRecipeSchema":
        try:
            import yaml
            data = yaml.safe_load(yaml_str)
        except ImportError:
            data = json.loads(yaml_str)
        return cls(**data)

    @classmethod
    def from_file(cls, path: str) -> "TrainingRecipeSchema":
        content = Path(path).read_text(encoding="utf-8")
        if path.endswith((".yaml", ".yml")):
            return cls.from_yaml(content)
        return cls(**json.loads(content))


# ── Beginner Mode Recipe Builder ────────────────────────────────────

def build_beginner_recipe(
    task: str,
    teacher_model: str,
    student_model: str,
    dataset_path: str | None = None,
    dataset_version_id: str | None = None,
    target_runtime: str = "laptop",       # laptop | server | edge | cloud
    hardware_budget: str = "medium",      # low | medium | high
    quality_priority: str = "balanced",   # speed | balanced | quality
    teacher_provider: str = "openai_api",
) -> TrainingRecipeSchema:
    """Build a recipe from simple beginner-mode questions.

    Maps high-level intent to concrete hyperparameters.
    """
    # Student model mapping based on target runtime
    runtime_models = {
        "edge": {"peft_mode": PeftMode.QLORA, "lora_r": 8, "max_seq_len": 512},
        "laptop": {"peft_mode": PeftMode.QLORA, "lora_r": 16, "max_seq_len": 2048},
        "server": {"peft_mode": PeftMode.LORA, "lora_r": 32, "max_seq_len": 4096},
        "cloud": {"peft_mode": PeftMode.LORA, "lora_r": 64, "max_seq_len": 8192},
    }
    runtime_cfg = runtime_models.get(target_runtime, runtime_models["laptop"])

    # Quality profile mapping
    quality_profiles = {
        "speed": {"epochs": 1.0, "learning_rate": 5e-4, "batch_size": 4},
        "balanced": {"epochs": 3.0, "learning_rate": 2e-4, "batch_size": 2},
        "quality": {"epochs": 5.0, "learning_rate": 1e-4, "batch_size": 1},
    }
    quality_cfg = quality_profiles.get(quality_priority, quality_profiles["balanced"])

    # Hardware budget mapping
    hardware_budgets = {
        "low": {"gradient_checkpointing": True, "gradient_accumulation_steps": 16, "precision": "bf16"},
        "medium": {"gradient_checkpointing": True, "gradient_accumulation_steps": 8, "precision": "bf16"},
        "high": {"gradient_checkpointing": False, "gradient_accumulation_steps": 4, "precision": "bf16"},
    }
    hw_cfg = hardware_budgets.get(hardware_budget, hardware_budgets["medium"])

    return TrainingRecipeSchema(
        name=f"{task.replace(' ', '-')}-v1",
        description=f"Beginner recipe for {task}",
        teacher=TeacherSpec(provider=teacher_provider, model=teacher_model),
        student=StudentSpec(provider="huggingface", model=student_model),
        dataset=DatasetSpec(
            path=dataset_path,
            version_id=dataset_version_id,
        ),
        method=TrainingMethod.SFT,
        peft_mode=runtime_cfg["peft_mode"],
        lora_r=runtime_cfg["lora_r"],
        lora_alpha=runtime_cfg["lora_r"] * 2,
        sft=SFTConfig(
            epochs=quality_cfg["epochs"],
            learning_rate=quality_cfg["learning_rate"],
        ),
        hardware=HardwareSpec(
            precision=hw_cfg["precision"],
            gradient_checkpointing=hw_cfg["gradient_checkpointing"],
            gradient_accumulation_steps=hw_cfg["gradient_accumulation_steps"],
            per_device_batch_size=quality_cfg["batch_size"],
            max_seq_len=runtime_cfg["max_seq_len"],
        ),
        export=ExportSpec(formats=["adapter", "gguf:Q4_K_M"]),
    )
