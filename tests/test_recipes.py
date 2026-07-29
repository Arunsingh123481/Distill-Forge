"""Tests for the recipe schema and beginner-mode builder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.recipes.schema import (
    TrainingRecipeSchema,
    TrainingMethod,
    PeftMode,
    TeacherSpec,
    StudentSpec,
    DatasetSpec,
    SFTConfig,
    GRPOConfig,
    KDConfig,
    HardwareSpec,
    build_beginner_recipe,
)


def test_recipe_creation():
    recipe = TrainingRecipeSchema(
        name="test-recipe",
        teacher=TeacherSpec(model="gpt-4o"),
        student=StudentSpec(model="Qwen/Qwen2.5-0.5B"),
        dataset=DatasetSpec(path="./data/train.jsonl"),
    )
    assert recipe.name == "test-recipe"
    assert recipe.method == TrainingMethod.SFT
    assert recipe.peft_mode == PeftMode.QLORA
    assert recipe.lora_r == 16
    assert recipe.seed == 42


def test_recipe_to_json_roundtrip():
    recipe = TrainingRecipeSchema(
        name="roundtrip-test",
        teacher=TeacherSpec(model="claude-opus-4-0520"),
        student=StudentSpec(model="Qwen/Qwen2.5-3B"),
        dataset=DatasetSpec(path="./data/train.jsonl"),
        method=TrainingMethod.KD,
        kd=KDConfig(temperature=3.0, alpha=0.7),
    )
    json_str = recipe.to_json()
    import json
    data = json.loads(json_str)
    assert data["name"] == "roundtrip-test"
    assert data["method"] == "kd"
    assert data["kd"]["temperature"] == 3.0
    assert data["kd"]["alpha"] == 0.7


def test_sft_config_defaults():
    cfg = SFTConfig()
    assert cfg.epochs == 3.0
    assert cfg.learning_rate == 2e-4
    assert cfg.warmup_ratio == 0.03
    assert cfg.scheduler == "cosine"


def test_grpo_config_defaults():
    cfg = GRPOConfig()
    assert cfg.generations_per_prompt == 4
    assert cfg.kl_coefficient == 0.05
    assert "format" in cfg.reward_functions
    assert "correctness" in cfg.reward_functions


def test_hardware_spec_defaults():
    hw = HardwareSpec()
    assert hw.precision == "bf16"
    assert hw.gradient_checkpointing is True
    assert hw.gradient_accumulation_steps == 8
    assert hw.max_seq_len == 2048


def test_beginner_recipe_laptop():
    recipe = build_beginner_recipe(
        task="customer support",
        teacher_model="gpt-4o",
        student_model="Qwen/Qwen2.5-3B",
        target_runtime="laptop",
        quality_priority="balanced",
    )
    assert recipe.name == "customer-support-v1"
    assert recipe.method == TrainingMethod.SFT
    assert recipe.peft_mode == PeftMode.QLORA
    assert recipe.lora_r == 16
    assert recipe.hardware.max_seq_len == 2048


def test_beginner_recipe_edge():
    recipe = build_beginner_recipe(
        task="tiny classifier",
        teacher_model="gpt-4o",
        student_model="Qwen/Qwen2.5-0.5B",
        target_runtime="edge",
        quality_priority="speed",
    )
    assert recipe.peft_mode == PeftMode.QLORA
    assert recipe.lora_r == 8
    assert recipe.hardware.max_seq_len == 512
    assert recipe.sft.epochs == 1.0


def test_beginner_recipe_cloud():
    recipe = build_beginner_recipe(
        task="code generation",
        teacher_model="claude-opus-4-0520",
        student_model="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        target_runtime="cloud",
        quality_priority="quality",
    )
    assert recipe.peft_mode == PeftMode.LORA
    assert recipe.lora_r == 64
    assert recipe.hardware.max_seq_len == 8192
    assert recipe.sft.epochs == 5.0


def test_recipe_export_formats():
    recipe = TrainingRecipeSchema(
        name="export-test",
        teacher=TeacherSpec(model="gpt-4o"),
        student=StudentSpec(model="Qwen/Qwen2.5-3B"),
        dataset=DatasetSpec(path="./data/train.jsonl"),
    )
    assert "adapter" in recipe.export.formats
    assert "gguf:Q4_K_M" in recipe.export.formats


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
