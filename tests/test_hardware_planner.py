"""Tests for the hardware planner."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.planner.hardware import (
    HardwareProfile,
    detect_hardware,
    estimate_training_resources,
    TrainingEstimate,
)


def test_detect_hardware_returns_profile():
    profile = detect_hardware()
    assert isinstance(profile, HardwareProfile)
    assert profile.os_name != ""
    assert profile.cpu_cores >= 1
    assert len(profile.supported_precisions) >= 1


def test_hardware_profile_to_dict():
    profile = detect_hardware()
    d = profile.to_dict()
    assert "os" in d
    assert "cpu" in d
    assert "gpu" in d
    assert "cuda_available" in d
    assert "disk_free_gb" in d


def test_estimate_qlora_small_model():
    estimate = estimate_training_resources(
        model_params_b=0.5,
        peft_mode="qlora",
        lora_r=16,
        batch_size=2,
        max_seq_len=2048,
        gradient_checkpointing=True,
    )
    assert isinstance(estimate, TrainingEstimate)
    assert estimate.peak_vram_gb > 0
    assert estimate.peak_vram_gb < 4  # 0.5B model should be small
    assert estimate.trainable_parameters > 0
    assert estimate.total_parameters == 500_000_000
    assert len(estimate.assumptions) > 0


def test_estimate_lora_medium_model():
    estimate = estimate_training_resources(
        model_params_b=7.0,
        peft_mode="lora",
        lora_r=32,
        batch_size=2,
        max_seq_len=2048,
    )
    assert estimate.peak_vram_gb > 10
    assert estimate.relative_complexity in ("medium", "high", "very_high")


def test_estimate_full_finetune():
    estimate = estimate_training_resources(
        model_params_b=3.0,
        peft_mode="full",
        batch_size=1,
        max_seq_len=1024,
    )
    assert estimate.trainable_parameters == 3_000_000_000
    assert estimate.peak_vram_gb > 10


def test_estimate_grpo_extra_memory():
    sft_estimate = estimate_training_resources(
        model_params_b=0.5,
        peft_mode="qlora",
        method="sft",
    )
    grpo_estimate = estimate_training_resources(
        model_params_b=0.5,
        peft_mode="qlora",
        method="grpo",
    )
    # GRPO should use more memory due to multiple generations
    assert grpo_estimate.peak_vram_gb > sft_estimate.peak_vram_gb


def test_estimate_to_dict():
    estimate = estimate_training_resources(model_params_b=1.0)
    d = estimate.to_dict()
    assert "peak_vram_gb" in d
    assert "fits_in_memory" in d
    assert "assumptions" in d
    assert "alternatives" in d
    assert "confidence" in d


def test_estimate_alternatives_on_large_model():
    # Use a fake hardware profile with limited VRAM
    hw = HardwareProfile(
        cuda_available=True,
        vram_gb=4.0,
        gpu_model="Test GPU",
    )
    estimate = estimate_training_resources(
        model_params_b=7.0,
        peft_mode="lora",
        hardware=hw,
    )
    assert not estimate.fits_in_memory
    assert len(estimate.alternatives) > 0
    assert len(estimate.warnings) > 0


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
