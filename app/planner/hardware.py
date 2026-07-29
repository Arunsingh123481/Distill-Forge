"""
planner/hardware.py — Hardware detection, resource estimation, and
alternatives suggestions.

Detects the local hardware profile (CPU, RAM, GPU, VRAM, CUDA) and
estimates whether a proposed training configuration will fit.  When
resources are insufficient, provides actionable alternatives.

All estimates are clearly labelled as such — no false precision.
"""
from __future__ import annotations

import importlib.util
import os
import platform
import shutil
from dataclasses import dataclass, field
from typing import Any, Optional

from ..observability import get_logger

log = get_logger("planner.hardware")


@dataclass
class HardwareProfile:
    """Detected hardware capabilities of the current machine."""
    os_name: str = ""
    os_version: str = ""
    cpu_model: str = ""
    cpu_cores: int = 0
    system_ram_gb: float = 0.0
    gpu_model: str = ""
    gpu_count: int = 0
    vram_gb: float = 0.0
    cuda_available: bool = False
    cuda_version: str = ""
    rocm_available: bool = False
    apple_silicon: bool = False
    disk_free_gb: float = 0.0
    supported_precisions: list[str] = field(default_factory=list)
    driver_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "os": f"{self.os_name} {self.os_version}",
            "cpu": self.cpu_model,
            "cpu_cores": self.cpu_cores,
            "system_ram_gb": round(self.system_ram_gb, 1),
            "gpu": self.gpu_model or "None detected",
            "gpu_count": self.gpu_count,
            "vram_gb": round(self.vram_gb, 1),
            "cuda_available": self.cuda_available,
            "cuda_version": self.cuda_version,
            "rocm_available": self.rocm_available,
            "apple_silicon": self.apple_silicon,
            "disk_free_gb": round(self.disk_free_gb, 1),
            "supported_precisions": self.supported_precisions,
        }


@dataclass
class TrainingEstimate:
    """Estimated resource requirements for a training run.

    All numeric values are estimates, not guarantees.
    """
    peak_vram_gb: float = 0.0
    system_ram_gb: float = 0.0
    disk_usage_gb: float = 0.0
    trainable_parameters: int = 0
    total_parameters: int = 0
    checkpoint_size_gb: float = 0.0
    fits_in_memory: bool = True
    relative_complexity: str = "medium"   # low | medium | high | very_high
    confidence: str = "rough_estimate"    # exact | approximate | rough_estimate
    assumptions: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "peak_vram_gb": round(self.peak_vram_gb, 1),
            "system_ram_gb": round(self.system_ram_gb, 1),
            "disk_usage_gb": round(self.disk_usage_gb, 1),
            "trainable_parameters": self.trainable_parameters,
            "total_parameters": self.total_parameters,
            "checkpoint_size_gb": round(self.checkpoint_size_gb, 1),
            "fits_in_memory": self.fits_in_memory,
            "relative_complexity": self.relative_complexity,
            "confidence": self.confidence,
            "assumptions": self.assumptions,
            "alternatives": self.alternatives,
            "warnings": self.warnings,
        }


def detect_hardware() -> HardwareProfile:
    """Detect the current machine's hardware profile."""
    profile = HardwareProfile()

    # OS info
    profile.os_name = platform.system()
    profile.os_version = platform.version()

    # CPU info
    profile.cpu_model = platform.processor() or "Unknown"
    profile.cpu_cores = os.cpu_count() or 1

    # System RAM
    try:
        import psutil
        mem = psutil.virtual_memory()
        profile.system_ram_gb = mem.total / (1024 ** 3)
    except ImportError:
        # Fallback: try reading from OS
        if platform.system() == "Windows":
            try:
                import ctypes
                kernel32 = ctypes.windll.kernel32
                c_ulong = ctypes.c_ulong
                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", c_ulong),
                        ("dwMemoryLoad", c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]
                stat = MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(stat)
                kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
                profile.system_ram_gb = stat.ullTotalPhys / (1024 ** 3)
            except Exception:
                pass

    # Disk space
    try:
        disk = shutil.disk_usage(".")
        profile.disk_free_gb = disk.free / (1024 ** 3)
    except Exception:
        pass

    # GPU / CUDA detection
    if importlib.util.find_spec("torch"):
        try:
            import torch
            profile.cuda_available = torch.cuda.is_available()
            if profile.cuda_available:
                profile.gpu_count = torch.cuda.device_count()
                profile.gpu_model = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                total_bytes = getattr(props, "total_memory", getattr(props, "total_mem", 0))
                profile.vram_gb = total_bytes / (1024 ** 3)
                profile.cuda_version = torch.version.cuda or ""

                # Supported precisions
                profile.supported_precisions = ["fp32", "fp16"]
                if torch.cuda.is_bf16_supported():
                    profile.supported_precisions.append("bf16")

            # Check Apple Silicon
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                profile.apple_silicon = True
                profile.supported_precisions = ["fp32", "fp16"]
        except Exception as e:
            log.warning(f"GPU detection failed: {e}")

    # Check ROCm
    try:
        import torch
        if hasattr(torch.version, "hip") and torch.version.hip:
            profile.rocm_available = True
    except Exception:
        pass

    if not profile.supported_precisions:
        profile.supported_precisions = ["fp32"]

    return profile


def estimate_training_resources(
    model_params_b: float,
    peft_mode: str = "qlora",
    lora_r: int = 16,
    batch_size: int = 2,
    max_seq_len: int = 2048,
    gradient_checkpointing: bool = True,
    gradient_accumulation_steps: int = 8,
    method: str = "sft",
    dataset_records: int = 1000,
    hardware: HardwareProfile | None = None,
) -> TrainingEstimate:
    """Estimate resource requirements for a proposed training configuration.

    All values are estimates.  Actual requirements depend on the specific
    model architecture, tokenizer, data content, and framework overhead.
    """
    estimate = TrainingEstimate()
    estimate.total_parameters = int(model_params_b * 1e9)
    estimate.assumptions = []

    # Base model memory in GB (fp16 = 2 bytes/param)
    base_model_gb = model_params_b * 2

    if peft_mode == "qlora":
        # 4-bit quantized model
        model_memory = model_params_b * 0.5
        adapter_memory = model_params_b * 0.01 * (lora_r / 16)
        optimizer_memory = adapter_memory * 4  # Adam optimizer states
        estimate.trainable_parameters = int(model_params_b * 1e9 * 0.01 * (lora_r / 16))
        estimate.assumptions.append("QLoRA: 4-bit quantized base + fp16 adapters")
    elif peft_mode == "lora":
        model_memory = base_model_gb
        adapter_memory = model_params_b * 0.01 * (lora_r / 16)
        optimizer_memory = adapter_memory * 4
        estimate.trainable_parameters = int(model_params_b * 1e9 * 0.01 * (lora_r / 16))
        estimate.assumptions.append("LoRA: fp16 base model + fp16 adapters")
    else:
        model_memory = base_model_gb
        optimizer_memory = base_model_gb * 2  # gradients + optimizer
        adapter_memory = 0
        estimate.trainable_parameters = estimate.total_parameters
        estimate.assumptions.append("Full fine-tuning: all parameters trainable")

    # Activation memory (rough estimate based on batch_size * seq_len)
    activation_memory = batch_size * max_seq_len * model_params_b * 0.001
    if gradient_checkpointing:
        activation_memory *= 0.3
        estimate.assumptions.append("Gradient checkpointing reduces activation memory ~70%")

    # GRPO uses extra memory for multiple generations
    if method == "grpo":
        activation_memory *= 2  # multiple generation samples
        estimate.assumptions.append("GRPO: extra memory for multiple generation samples per prompt")

    estimate.peak_vram_gb = model_memory + adapter_memory + optimizer_memory + activation_memory
    estimate.system_ram_gb = max(model_memory * 1.5, 8)  # Need RAM for model loading
    estimate.disk_usage_gb = base_model_gb * 3  # model + checkpoints + exports
    estimate.checkpoint_size_gb = adapter_memory * 2 if peft_mode in ("lora", "qlora") else base_model_gb

    # Classify complexity
    if estimate.peak_vram_gb < 4:
        estimate.relative_complexity = "low"
    elif estimate.peak_vram_gb < 12:
        estimate.relative_complexity = "medium"
    elif estimate.peak_vram_gb < 24:
        estimate.relative_complexity = "high"
    else:
        estimate.relative_complexity = "very_high"

    # Check against actual hardware
    hw = hardware or detect_hardware()
    if hw.cuda_available and hw.vram_gb > 0:
        if estimate.peak_vram_gb > hw.vram_gb * 0.9:
            estimate.fits_in_memory = False
            overshoot = estimate.peak_vram_gb - hw.vram_gb
            estimate.warnings.append(
                f"Estimated peak VRAM ({estimate.peak_vram_gb:.1f} GB) exceeds "
                f"available VRAM ({hw.vram_gb:.1f} GB) by ~{overshoot:.1f} GB"
            )
            # Suggest alternatives
            if peft_mode != "qlora":
                estimate.alternatives.append(
                    "Switch to QLoRA to reduce base model memory by ~75%"
                )
            if lora_r > 8:
                estimate.alternatives.append(
                    f"Reduce LoRA rank from {lora_r} to {max(4, lora_r // 2)}"
                )
            if max_seq_len > 512:
                estimate.alternatives.append(
                    f"Reduce max sequence length from {max_seq_len} to {max_seq_len // 2}"
                )
            if batch_size > 1:
                estimate.alternatives.append(
                    f"Reduce batch size from {batch_size} to 1 (increase gradient accumulation)"
                )
            if not gradient_checkpointing:
                estimate.alternatives.append(
                    "Enable gradient checkpointing to reduce activation memory"
                )
            estimate.alternatives.append(
                "Consider a smaller student model"
            )
    elif not hw.cuda_available:
        estimate.warnings.append(
            "No CUDA GPU detected. Training will be extremely slow on CPU. "
            "Consider using a GPU-equipped machine."
        )
        if peft_mode == "qlora":
            estimate.warnings.append("QLoRA requires CUDA. Switch to LoRA for CPU training.")

    # Disk space check
    if hw.disk_free_gb > 0 and estimate.disk_usage_gb > hw.disk_free_gb * 0.8:
        estimate.warnings.append(
            f"Estimated disk usage ({estimate.disk_usage_gb:.1f} GB) may exceed "
            f"available space ({hw.disk_free_gb:.1f} GB)"
        )

    # RAM check
    if hw.system_ram_gb > 0 and estimate.system_ram_gb > hw.system_ram_gb * 0.8:
        estimate.warnings.append(
            f"Estimated RAM usage ({estimate.system_ram_gb:.1f} GB) may exceed "
            f"available RAM ({hw.system_ram_gb:.1f} GB)"
        )

    estimate.confidence = "rough_estimate"
    estimate.assumptions.append(
        "These are rough estimates. Actual values depend on model architecture, "
        "data content, and framework overhead."
    )

    return estimate
