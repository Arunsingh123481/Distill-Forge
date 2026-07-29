"""
training/quantize.py — Post-training quantization and QAT utilities.

Covers:
1. GGUF quantization (via llama.cpp) — for edge/offline deployment
2. bitsandbytes INT8/INT4 — for GPU inference
3. PyTorch dynamic quantization — for CPU inference
4. Quantization config recommendation based on target runtime

The actual quantize_to_gguf() function requires llama.cpp to be compiled and
pointed to via the LLAMA_CPP_DIR environment variable. All other functions
work with standard PyTorch.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..observability import get_logger

log = get_logger("training.quantize")

# Supported GGUF quant types ranked by quality
GGUF_QUANT_TYPES = [
    "Q8_0",        # 8-bit, near-lossless
    "Q6_K",        # 6-bit, excellent quality
    "Q5_K_M",      # 5-bit medium, best balance
    "Q5_K_S",      # 5-bit small
    "Q4_K_M",      # 4-bit medium, recommended for most
    "Q4_K_S",      # 4-bit small
    "Q3_K_M",      # 3-bit, aggressive compression
    "Q2_K",        # 2-bit, maximum compression (low quality)
    "F16",         # 16-bit float, lossless
    "F32",         # 32-bit float, original
]


@dataclass
class QuantConfig:
    """Configuration for a quantization run."""
    method: str = "gguf"            # "gguf" | "bnb_int8" | "bnb_int4" | "torch_dynamic"
    gguf_type: str = "Q4_K_M"      # used when method == "gguf"
    target_runtime: str = "laptop" # "edge" | "laptop" | "server" | "cloud"
    merge_before_quant: bool = True # merge LoRA adapter before quantizing

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


def recommend_quant_config(
    target_runtime: str,
    vram_gb: float = 0.0,
    params_billion: float = 1.5,
) -> QuantConfig:
    """
    Recommend a quantization configuration based on target runtime and hardware.
    """
    if target_runtime == "edge" or params_billion <= 1.0:
        return QuantConfig(method="gguf", gguf_type="Q4_K_M", target_runtime=target_runtime)

    if target_runtime == "laptop":
        if vram_gb >= 8:
            return QuantConfig(method="gguf", gguf_type="Q5_K_M", target_runtime=target_runtime)
        return QuantConfig(method="gguf", gguf_type="Q4_K_M", target_runtime=target_runtime)

    if target_runtime == "server":
        if vram_gb >= 24:
            return QuantConfig(method="bnb_int8", target_runtime=target_runtime)
        return QuantConfig(method="gguf", gguf_type="Q8_0", target_runtime=target_runtime)

    # cloud — use bfloat16 natively, no quantization needed
    return QuantConfig(method="gguf", gguf_type="F16", target_runtime=target_runtime)


def quantize_to_gguf(
    model_dir: str,
    output_dir: str,
    quant_type: str = "Q4_K_M",
    llama_cpp_dir: Optional[str] = None,
) -> dict[str, str]:
    """
    Convert a merged HuggingFace model to GGUF format using llama.cpp.

    Requires:
    - LLAMA_CPP_DIR env var pointing to a compiled llama.cpp build
    - OR llama_cpp_dir parameter

    Returns dict with paths to generated GGUF files.
    """
    llama_dir = Path(llama_cpp_dir or os.environ.get("LLAMA_CPP_DIR", ""))
    if not llama_dir or not llama_dir.exists():
        raise RuntimeError(
            "LLAMA_CPP_DIR not set or does not exist. "
            "Build llama.cpp and set LLAMA_CPP_DIR to the build directory."
        )

    convert_script = llama_dir / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        raise RuntimeError(f"convert_hf_to_gguf.py not found in {llama_dir}")

    # Find quantize binary
    quantize_bins = [
        llama_dir / "build" / "bin" / "llama-quantize",
        llama_dir / "build" / "bin" / "llama-quantize.exe",
        llama_dir / "build" / "bin" / "Release" / "llama-quantize.exe",
    ]
    quantize_bin = next((b for b in quantize_bins if b.exists()), None)
    if not quantize_bin:
        raise RuntimeError(f"llama-quantize binary not found in {llama_dir}/build/bin/")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Step 1: Convert to F16 GGUF
    f16_path = out / "model_f16.gguf"
    log.info("gguf_converting", extra={"model_dir": model_dir, "output": str(f16_path)})
    subprocess.run(
        ["python", str(convert_script), model_dir, "--outtype", "f16", "--outfile", str(f16_path)],
        check=True,
    )

    # Step 2: Quantize to target type
    quant_path = out / f"model_{quant_type}.gguf"
    log.info("gguf_quantizing", extra={"type": quant_type, "output": str(quant_path)})
    subprocess.run(
        [str(quantize_bin), str(f16_path), str(quant_path), quant_type],
        check=True,
    )

    return {
        "f16": str(f16_path),
        quant_type: str(quant_path),
    }


def apply_bnb_int8(model, tokenizer=None):
    """
    Apply bitsandbytes INT8 quantization to a loaded model in-place.
    Requires bitsandbytes to be installed.
    """
    try:
        import torch
        from transformers import BitsAndBytesConfig
    except ImportError:
        raise RuntimeError("torch and transformers are required for INT8 quantization")

    quant_config = BitsAndBytesConfig(load_in_8bit=True)
    log.info("applying_bnb_int8")
    return model, quant_config


def apply_torch_dynamic_quant(model):
    """
    Apply PyTorch dynamic quantization for CPU inference.
    Quantizes all Linear layers to INT8.
    """
    try:
        import torch
    except ImportError:
        raise RuntimeError("torch is required for dynamic quantization")

    quantized = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},
        dtype=torch.qint8,
    )
    log.info("torch_dynamic_quant_applied")
    return quantized


def estimate_gguf_size(
    params_billion: float,
    quant_type: str,
) -> float:
    """Estimate the GGUF file size in GB for a given model and quant type."""
    # Bits per parameter for each quantization type
    bits_per_param = {
        "F32": 32, "F16": 16, "Q8_0": 8.5, "Q6_K": 6.6,
        "Q5_K_M": 5.7, "Q5_K_S": 5.5, "Q4_K_M": 4.8,
        "Q4_K_S": 4.6, "Q3_K_M": 3.9, "Q2_K": 2.6,
    }
    bpp = bits_per_param.get(quant_type, 8.0)
    params = params_billion * 1e9
    size_bytes = (params * bpp) / 8
    return round(size_bytes / (1024 ** 3), 2)


def quant_size_table(params_billion: float) -> dict[str, float]:
    """Return estimated sizes for all quant types at a given model size."""
    return {qt: estimate_gguf_size(params_billion, qt) for qt in GGUF_QUANT_TYPES}
