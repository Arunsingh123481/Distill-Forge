from __future__ import annotations

import importlib.util
import os
import platform
import sys
from pathlib import Path
from typing import Any

from . import __version__


MODEL_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "Qwen/Qwen2.5-0.5B-Instruct",
        "name": "Qwen 2.5 0.5B Instruct",
        "parameters": 494_000_000,
        "parameter_label": "0.5B",
        "context_length": 32_768,
        "license": "Apache-2.0",
        "recommended": True,
        "description": "Compact default for a CPU pipeline check or small GPU run.",
    },
    {
        "id": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "name": "SmolLM2 360M Instruct",
        "parameters": 360_000_000,
        "parameter_label": "360M",
        "context_length": 8_192,
        "license": "Apache-2.0",
        "recommended": False,
        "description": "Small instruction model for low-resource experiments.",
    },
    {
        "id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "name": "TinyLlama 1.1B Chat",
        "parameters": 1_100_000_000,
        "parameter_label": "1.1B",
        "context_length": 2_048,
        "license": "Apache-2.0",
        "recommended": False,
        "description": "Larger CPU-compatible option; a GPU is strongly preferred.",
    },
)


def module_available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _huggingface_hub_dir() -> Path:
    configured = os.environ.get("HF_HUB_CACHE") or os.environ.get("TRANSFORMERS_CACHE")
    if configured:
        return Path(configured).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def model_is_cached(model_id: str) -> bool:
    direct = Path(model_id).expanduser()
    if direct.is_dir():
        return True
    repository = _huggingface_hub_dir() / f"models--{model_id.replace('/', '--')}"
    snapshots = repository / "snapshots"
    try:
        return snapshots.is_dir() and any(path.is_dir() for path in snapshots.iterdir())
    except OSError:
        return False


def models_payload() -> list[dict[str, Any]]:
    return [
        {
            **model,
            "cached": model_is_cached(model["id"]),
            "execution": {
                "validate": True,
                "train": training_capabilities()["lora_training"],
            },
        }
        for model in MODEL_CATALOG
    ]


def _memory_gb() -> float | None:
    if module_available("psutil"):
        try:
            import psutil

            return round(psutil.virtual_memory().total / (1024**3), 1)
        except Exception:
            return None
    if os.name != "nt" and hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024**3), 1)
        except (OSError, ValueError):
            return None
    return None


def training_capabilities() -> dict[str, Any]:
    torch_installed = module_available("torch")
    transformers_installed = module_available("transformers")
    peft_installed = module_available("peft")
    cuda_available = False
    cuda_devices = 0
    if torch_installed:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            cuda_devices = int(torch.cuda.device_count()) if cuda_available else 0
        except Exception:
            cuda_available = False
            cuda_devices = 0
    dependencies = {
        "torch": torch_installed,
        "transformers": transformers_installed,
        "peft": peft_installed,
    }
    return {
        "validate": True,
        "lora_training": all(dependencies.values()),
        "cuda": cuda_available,
        "cuda_devices": cuda_devices,
        "offline_model_loading": True,
        "dependencies": dependencies,
    }


def system_payload(data_dir: Path) -> dict[str, Any]:
    capabilities = training_capabilities()
    return {
        "status": "ready",
        "app": "Distill Forge",
        "version": __version__,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "platform_release": platform.release(),
        },
        "hardware": {
            "cpu_count": os.cpu_count() or 1,
            "memory_gb": _memory_gb(),
            "cuda_available": capabilities["cuda"],
            "cuda_devices": capabilities["cuda_devices"],
        },
        "capabilities": capabilities,
        "data_dir": str(data_dir),
        "python_executable": sys.executable,
    }
