"""Environment preflight for the API, GPU trainer, teacher, and GGUF toolchain."""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
from pathlib import Path


def collect() -> dict:
    packages = {
        name: importlib.util.find_spec(name) is not None
        for name in ("fastapi", "uvicorn", "multipart", "torch", "transformers", "peft", "bitsandbytes")
    }
    cuda = False
    cuda_device = None
    if packages["torch"]:
        try:
            import torch
            cuda = bool(torch.cuda.is_available())
            cuda_device = torch.cuda.get_device_name(0) if cuda else None
        except Exception:
            pass

    llama_root = Path(os.environ["LLAMA_CPP_DIR"]) if os.environ.get("LLAMA_CPP_DIR") else None
    converter = bool(llama_root and (llama_root / "convert_hf_to_gguf.py").is_file())
    quantizer = bool(
        llama_root
        and any(
            (llama_root / candidate).is_file()
            for candidate in (
                "build/bin/llama-quantize",
                "build/bin/llama-quantize.exe",
                "build/bin/Release/llama-quantize.exe",
                "llama-quantize",
                "llama-quantize.exe",
            )
        )
    )
    openai_base_url = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
    openai_configured = bool(
        os.environ.get("OPENAI_API_KEY")
        or (openai_base_url and openai_base_url != "https://api.openai.com/v1")
    )
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
        "cuda": {"available": cuda, "device": cuda_device},
        "teachers": {
            "anthropic_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "openai_compatible": openai_configured,
        },
        "gguf": {
            "llama_cpp_dir": str(llama_root) if llama_root else None,
            "converter": converter,
            "quantizer": quantizer,
        },
        "ready": {
            "api": all(packages[name] for name in ("fastapi", "uvicorn", "multipart")),
            "lora": all(packages[name] for name in ("torch", "transformers", "peft")),
            "qlora": all(packages[name] for name in ("torch", "transformers", "peft", "bitsandbytes")) and cuda,
            "gguf": converter and quantizer,
        },
    }


if __name__ == "__main__":
    report = collect()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ready"]["api"] else 1)
