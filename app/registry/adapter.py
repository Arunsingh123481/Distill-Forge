"""
registry/adapter.py — Model adapter interface and concrete adapters.

Every supported model provider implements ModelAdapter so the rest of the
system can validate, load, generate, estimate resources, and export models
through a uniform interface without model-family-specific logic leaking
into training, evaluation, or export code.
"""
from __future__ import annotations

import importlib.util
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from ..observability import get_logger

log = get_logger("registry.adapter")


class ModelProvider(str, Enum):
    HUGGINGFACE = "huggingface"
    LOCAL_DIR = "local_dir"
    GGUF = "gguf"
    OLLAMA = "ollama"
    OPENAI_API = "openai_api"
    CUSTOM_API = "custom_api"


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class HealthCheckResult:
    healthy: bool
    message: str = ""
    latency_ms: float = 0.0


@dataclass
class ResourceEstimate:
    """Estimated resource requirements for a given model + training config."""
    peak_vram_gb: float = 0.0
    system_ram_gb: float = 0.0
    disk_gb: float = 0.0
    trainable_parameters: int = 0
    total_parameters: int = 0
    checkpoint_size_gb: float = 0.0
    fits_in_memory: bool = True
    suggestions: list[str] = field(default_factory=list)


@dataclass
class GenerationConfig:
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    do_sample: bool = True
    repetition_penalty: float = 1.0
    stop_sequences: list[str] = field(default_factory=list)


class ModelAdapter(ABC):
    """Common interface for all model providers.

    Concrete adapters isolate all provider-specific logic so the training
    engine, evaluation engine, and export center never need to know whether
    they are working with a local HuggingFace model, a GGUF file, an
    Ollama instance, or a remote API.
    """

    provider: ModelProvider

    @abstractmethod
    def validate(self) -> ValidationResult:
        """Check that the model can be loaded and is compatible."""
        ...

    @abstractmethod
    def load_tokenizer(self) -> Any:
        """Return the tokenizer for this model."""
        ...

    @abstractmethod
    def load_model(self, purpose: str = "inference", **kwargs) -> Any:
        """Load the model for the given purpose (inference | training | export)."""
        ...

    @abstractmethod
    def generate(self, prompts: list[str], config: GenerationConfig | None = None) -> list[str]:
        """Generate completions for the given prompts."""
        ...

    @abstractmethod
    def estimate_resources(self, training_config: dict | None = None) -> ResourceEstimate:
        """Estimate compute resources needed for the given configuration."""
        ...

    @abstractmethod
    def health_check(self) -> HealthCheckResult:
        """Check if the model/endpoint is available and responsive."""
        ...

    def export(self, export_config: dict) -> str:
        """Export model to a target format. Not all adapters support this."""
        raise NotImplementedError(f"{self.provider.value} adapter does not support export")

    def get_metadata(self) -> dict[str, Any]:
        """Return model metadata for registry storage."""
        return {}


class HuggingFaceAdapter(ModelAdapter):
    """Adapter for HuggingFace Transformers models (local or Hub)."""

    provider = ModelProvider.HUGGINGFACE

    def __init__(self, model_id: str, revision: str | None = None,
                 trust_remote_code: bool = False):
        self.model_id = model_id
        self.revision = revision
        self.trust_remote_code = trust_remote_code
        self._model = None
        self._tokenizer = None

    def validate(self) -> ValidationResult:
        errors: list[str] = []
        warnings: list[str] = []
        info: dict[str, Any] = {}

        if not importlib.util.find_spec("transformers"):
            errors.append("transformers package is not installed")
            return ValidationResult(valid=False, errors=errors)

        try:
            from transformers import AutoConfig, AutoTokenizer

            config = AutoConfig.from_pretrained(
                self.model_id,
                revision=self.revision,
                trust_remote_code=self.trust_remote_code,
            )
            info["architecture"] = getattr(config, "architectures", ["unknown"])[0] if hasattr(config, "architectures") and config.architectures else "unknown"
            info["hidden_size"] = getattr(config, "hidden_size", None)
            info["num_layers"] = getattr(config, "num_hidden_layers", None)
            info["vocab_size"] = getattr(config, "vocab_size", None)
            info["max_position_embeddings"] = getattr(config, "max_position_embeddings", None)

            # Estimate parameters from config
            hidden = info.get("hidden_size", 0) or 0
            layers = info.get("num_layers", 0) or 0
            vocab = info.get("vocab_size", 0) or 0
            if hidden and layers and vocab:
                # Rough transformer parameter estimate
                approx_params = vocab * hidden + layers * (12 * hidden * hidden) + vocab * hidden
                info["estimated_parameters"] = approx_params
                info["estimated_parameters_b"] = round(approx_params / 1e9, 2)

            tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                revision=self.revision,
                trust_remote_code=self.trust_remote_code,
            )
            info["tokenizer_vocab_size"] = len(tokenizer)
            info["has_chat_template"] = hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None

            if not info.get("has_chat_template"):
                warnings.append("Model tokenizer has no chat template; multi-turn training may require manual formatting")

            if self.trust_remote_code:
                warnings.append("trust_remote_code=True: model may execute arbitrary Python")

        except Exception as e:
            errors.append(f"Failed to load model config: {e}")

        return ValidationResult(valid=not errors, errors=errors, warnings=warnings, info=info)

    def load_tokenizer(self) -> Any:
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                revision=self.revision,
                trust_remote_code=self.trust_remote_code,
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        return self._tokenizer

    def load_model(self, purpose: str = "inference", **kwargs) -> Any:
        import torch
        from transformers import AutoModelForCausalLM

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (
            torch.float16 if torch.cuda.is_available() else torch.float32
        )
        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "trust_remote_code": self.trust_remote_code,
        }
        if torch.cuda.is_available():
            load_kwargs["device_map"] = "auto"

        load_kwargs.update(kwargs)

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            revision=self.revision,
            **load_kwargs,
        )
        return self._model

    def generate(self, prompts: list[str], config: GenerationConfig | None = None) -> list[str]:
        import torch
        config = config or GenerationConfig()
        tokenizer = self.load_tokenizer()
        model = self._model
        if model is None:
            model = self.load_model(purpose="inference")
        model.eval()
        device = next(model.parameters()).device

        outputs = []
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=config.max_new_tokens,
                    temperature=config.temperature if config.do_sample else 1.0,
                    top_p=config.top_p if config.do_sample else 1.0,
                    do_sample=config.do_sample,
                    repetition_penalty=config.repetition_penalty,
                )
            new_tokens = generated[0, inputs["input_ids"].shape[1]:]
            outputs.append(tokenizer.decode(new_tokens, skip_special_tokens=True))
        return outputs

    def estimate_resources(self, training_config: dict | None = None) -> ResourceEstimate:
        """Estimate VRAM/RAM requirements based on model size and training config."""
        validation = self.validate()
        info = validation.info
        params_b = info.get("estimated_parameters_b", 1.0)

        # Base model memory (fp16 = 2 bytes/param)
        base_memory_gb = params_b * 2

        suggestions: list[str] = []
        peft_mode = (training_config or {}).get("peft_mode", "lora")
        lora_r = (training_config or {}).get("lora_r", 16)

        if peft_mode in ("lora", "qlora"):
            # LoRA: base model + small adapter overhead + optimizer states
            if peft_mode == "qlora":
                # 4-bit quantized base + LoRA adapters
                peak_vram = params_b * 0.5 + 2  # 4-bit model + overhead
            else:
                peak_vram = base_memory_gb + 2  # fp16 model + LoRA overhead
            trainable_params = int(params_b * 1e9 * 0.01 * (lora_r / 16))  # rough estimate
        else:
            # Full fine-tuning: model + gradients + optimizer states
            peak_vram = base_memory_gb * 4
            trainable_params = int(params_b * 1e9)

        fits = True
        try:
            import torch
            if torch.cuda.is_available():
                vram_total = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
                if peak_vram > vram_total * 0.9:
                    fits = False
                    suggestions.append(f"Estimated {peak_vram:.1f} GB VRAM needed but only {vram_total:.1f} GB available")
                    if peft_mode != "qlora":
                        suggestions.append("Consider using QLoRA to reduce memory by ~75%")
                    suggestions.append("Try reducing batch size or sequence length")
                    suggestions.append("Enable gradient checkpointing")
        except Exception:
            pass

        return ResourceEstimate(
            peak_vram_gb=round(peak_vram, 1),
            system_ram_gb=round(base_memory_gb * 1.5, 1),
            disk_gb=round(base_memory_gb * 3, 1),
            trainable_parameters=trainable_params,
            total_parameters=int(params_b * 1e9),
            checkpoint_size_gb=round(peak_vram * 0.3, 1),
            fits_in_memory=fits,
            suggestions=suggestions,
        )

    def health_check(self) -> HealthCheckResult:
        import time
        start = time.monotonic()
        try:
            validation = self.validate()
            elapsed = (time.monotonic() - start) * 1000
            if validation.valid:
                return HealthCheckResult(healthy=True, message="Model accessible", latency_ms=elapsed)
            return HealthCheckResult(healthy=False, message="; ".join(validation.errors), latency_ms=elapsed)
        except Exception as e:
            elapsed = (time.monotonic() - start) * 1000
            return HealthCheckResult(healthy=False, message=str(e), latency_ms=elapsed)

    def get_metadata(self) -> dict[str, Any]:
        validation = self.validate()
        return {
            "provider": self.provider.value,
            "model_id": self.model_id,
            "revision": self.revision,
            **validation.info,
        }


class OllamaAdapter(ModelAdapter):
    """Adapter for Ollama-served models."""

    provider = ModelProvider.OLLAMA

    def __init__(self, model_name: str, base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")

    def validate(self) -> ValidationResult:
        import requests
        errors = []
        info: dict[str, Any] = {"model_name": self.model_name}
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
            if self.model_name not in models and f"{self.model_name}:latest" not in models:
                # Check without tag
                base_names = [m.split(":")[0] for m in models]
                if self.model_name.split(":")[0] not in base_names:
                    errors.append(f"Model '{self.model_name}' not found in Ollama. Available: {models[:10]}")
            info["available_models"] = models[:20]
        except Exception as e:
            errors.append(f"Cannot connect to Ollama at {self.base_url}: {e}")

        return ValidationResult(valid=not errors, errors=errors, info=info)

    def load_tokenizer(self) -> Any:
        raise NotImplementedError("Ollama models do not expose a tokenizer directly")

    def load_model(self, purpose: str = "inference", **kwargs) -> Any:
        return None  # Ollama models are accessed through API only

    def generate(self, prompts: list[str], config: GenerationConfig | None = None) -> list[str]:
        import requests
        config = config or GenerationConfig()
        outputs = []
        for prompt in prompts:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": config.temperature,
                        "top_p": config.top_p,
                        "top_k": config.top_k,
                        "num_predict": config.max_new_tokens,
                        "repeat_penalty": config.repetition_penalty,
                    },
                },
                timeout=120,
            )
            resp.raise_for_status()
            outputs.append(resp.json().get("response", ""))
        return outputs

    def estimate_resources(self, training_config: dict | None = None) -> ResourceEstimate:
        return ResourceEstimate(
            suggestions=["Ollama models are inference-only; training requires local weights"]
        )

    def health_check(self) -> HealthCheckResult:
        import time
        import requests
        start = time.monotonic()
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            elapsed = (time.monotonic() - start) * 1000
            if resp.ok:
                return HealthCheckResult(healthy=True, message="Ollama is running", latency_ms=elapsed)
            return HealthCheckResult(healthy=False, message=f"Status {resp.status_code}", latency_ms=elapsed)
        except Exception as e:
            elapsed = (time.monotonic() - start) * 1000
            return HealthCheckResult(healthy=False, message=str(e), latency_ms=elapsed)


class OpenAICompatibleAdapter(ModelAdapter):
    """Adapter for OpenAI-compatible API endpoints (OpenAI, vLLM, Together, etc.)."""

    provider = ModelProvider.OPENAI_API

    def __init__(self, model_id: str, base_url: str = "https://api.openai.com/v1",
                 api_key: str | None = None):
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def validate(self) -> ValidationResult:
        import requests
        errors = []
        info: dict[str, Any] = {"model_id": self.model_id, "base_url": self.base_url}
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            resp = requests.get(f"{self.base_url}/models", headers=headers, timeout=10)
            if resp.ok:
                models_data = resp.json().get("data", [])
                available = [m.get("id", "") for m in models_data]
                info["available_models_count"] = len(available)
                if self.model_id not in available and available:
                    info["note"] = f"Model '{self.model_id}' not in list; may still work if endpoint allows it"
            else:
                info["note"] = "Could not list models (may still work for generation)"
        except Exception as e:
            info["note"] = f"Could not verify model availability: {e}"

        return ValidationResult(valid=not errors, errors=errors, info=info)

    def load_tokenizer(self) -> Any:
        raise NotImplementedError("Remote API models do not expose a tokenizer")

    def load_model(self, purpose: str = "inference", **kwargs) -> Any:
        return None  # API models don't have local weights

    def generate(self, prompts: list[str], config: GenerationConfig | None = None) -> list[str]:
        import requests
        config = config or GenerationConfig()
        outputs = []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        for prompt in prompts:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json={
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": config.max_new_tokens,
                    "temperature": config.temperature,
                    "top_p": config.top_p,
                },
                timeout=120,
            )
            resp.raise_for_status()
            outputs.append(resp.json()["choices"][0]["message"]["content"])
        return outputs

    def estimate_resources(self, training_config: dict | None = None) -> ResourceEstimate:
        return ResourceEstimate(
            suggestions=["Remote API models cannot be trained locally; use for teacher generation only"]
        )

    def health_check(self) -> HealthCheckResult:
        import time
        import requests
        start = time.monotonic()
        try:
            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            resp = requests.get(f"{self.base_url}/models", headers=headers, timeout=5)
            elapsed = (time.monotonic() - start) * 1000
            return HealthCheckResult(healthy=resp.ok, message=f"Status {resp.status_code}", latency_ms=elapsed)
        except Exception as e:
            elapsed = (time.monotonic() - start) * 1000
            return HealthCheckResult(healthy=False, message=str(e), latency_ms=elapsed)


class GGUFAdapter(ModelAdapter):
    """Adapter for local GGUF model files (llama.cpp / Ollama compatible)."""

    provider = ModelProvider.GGUF

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)

    def validate(self) -> ValidationResult:
        errors = []
        info: dict[str, Any] = {"file_path": str(self.file_path)}

        if not self.file_path.exists():
            errors.append(f"GGUF file not found: {self.file_path}")
        elif not self.file_path.suffix.lower() == ".gguf":
            errors.append(f"Expected .gguf extension, got: {self.file_path.suffix}")
        else:
            info["file_size_bytes"] = self.file_path.stat().st_size
            info["file_size_gb"] = round(self.file_path.stat().st_size / (1024**3), 2)

        return ValidationResult(valid=not errors, errors=errors, info=info)

    def load_tokenizer(self) -> Any:
        raise NotImplementedError("GGUF models don't expose a Python tokenizer directly")

    def load_model(self, purpose: str = "inference", **kwargs) -> Any:
        return None  # GGUF models are served by llama.cpp / Ollama

    def generate(self, prompts: list[str], config: GenerationConfig | None = None) -> list[str]:
        raise NotImplementedError("Use Ollama or llama.cpp server to generate from GGUF files")

    def estimate_resources(self, training_config: dict | None = None) -> ResourceEstimate:
        info = self.validate().info
        size_gb = info.get("file_size_gb", 0)
        return ResourceEstimate(
            system_ram_gb=round(size_gb * 1.2, 1),
            disk_gb=size_gb,
            suggestions=["GGUF models are inference-only; convert back to HF format for training"]
        )

    def health_check(self) -> HealthCheckResult:
        if self.file_path.exists():
            return HealthCheckResult(healthy=True, message="GGUF file exists")
        return HealthCheckResult(healthy=False, message="GGUF file not found")


def create_adapter(provider: str, **kwargs) -> ModelAdapter:
    """Factory for creating the appropriate model adapter."""
    providers = {
        "huggingface": lambda: HuggingFaceAdapter(
            model_id=kwargs["model_id"],
            revision=kwargs.get("revision"),
            trust_remote_code=kwargs.get("trust_remote_code", False),
        ),
        "local_dir": lambda: HuggingFaceAdapter(
            model_id=kwargs["model_id"],
            trust_remote_code=kwargs.get("trust_remote_code", False),
        ),
        "gguf": lambda: GGUFAdapter(file_path=kwargs["file_path"]),
        "ollama": lambda: OllamaAdapter(
            model_name=kwargs["model_name"],
            base_url=kwargs.get("base_url", "http://localhost:11434"),
        ),
        "openai_api": lambda: OpenAICompatibleAdapter(
            model_id=kwargs["model_id"],
            base_url=kwargs.get("base_url", "https://api.openai.com/v1"),
            api_key=kwargs.get("api_key"),
        ),
        "custom_api": lambda: OpenAICompatibleAdapter(
            model_id=kwargs["model_id"],
            base_url=kwargs["base_url"],
            api_key=kwargs.get("api_key"),
        ),
    }

    if provider not in providers:
        raise ValueError(f"Unknown provider: {provider}. Supported: {list(providers.keys())}")

    return providers[provider]()
