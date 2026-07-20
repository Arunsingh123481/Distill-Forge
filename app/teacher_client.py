"""
teacher_client.py — pluggable "teacher" backends, used only when the uploaded
dataset is prompt-only and needs synthetic responses generated before SFT
(see schema_detect.Shape.PROMPT_ONLY).

Every client implements the same tiny interface — generate_batch(prompts) ->
list[str] — so the rest of the pipeline never needs to know which provider is
behind it. Three implementations are provided:

  AnthropicTeacherClient           closed-API teacher (any Claude model)
  OpenAICompatibleTeacherClient    OpenAI, vLLM's OpenAI-compatible server,
                                   Together, Groq, etc. — anything speaking
                                   the /chat/completions wire format
  LocalHFTeacherClient             an open-weight teacher loaded locally —
                                   the *only* option that also supports true
                                   logit-level distillation (distill_loss.py),
                                   since it can hand back logits, not just text

NOTE: model IDs are required constructor arguments (no silent defaults) —
pick your own teacher explicitly rather than inheriting a hardcoded one that
might be stale or wrong for your use case.
"""
from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass


@dataclass
class ChatPrompt:
    user: str
    system: "str | None" = None


class TeacherClient(ABC):
    max_concurrency: int = 8
    max_retries: int = 5

    @abstractmethod
    def _call_one(self, prompt: ChatPrompt) -> str:
        ...

    def generate_batch(self, prompts: list[ChatPrompt]) -> list[str]:
        """Order-preserving concurrent generation with per-request retry."""
        results: list["str | None"] = [None] * len(prompts)
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            futures = {pool.submit(self._with_retry, p): i for i, p in enumerate(prompts)}
            for fut in as_completed(futures):
                results[futures[fut]] = fut.result()
        return results  # type: ignore[return-value]

    def _with_retry(self, prompt: ChatPrompt) -> str:
        delay = 1.0
        last_exc: "Exception | None" = None
        for _ in range(self.max_retries):
            try:
                return self._call_one(prompt)
            except Exception as e:  # noqa: BLE001 - deliberately broad: retry any transient error
                last_exc = e
                time.sleep(delay)
                delay = min(delay * 2, 30)
        raise RuntimeError(f"teacher generation failed after {self.max_retries} attempts") from last_exc


class AnthropicTeacherClient(TeacherClient):
    def __init__(self, model: str, api_key: "str | None" = None, max_tokens: int = 1024):
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError("pip install anthropic to use AnthropicTeacherClient") from e
        self._client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
        self.model = model
        self.max_tokens = max_tokens

    def _call_one(self, prompt: ChatPrompt) -> str:
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=prompt.system or "",
            messages=[{"role": "user", "content": prompt.user}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")


class OpenAICompatibleTeacherClient(TeacherClient):
    """Works with OpenAI, a vLLM OpenAI-compatible server, Together, etc. —
    anything that implements POST {base_url}/chat/completions."""

    def __init__(self, model: str, base_url: str, api_key: "str | None" = None, max_tokens: int = 1024):
        import requests
        self._requests = requests
        self.model, self.base_url, self.max_tokens = model, base_url.rstrip("/"), max_tokens
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def _call_one(self, prompt: ChatPrompt) -> str:
        messages = []
        if prompt.system:
            messages.append({"role": "system", "content": prompt.system})
        messages.append({"role": "user", "content": prompt.user})
        resp = self._requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": messages, "max_tokens": self.max_tokens},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


class LocalHFTeacherClient(TeacherClient):
    """Loads an open-weight teacher locally. This is the only client that
    also exposes raw logits (via `.model` / `.tokenizer`), which train.py
    needs for logit-level KD — see distill_loss.py for the vocab-match
    requirement that implies."""

    max_concurrency = 1  # one big model on the GPU; batch inside _call_one if you need throughput

    def __init__(self, model_path: str, device: str = "cuda", dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=getattr(torch, dtype),
            device_map=device,
            trust_remote_code=False,
        ).eval()

    def _call_one(self, prompt: ChatPrompt) -> str:
        import torch
        messages = ([{"role": "system", "content": prompt.system}] if prompt.system else [])
        messages.append({"role": "user", "content": prompt.user})
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=1024, do_sample=False)
        return self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

