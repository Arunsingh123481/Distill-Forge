"""
eval_gate.py — runs before any artifact is offered for download. Two layers:

  1. heuristic degeneration checks (pure stdlib, always available) — catches
     the "training technically finished but the model outputs garbage" case.
  2. quantitative comparison against a held-out set (needs torch) — perplexity
     or exact-match, whichever fits the task. Left as an extension point;
     wire in your own task metric in _build_steps() (see main.py).

Either layer can fail the gate. Failing means: do not expose a download link,
surface the report to the user instead.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class GateReport:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def repetition_ratio(text: str, n: int = 4) -> float:
    """Fraction of n-grams that are exact repeats of an earlier n-gram in the
    same text — a cheap, effective proxy for the 'model stuck in a loop'
    failure mode that's common when a fine-tune goes wrong."""
    words = text.split()
    if len(words) < n * 2:
        return 0.0
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(grams)
    repeats = sum(c - 1 for c in counts.values() if c > 1)
    return repeats / len(grams)


_REFUSAL_PATTERNS = (
    r"\bi cannot\b", r"\bi can't\b", r"\bi'm not able to\b", r"\bas an ai\b",
    r"\bi don't have the ability\b",
)


def looks_like_refusal(text: str) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in _REFUSAL_PATTERNS)


def is_degenerate(text: str, *, min_chars: int = 3, repetition_threshold: float = 0.35) -> "tuple[bool, str | None]":
    stripped = text.strip()
    if len(stripped) < min_chars:
        return True, "output is empty or near-empty"
    if repetition_ratio(stripped) > repetition_threshold:
        return True, f"output is highly repetitive (>{repetition_threshold:.0%} repeated n-grams)"
    return False, None


def run_heuristic_gate(
    sample_outputs: list[str],
    *,
    max_degenerate_ratio: float = 0.05,
    max_refusal_ratio: float = 0.30,
) -> GateReport:
    """`sample_outputs` should be generations from the *fine-tuned* model on
    a held-out sample of prompts — not the training data itself."""
    if not sample_outputs:
        return GateReport(
            passed=False,
            reasons=["no generated student outputs were provided for evaluation"],
            metrics={"degenerate_ratio": None, "refusal_ratio": None},
        )

    reasons = []
    degenerate = [t for t in sample_outputs if is_degenerate(t)[0]]
    refusals = [t for t in sample_outputs if looks_like_refusal(t)]

    deg_ratio = len(degenerate) / len(sample_outputs)
    ref_ratio = len(refusals) / len(sample_outputs)

    if deg_ratio > max_degenerate_ratio:
        reasons.append(
            f"{deg_ratio:.0%} of sampled outputs look degenerate/repetitive "
            f"(threshold {max_degenerate_ratio:.0%})"
        )
    if ref_ratio > max_refusal_ratio:
        reasons.append(
            f"{ref_ratio:.0%} of sampled outputs look like generic refusals "
            f"(threshold {max_refusal_ratio:.0%}) — check if the teacher data itself was mostly refusals"
        )

    return GateReport(
        passed=not reasons, reasons=reasons,
        metrics={"degenerate_ratio": deg_ratio, "refusal_ratio": ref_ratio},
    )


def generate_adapter_samples(
    *,
    base_model: str,
    adapter_dir: str,
    jsonl_path: str,
    limit: int = 8,
) -> list[str]:
    """Generate deterministic responses from a trained PEFT adapter.

    Heavy ML imports stay inside the function so schema validation and the
    pure-Python tests remain usable on machines without the training stack.
    The source JSONL may be held-out data or (for very small datasets) a
    clearly labelled training-data smoke test.
    """
    import json
    from pathlib import Path

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [
        json.loads(line)
        for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:limit]
    if not rows:
        raise ValueError("no records are available for evaluation")

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    load_kwargs = {"torch_dtype": dtype, "trust_remote_code": False}
    if torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"
    base = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
    model = PeftModel.from_pretrained(base, adapter_dir).eval()
    device = next(model.parameters()).device
    outputs: list[str] = []
    try:
        for row in rows:
            messages = row["messages"]
            last_assistant = max(
                (index for index, message in enumerate(messages) if message["role"] == "assistant"),
                default=-1,
            )
            prompt_messages = messages[:last_assistant] if last_assistant >= 0 else messages
            if not any(message["role"] == "user" for message in prompt_messages):
                continue
            input_ids = tokenizer.apply_chat_template(
                prompt_messages,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                generated = model.generate(
                    input_ids,
                    max_new_tokens=256,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            outputs.append(
                tokenizer.decode(
                    generated[0, input_ids.shape[1]:],
                    skip_special_tokens=True,
                ).strip()
            )
    finally:
        del model
        del base
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return outputs
