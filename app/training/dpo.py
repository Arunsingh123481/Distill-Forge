"""
training/dpo.py — Direct Preference Optimization data preparation and config.

DPO converts preference pairs (chosen/rejected) into a training signal without
a separate reward model.  This module handles:
1. Validating and structuring preference datasets
2. Generating DPO configs compatible with TRL's DPOTrainer
3. Generating synthetic preference pairs from teacher outputs

Reference: Rafailov et al. "Direct Preference Optimization" (2023)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..observability import get_logger

log = get_logger("training.dpo")


@dataclass
class DPOConfig:
    """Configuration for a DPO training run."""
    student_model: str
    train_jsonl: str
    output_dir: str
    beta: float = 0.1               # KL penalty coefficient
    learning_rate: float = 5e-7
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_length: int = 1024
    max_prompt_length: int = 512
    peft_mode: str = "lora"         # "lora" | "qlora" | "full"
    lora_r: int = 16
    lora_alpha: int = 32
    seed: int = 42
    loss_type: str = "sigmoid"      # "sigmoid" | "ipo" | "kto_pair"

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


@dataclass
class PreferencePair:
    """A single DPO training example: prompt + chosen + rejected."""
    prompt: str
    chosen: str                     # better response
    rejected: str                   # worse response
    system: str = ""
    score_chosen: Optional[float] = None
    score_rejected: Optional[float] = None
    source: str = "manual"          # "manual" | "generated" | "judge"


def validate_preference_dataset(records: list[dict[str, Any]]) -> tuple[list[PreferencePair], list[dict]]:
    """
    Validate a preference dataset. Accepts multiple formats:
    - {"prompt": ..., "chosen": ..., "rejected": ...}
    - {"messages": [...], "chosen": [...], "rejected": [...]}
    - {"input": ..., "output": {"chosen": ..., "rejected": ...}}

    Returns (valid_pairs, errors)
    """
    valid: list[PreferencePair] = []
    errors: list[dict] = []

    for i, record in enumerate(records):
        try:
            # Format 1: flat prompt/chosen/rejected
            if "prompt" in record and "chosen" in record and "rejected" in record:
                pair = PreferencePair(
                    prompt=str(record["prompt"]),
                    chosen=str(record["chosen"]),
                    rejected=str(record["rejected"]),
                    system=record.get("system", ""),
                    score_chosen=record.get("score_chosen"),
                    score_rejected=record.get("score_rejected"),
                )
                valid.append(pair)
                continue

            # Format 2: messages + chosen + rejected (lists)
            if "messages" in record:
                msgs = record["messages"]
                prompt_msgs = [m for m in msgs if m.get("role") != "assistant"]
                prompt = "\n".join(m.get("content", "") for m in prompt_msgs)
                chosen = str(record.get("chosen", ""))
                rejected = str(record.get("rejected", ""))
                if prompt and chosen and rejected:
                    valid.append(PreferencePair(prompt=prompt, chosen=chosen, rejected=rejected))
                    continue

            errors.append({"index": i, "reason": "Missing required fields: prompt/chosen/rejected or messages/chosen/rejected"})
        except Exception as e:
            errors.append({"index": i, "reason": str(e)})

    return valid, errors


def generate_preference_pairs_from_outputs(
    prompts: list[str],
    good_outputs: list[str],
    bad_outputs: list[str],
    system: str = "",
) -> list[PreferencePair]:
    """
    Create preference pairs from pre-generated good/bad outputs.
    Good outputs come from the teacher; bad outputs from a weaker baseline.
    """
    if len(prompts) != len(good_outputs) or len(prompts) != len(bad_outputs):
        raise ValueError("prompts, good_outputs, and bad_outputs must have the same length")

    return [
        PreferencePair(
            prompt=prompt,
            chosen=good,
            rejected=bad,
            system=system,
            source="generated",
        )
        for prompt, good, bad in zip(prompts, good_outputs, bad_outputs)
    ]


def pairs_to_jsonl(pairs: list[PreferencePair]) -> str:
    """Serialize preference pairs to JSONL for TRL's DPOTrainer."""
    lines = []
    for pair in pairs:
        record: dict[str, Any] = {
            "prompt": pair.prompt,
            "chosen": pair.chosen,
            "rejected": pair.rejected,
        }
        if pair.system:
            record["system"] = pair.system
        lines.append(json.dumps(record, ensure_ascii=False))
    return "\n".join(lines)


def save_preference_dataset(pairs: list[PreferencePair], path: str) -> str:
    """Save preference pairs as JSONL. Returns the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(pairs_to_jsonl(pairs), encoding="utf-8")
    log.info("dpo_dataset_saved", extra={"path": path, "count": len(pairs)})
    return path


def build_dpo_trainer_args(cfg: DPOConfig) -> dict[str, Any]:
    """
    Returns a dict of kwargs for TRL's DPOConfig / DPOTrainer.
    Actual training requires torch + transformers + trl in the environment.
    """
    return {
        "model_name_or_path": cfg.student_model,
        "beta": cfg.beta,
        "learning_rate": cfg.learning_rate,
        "num_train_epochs": cfg.num_train_epochs,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "max_length": cfg.max_length,
        "max_prompt_length": cfg.max_prompt_length,
        "output_dir": cfg.output_dir,
        "loss_type": cfg.loss_type,
        "seed": cfg.seed,
        "report_to": "none",
        "save_strategy": "epoch",
        "logging_steps": 10,
        "bf16": True,
        "gradient_checkpointing": True,
    }
