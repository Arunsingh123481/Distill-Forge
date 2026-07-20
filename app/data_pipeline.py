"""
data_pipeline.py — turns validated records (from schema_detect.py) into
canonical chat-format training data, deduplicates, filters, splits into
train/val, and writes JSONL shards ready for train.py.

Kept dependency-free (stdlib only) on purpose: tokenization and chat-template
rendering happen later, in train.py, using the *student* model's own
tokenizer — this module never needs torch/transformers to run.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .schema_detect import Shape


def to_messages(shape: str, data: dict) -> list[dict]:
    """Convert one validated record of any known shape into canonical
    OpenAI/HF-style messages: [{"role": ..., "content": ...}, ...]."""
    if shape == Shape.CHAT_MESSAGES.value:
        return [{"role": m["role"], "content": m["content"]} for m in data["messages"]]

    if shape == Shape.ALPACA.value:
        user_turn = data["instruction"]
        if data.get("input"):
            user_turn += "\n\n" + data["input"]
        return [
            {"role": "user", "content": user_turn},
            {"role": "assistant", "content": data["output"]},
        ]

    if shape == Shape.PROMPT_RESPONSE.value:
        msgs = []
        if data.get("system"):
            msgs.append({"role": "system", "content": data["system"]})
        msgs.append({"role": "user", "content": data["prompt"]})
        answer = data.get("response") or data.get("output")
        msgs.append({"role": "assistant", "content": answer})
        return msgs

    if shape == Shape.PROMPT_ONLY.value:
        msgs = []
        if data.get("system"):
            msgs.append({"role": "system", "content": data["system"]})
        msgs.append({"role": "user", "content": data["prompt"]})
        return msgs  # assistant turn gets filled in later, by teacher_client.py

    raise ValueError(f"unknown shape: {shape}")


def _hash_messages(messages: list[dict]) -> str:
    norm = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


@dataclass
class PipelineStats:
    input_records: int = 0
    deduped: int = 0
    filtered_short: int = 0
    filtered_long: int = 0
    final_train: int = 0
    final_val: int = 0

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def build_dataset(
    canonical_records: Iterable[dict],  # [{"shape":, "data":}, ...] from schema_detect.detect()
    *,
    seed: int = 13,
    val_ratio: float = 0.05,
    min_chars: int = 2,
    max_chars: int = 20_000,
) -> tuple[list[list[dict]], list[list[dict]], PipelineStats]:
    stats = PipelineStats()
    seen_hashes: set[str] = set()
    kept: list[list[dict]] = []

    for rec in canonical_records:
        stats.input_records += 1
        messages = to_messages(rec["shape"], rec["data"])

        total_len = sum(len(m["content"]) for m in messages)
        if total_len < min_chars:
            stats.filtered_short += 1
            continue
        if total_len > max_chars:
            stats.filtered_long += 1
            continue

        h = _hash_messages(messages)
        if h in seen_hashes:
            stats.deduped += 1
            continue
        seen_hashes.add(h)
        kept.append(messages)

    rng = random.Random(seed)
    rng.shuffle(kept)
    n_val = max(1, int(len(kept) * val_ratio)) if len(kept) > 20 else 0
    val, train = kept[:n_val], kept[n_val:]

    stats.final_train, stats.final_val = len(train), len(val)
    return train, val, stats


def write_jsonl(path: "str | Path", examples: list[list[dict]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for messages in examples:
            f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")


