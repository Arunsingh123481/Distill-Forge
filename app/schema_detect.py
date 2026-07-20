"""
schema_detect.py — Auto-detects and validates the shape of user-uploaded JSON.

This is what makes "just upload a JSON file" possible: the caller never has to
tell us their format up front. We accept a top-level JSON array (or an object
with a "data"/"records"/"examples" array inside it) and classify every record
into one of four known shapes:

  - "prompt_only"     {"prompt": str, "system"?: str}
                      -> needs a teacher model to generate the answer
  - "prompt_response" {"prompt": str, "response"|"output": str, "system"?: str}
                      -> already paired, single turn
  - "chat_messages"   {"messages": [{"role","content"}, ...]}
                      -> already paired, multi-turn
  - "alpaca"          {"instruction": str, "input"?: str, "output": str}
                      -> already paired, classic instruction-tuning format

Design goal: never silently coerce bad data. Every record either matches a
shape cleanly or is reported back with the exact index + reason, so a user
can fix their JSON instead of getting a mysteriously-bad model out the other
end. Zero third-party dependencies on purpose — this must run identically
whether or not the ML stack (torch/transformers/etc.) is installed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Shape(str, Enum):
    PROMPT_ONLY = "prompt_only"
    PROMPT_RESPONSE = "prompt_response"
    CHAT_MESSAGES = "chat_messages"
    ALPACA = "alpaca"
    INVALID = "invalid"


VALID_ROLES = {"system", "user", "assistant"}


@dataclass
class RecordError:
    index: int
    reason: str


@dataclass
class DetectionReport:
    dataset_shape: Shape
    total: int
    valid: int
    needs_teacher_generation: bool
    errors: list[RecordError] = field(default_factory=list)
    inconsistent: list[int] = field(default_factory=list)  # valid shape, but not the majority one
    records: list[dict] = field(default_factory=list)      # [{"shape": ..., "data": ...}, ...]


def _classify_one_strict(record: Any, index: int) -> tuple[Shape, str | None]:
    if not isinstance(record, dict):
        return Shape.INVALID, f"record is not a JSON object (got {type(record).__name__})"

    has_messages = "messages" in record
    has_instruction = "instruction" in record
    has_prompt = "prompt" in record
    answer_key = "response" if "response" in record else ("output" if "output" in record else None)

    # Priority order matters when a record has overlapping keys: messages > alpaca > prompt.
    if has_messages:
        msgs = record["messages"]
        if not isinstance(msgs, list) or not msgs:
            return Shape.INVALID, "'messages' must be a non-empty list"
        roles_seen: set[str] = set()
        for i, m in enumerate(msgs):
            if not isinstance(m, dict) or "role" not in m or "content" not in m:
                return Shape.INVALID, f"messages[{i}] missing 'role' or 'content'"
            if m["role"] not in VALID_ROLES:
                return Shape.INVALID, f"messages[{i}] has invalid role '{m['role']}'"
            if not isinstance(m["content"], str) or not m["content"].strip():
                return Shape.INVALID, f"messages[{i}] content must be a non-empty string"
            roles_seen.add(m["role"])
        if "user" not in roles_seen or "assistant" not in roles_seen:
            return Shape.INVALID, "'messages' needs at least one 'user' and one 'assistant' turn"
        return Shape.CHAT_MESSAGES, None

    if has_instruction:
        if not isinstance(record["instruction"], str) or not record["instruction"].strip():
            return Shape.INVALID, "'instruction' must be a non-empty string"
        if "output" not in record or not isinstance(record["output"], str) or not record["output"].strip():
            return Shape.INVALID, "alpaca-style records need a non-empty 'output'"
        if "input" in record and record["input"] is not None and not isinstance(record["input"], str):
            return Shape.INVALID, "'input' must be a string if present"
        return Shape.ALPACA, None

    if has_prompt:
        if not isinstance(record["prompt"], str) or not record["prompt"].strip():
            return Shape.INVALID, "'prompt' must be a non-empty string"
        if "system" in record and not isinstance(record["system"], str):
            return Shape.INVALID, "'system' must be a string if present"
        if answer_key:
            if not isinstance(record[answer_key], str) or not record[answer_key].strip():
                return Shape.INVALID, f"'{answer_key}' must be a non-empty string"
            return Shape.PROMPT_RESPONSE, None
        return Shape.PROMPT_ONLY, None

    return Shape.INVALID, (
        "unrecognized shape — expected one of: 'messages', "
        "'instruction'+'output', 'prompt', or 'prompt'+'response'/'output'"
    )


def _classify_one(record: Any, index: int) -> tuple[Shape, str | None, dict]:
    shape, err = _classify_one_strict(record, index)
    if shape is not Shape.INVALID:
        return shape, err, record if isinstance(record, dict) else {}

    if not isinstance(record, dict):
        return shape, err, {}

    output_keys = ['answer', 'response', 'completion', 'output', 'target']
    input_keys = ['question', 'query', 'input', 'text', 'instruction', 'prompt']
    context_keys = ['context', 'system', 'background']

    found_out = next((k for k in output_keys if k in record), None)
    found_in = next((k for k in input_keys if k in record), None)

    if found_out and found_in:
        out_val = record[found_out]
        in_val = record[found_in]
        
        if isinstance(out_val, str) and out_val.strip() and isinstance(in_val, str) and in_val.strip():
            found_ctx = next((k for k in context_keys if k in record), None)
            
            prompt_str = in_val.strip()
            system_str = ""
            
            if found_ctx:
                ctx_val = record[found_ctx]
                if isinstance(ctx_val, str) and ctx_val.strip():
                    if found_ctx == "system":
                        system_str = ctx_val.strip()
                    else:
                        prompt_str = f"Context:\n{ctx_val.strip()}\n\nQuestion:\n{prompt_str}"

            mapped_rec = {
                "prompt": prompt_str,
                "response": out_val.strip()
            }
            if system_str:
                mapped_rec["system"] = system_str
                
            return Shape.PROMPT_RESPONSE, None, mapped_rec

    return Shape.INVALID, err, record


def detect(payload: Any) -> DetectionReport:
    """Top-level entry point. `payload` is already-`json.loads()`'d content."""
    if isinstance(payload, dict):
        for key in ("data", "records", "examples"):
            if key in payload and isinstance(payload[key], list):
                payload = payload[key]
                break

    if not isinstance(payload, list) or not payload:
        return DetectionReport(
            dataset_shape=Shape.INVALID, total=0, valid=0,
            needs_teacher_generation=False,
            errors=[RecordError(0, "top-level JSON must be a non-empty array of records "
                                    "(or an object with a 'data'/'records'/'examples' array)")],
        )

    shape_counts: dict[Shape, int] = {}
    errors: list[RecordError] = []
    per_record_shape: list[Shape] = []
    mapped_records: list[dict] = []

    for i, rec in enumerate(payload):
        shape, err, mapped_rec = _classify_one(rec, i)
        per_record_shape.append(shape)
        mapped_records.append(mapped_rec)
        if shape is Shape.INVALID:
            errors.append(RecordError(i, err or "invalid record"))
        else:
            shape_counts[shape] = shape_counts.get(shape, 0) + 1

    if not shape_counts:
        return DetectionReport(
            dataset_shape=Shape.INVALID, total=len(payload), valid=0,
            needs_teacher_generation=False, errors=errors,
        )

    # ``dict`` preserves insertion order, so ties resolve to the first valid
    # shape seen in the upload.  ``dataset_shape`` remains a useful dominant
    # shape summary for existing callers, while ``records`` below retains
    # every valid row with its own actual shape.
    majority_shape = max(shape_counts, key=lambda s: shape_counts[s])
    inconsistent = [i for i, s in enumerate(per_record_shape)
                     if s is not Shape.INVALID and s is not majority_shape]

    records = [
        {"shape": per_record_shape[i].value, "data": mapped_records[i]}
        for i, _ in enumerate(payload)
        if per_record_shape[i] is not Shape.INVALID
    ]

    return DetectionReport(
        dataset_shape=majority_shape,
        total=len(payload),
        valid=sum(shape_counts.values()),
        needs_teacher_generation=(Shape.PROMPT_ONLY in shape_counts),
        errors=errors,
        inconsistent=inconsistent,
        records=records,
    )

