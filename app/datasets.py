from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from .store import JsonStore, utc_now

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_RECORDS = 100_000
PROMPT_FIELDS = ("prompt", "instruction", "question", "input", "text")
RESPONSE_FIELDS = ("response", "answer", "output", "completion", "target")


class DatasetError(ValueError):
    pass


def parse_dataset(raw: bytes, filename: str) -> tuple[list[Any], str]:
    if len(raw) > MAX_UPLOAD_BYTES:
        raise DatasetError("The upload exceeds the 25 MB limit.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetError("The dataset must be UTF-8 encoded.") from exc
    if not text.strip():
        raise DatasetError("The uploaded dataset is empty.")

    suffix = Path(filename or "").suffix.lower()
    if suffix not in {".json", ".jsonl", ".ndjson", ""}:
        raise DatasetError("Only JSON and JSONL files are supported.")

    if suffix in {".jsonl", ".ndjson"}:
        records: list[Any] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DatasetError(
                    f"Invalid JSON on line {line_number}: {exc.msg}."
                ) from exc
        source_format = "jsonl"
    else:
        try:
            payload = json.loads(text)
            source_format = "json"
        except json.JSONDecodeError:
            records = []
            for line_number, line in enumerate(text.splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise DatasetError(
                        f"Invalid JSON or JSONL near line {line_number}: {exc.msg}."
                    ) from exc
            source_format = "jsonl"
        else:
            if isinstance(payload, list):
                records = payload
            elif isinstance(payload, dict):
                records = _extract_record_list(payload)
            else:
                raise DatasetError("The JSON root must be an array or object.")

    if not records:
        raise DatasetError("No records were found in the dataset.")
    if len(records) > MAX_RECORDS:
        raise DatasetError(f"Datasets are limited to {MAX_RECORDS:,} records.")
    return records, source_format


def _extract_record_list(payload: dict[str, Any]) -> list[Any]:
    for key in ("records", "data", "items", "examples", "conversations"):
        candidate = payload.get(key)
        if isinstance(candidate, list):
            return candidate
    if _looks_like_record(payload):
        return [payload]
    raise DatasetError(
        "Could not find a record array. Use a JSON array or a records/data/items key."
    )


def _looks_like_record(value: dict[str, Any]) -> bool:
    keys = set(value)
    return bool(
        keys.intersection(PROMPT_FIELDS)
        or keys.intersection(RESPONSE_FIELDS)
        or "messages" in keys
    )


def _clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", value).strip()


def normalize_record(record: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(record, dict):
        return None, "record is not an object"

    messages = record.get("messages")
    if isinstance(messages, list):
        cleaned_messages: list[dict[str, str]] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = _clean_text(message.get("role")).lower()
            content = _clean_text(message.get("content"))
            if role in {"system", "user", "assistant"} and content:
                cleaned_messages.append({"role": role, "content": content})
        assistant_positions = [
            index
            for index, message in enumerate(cleaned_messages)
            if message["role"] == "assistant"
        ]
        if not assistant_positions:
            return None, "messages contain no assistant response"
        response_index = assistant_positions[-1]
        response = cleaned_messages[response_index]["content"]
        preceding = cleaned_messages[:response_index]
        user_messages = [
            message["content"] for message in preceding if message["role"] == "user"
        ]
        if not user_messages:
            return None, "messages contain no user prompt before the assistant response"
        prompt = user_messages[-1]
        normalized_messages = preceding + [
            {"role": "assistant", "content": response}
        ]
        return {
            "prompt": prompt,
            "response": response,
            "messages": normalized_messages,
        }, None

    prompt = ""
    prompt_field = ""
    for field in PROMPT_FIELDS:
        candidate = _clean_text(record.get(field))
        if candidate:
            prompt = candidate
            prompt_field = field
            break
    response = ""
    response_field = ""
    for field in RESPONSE_FIELDS:
        candidate = _clean_text(record.get(field))
        if candidate:
            response = candidate
            response_field = field
            break

    instruction = _clean_text(record.get("instruction"))
    input_text = _clean_text(record.get("input"))
    if instruction and input_text and prompt_field == "instruction":
        prompt = f"{instruction}\n\nInput: {input_text}"

    if not prompt:
        return None, "missing prompt/instruction/question/input text"
    if not response:
        return None, "missing response/answer/output/completion text"

    normalized: dict[str, Any] = {"prompt": prompt, "response": response}
    system = _clean_text(record.get("system"))
    if system:
        normalized["messages"] = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
    normalized["source_fields"] = {
        "prompt": prompt_field,
        "response": response_field,
    }
    return normalized, None


def normalize_records(
    records: list[Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    normalized: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        clean, issue = normalize_record(record)
        if clean is None:
            if len(issues) < 100:
                issues.append({"index": index, "reason": issue})
        else:
            normalized.append(clean)
    return normalized, issues


def _fingerprint(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        canonical = json.dumps(
            {"prompt": record["prompt"], "response": record["response"]},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        digest.update(canonical.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def analyze_records(
    normalized: list[dict[str, Any]],
    *,
    total_count: int,
    issues: list[dict[str, Any]],
) -> dict[str, Any]:
    pairs = [(row["prompt"], row["response"]) for row in normalized]
    pair_counts = Counter(pairs)
    duplicate_count = sum(count - 1 for count in pair_counts.values() if count > 1)
    prompt_lengths = [len(row["prompt"]) for row in normalized]
    response_lengths = [len(row["response"]) for row in normalized]
    valid_count = len(normalized)
    coverage = valid_count / max(total_count, 1)
    uniqueness = (valid_count - duplicate_count) / max(valid_count, 1)
    size_factor = min(valid_count / 100.0, 1.0)
    quality_score = round(100 * (0.55 * coverage + 0.3 * uniqueness + 0.15 * size_factor))
    warnings: list[str] = []
    if valid_count < 10:
        warnings.append("Fewer than 10 valid examples; suitable for a pipeline check only.")
    elif valid_count < 100:
        warnings.append("Fewer than 100 valid examples; expect limited model improvement.")
    if duplicate_count:
        warnings.append(f"{duplicate_count} duplicate prompt/response pairs were detected.")
    if issues:
        warnings.append(f"{len(issues)} records could not be normalized.")
    if response_lengths and sum(response_lengths) / len(response_lengths) < 20:
        warnings.append("Responses are very short on average.")

    return {
        "valid_count": valid_count,
        "invalid_count": total_count - valid_count,
        "duplicate_count": duplicate_count,
        "average_prompt_chars": round(sum(prompt_lengths) / max(valid_count, 1), 1),
        "average_response_chars": round(
            sum(response_lengths) / max(valid_count, 1), 1
        ),
        "chat_record_count": sum(1 for row in normalized if "messages" in row),
        "quality_score": quality_score,
        "warnings": warnings,
        "issues": issues[:20],
    }


def create_dataset(
    store: JsonStore,
    *,
    name: str,
    filename: str,
    source_format: str,
    raw_records: list[Any],
) -> dict[str, Any]:
    normalized, issues = normalize_records(raw_records)
    if not normalized:
        explanation = issues[0]["reason"] if issues else "no supported records"
        raise DatasetError(f"No trainable prompt/response pairs were found: {explanation}.")

    analysis = analyze_records(
        normalized, total_count=len(raw_records), issues=issues
    )
    dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
    timestamp = utc_now()
    safe_name = _clean_text(name) or Path(filename).stem or "Untitled dataset"
    fingerprint = _fingerprint(normalized)
    metadata = {
        "id": dataset_id,
        "name": safe_name[:120],
        "filename": Path(filename).name[:240],
        "format": source_format,
        "record_count": len(raw_records),
        "valid_count": len(normalized),
        "invalid_count": len(raw_records) - len(normalized),
        "fields": ["prompt", "response"],
        "fingerprint": fingerprint,
        "quality": analysis,
        "preview": [
            {
                "prompt": row["prompt"][:300],
                "response": row["response"][:300],
            }
            for row in normalized[:3]
        ],
        "created_at": timestamp,
        "updated_at": timestamp,
    }
    store.save_records(dataset_id, normalized)

    def mutate(state: dict[str, Any]) -> dict[str, Any]:
        state["datasets"][dataset_id] = metadata
        return metadata

    stored = store.update(mutate)
    store.add_event(
        "dataset.created",
        f"Dataset “{safe_name}” was analyzed with {len(normalized)} valid records.",
        entity_id=dataset_id,
        details={"valid_count": len(normalized), "fingerprint": fingerprint},
    )
    return stored
