"""
datasets/cleaner.py — Configurable 18-step cleaning pipeline.

Each operation is independent and can be enabled/disabled.  The pipeline
tracks records before/after each step and provides removal reasons so
users understand exactly what was changed and why.

Source datasets are never modified.  Cleaning always produces a new
immutable dataset version.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class CleaningResult:
    """Result of a single cleaning operation."""
    operation: str
    records_before: int
    records_after: int
    removed_count: int
    reason: str
    sample_removed: list[dict] = field(default_factory=list)


@dataclass
class CleaningReport:
    """Full report of all cleaning operations applied."""
    total_before: int
    total_after: int = 0
    operations: list[CleaningResult] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)

    @property
    def total_removed(self) -> int:
        return self.total_before - self.total_after


# ── Individual cleaning operations ──────────────────────────────────

def _text_from_record(record: dict) -> str:
    """Extract all text content from a record for analysis."""
    data = record.get("data", record)
    parts = []
    if isinstance(data, dict):
        for key in ("prompt", "response", "output", "instruction", "input", "content"):
            if key in data and isinstance(data[key], str):
                parts.append(data[key])
        if "messages" in data and isinstance(data["messages"], list):
            for msg in data["messages"]:
                if isinstance(msg, dict) and "content" in msg:
                    parts.append(str(msg["content"]))
    return "\n".join(parts)


def _hash_record(record: dict) -> str:
    """Deterministic hash of record content for deduplication."""
    text = _text_from_record(record)
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def remove_exact_duplicates(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Remove records with identical normalized text content."""
    seen: set[str] = set()
    kept, removed = [], []
    for rec in records:
        h = _hash_record(rec)
        if h in seen:
            removed.append(rec)
        else:
            seen.add(h)
            kept.append(rec)
    return kept, removed


def remove_near_duplicates(records: list[dict], threshold: float = 0.95) -> tuple[list[dict], list[dict]]:
    """Remove semantically near-duplicate records using token overlap.

    Uses Jaccard similarity on word n-grams as a lightweight proxy.
    For production use, consider embedding-based similarity.
    """
    def _trigrams(text: str) -> set[str]:
        words = text.lower().split()
        return {" ".join(words[i:i+3]) for i in range(max(1, len(words) - 2))}

    kept, removed = [], []
    kept_trigrams: list[set[str]] = []

    for rec in records:
        text = _text_from_record(rec)
        tg = _trigrams(text)
        is_near_dup = False
        for existing in kept_trigrams:
            if not tg or not existing:
                continue
            jaccard = len(tg & existing) / max(1, len(tg | existing))
            if jaccard >= threshold:
                is_near_dup = True
                break
        if is_near_dup:
            removed.append(rec)
        else:
            kept.append(rec)
            kept_trigrams.append(tg)
    return kept, removed


def remove_empty_records(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Remove records with no meaningful content."""
    kept, removed = [], []
    for rec in records:
        text = _text_from_record(rec).strip()
        if len(text) < 2:
            removed.append(rec)
        else:
            kept.append(rec)
    return kept, removed


def detect_corrupted_unicode(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Flag records with corrupted or replacement Unicode characters."""
    kept, removed = [], []
    for rec in records:
        text = _text_from_record(rec)
        replacement_count = text.count("\ufffd")
        # Check for common mojibake patterns
        has_corruption = replacement_count > 3 or bool(re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text))
        if has_corruption:
            removed.append(rec)
        else:
            kept.append(rec)
    return kept, removed


def normalize_whitespace(records: list[dict]) -> list[dict]:
    """Normalize whitespace in all text fields (in-place transform, not removal)."""
    import copy
    result = []
    for rec in records:
        rec = copy.deepcopy(rec)
        data = rec.get("data", rec)
        if isinstance(data, dict):
            for key in ("prompt", "response", "output", "instruction", "input"):
                if key in data and isinstance(data[key], str):
                    data[key] = re.sub(r"[ \t]+", " ", data[key]).strip()
                    data[key] = re.sub(r"\n{3,}", "\n\n", data[key])
            if "messages" in data and isinstance(data["messages"], list):
                for msg in data["messages"]:
                    if isinstance(msg, dict) and "content" in msg and isinstance(msg["content"], str):
                        msg["content"] = re.sub(r"[ \t]+", " ", msg["content"]).strip()
                        msg["content"] = re.sub(r"\n{3,}", "\n\n", msg["content"])
        result.append(rec)
    return result


def filter_by_length(records: list[dict], min_chars: int = 10,
                     max_chars: int = 50_000) -> tuple[list[dict], list[dict]]:
    """Remove unusually short or long records."""
    kept, removed = [], []
    for rec in records:
        text = _text_from_record(rec)
        if len(text) < min_chars or len(text) > max_chars:
            removed.append(rec)
        else:
            kept.append(rec)
    return kept, removed


def detect_low_information(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Remove records where the response has very low information density."""
    kept, removed = [], []
    for rec in records:
        data = rec.get("data", rec)
        response = ""
        if isinstance(data, dict):
            response = data.get("response", "") or data.get("output", "")
            if "messages" in data:
                for msg in data["messages"]:
                    if isinstance(msg, dict) and msg.get("role") == "assistant":
                        response = msg.get("content", "")

        if not response:
            kept.append(rec)
            continue

        words = response.split()
        if len(words) < 2:
            removed.append(rec)
            continue

        unique_ratio = len(set(w.lower() for w in words)) / max(1, len(words))
        if unique_ratio < 0.15:  # less than 15% unique words = very repetitive
            removed.append(rec)
        else:
            kept.append(rec)
    return kept, removed


def detect_repeated_templates(records: list[dict], threshold: float = 0.3) -> tuple[list[dict], list[dict]]:
    """Detect and flag records that follow an overly common template pattern."""
    # Extract first 50 chars of each response as a template fingerprint
    fingerprints: Counter = Counter()
    rec_fps: list[str] = []

    for rec in records:
        data = rec.get("data", rec)
        response = ""
        if isinstance(data, dict):
            response = data.get("response", "") or data.get("output", "")
            if "messages" in data:
                for msg in data["messages"]:
                    if isinstance(msg, dict) and msg.get("role") == "assistant":
                        response = msg.get("content", "")
        fp = response[:50].strip().lower() if response else ""
        fingerprints[fp] += 1
        rec_fps.append(fp)

    total = max(1, len(records))
    overrepresented = {fp for fp, count in fingerprints.items()
                       if fp and count / total > threshold}

    kept, removed = [], []
    for rec, fp in zip(records, rec_fps):
        if fp in overrepresented:
            removed.append(rec)
        else:
            kept.append(rec)
    return kept, removed


# ── PII and Secret Patterns ─────────────────────────────────────────

_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36})\b")
_PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")
_PHONE_RE = re.compile(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def detect_pii(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Flag records containing possible PII patterns."""
    kept, removed = [], []
    for rec in records:
        text = _text_from_record(rec)
        has_pii = (
            len(_EMAIL_RE.findall(text)) > 2
            or _SSN_RE.search(text) is not None
            or (_PHONE_RE.search(text) is not None and _EMAIL_RE.search(text) is not None)
        )
        if has_pii:
            removed.append(rec)
        else:
            kept.append(rec)
    return kept, removed


def detect_secrets(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Flag records containing possible API keys or private keys."""
    kept, removed = [], []
    for rec in records:
        text = _text_from_record(rec)
        has_secrets = bool(_API_KEY_RE.search(text) or _PRIVATE_KEY_RE.search(text))
        if has_secrets:
            removed.append(rec)
        else:
            kept.append(rec)
    return kept, removed


def detect_unsafe_content(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Flag records containing potentially unsafe executable content."""
    unsafe_patterns = [
        re.compile(r"<script\b", re.IGNORECASE),
        re.compile(r"eval\s*\(", re.IGNORECASE),
        re.compile(r"exec\s*\(", re.IGNORECASE),
        re.compile(r"__import__\s*\("),
        re.compile(r"subprocess\.(call|run|Popen)\s*\("),
        re.compile(r"os\.system\s*\("),
    ]
    kept, removed = [], []
    for rec in records:
        text = _text_from_record(rec)
        has_unsafe = any(p.search(text) for p in unsafe_patterns)
        if has_unsafe:
            removed.append(rec)
        else:
            kept.append(rec)
    return kept, removed


def detect_teacher_refusal_overrepresentation(
    records: list[dict], threshold: float = 0.25
) -> tuple[list[dict], list[dict]]:
    """Flag when too many responses are teacher refusals."""
    refusal_patterns = [
        re.compile(r"\bi cannot\b", re.IGNORECASE),
        re.compile(r"\bi can't\b", re.IGNORECASE),
        re.compile(r"\bi'm not able to\b", re.IGNORECASE),
        re.compile(r"\bas an ai\b", re.IGNORECASE),
        re.compile(r"\bi don't have the ability\b", re.IGNORECASE),
        re.compile(r"\bi'm unable to\b", re.IGNORECASE),
    ]

    refusal_indices = []
    for i, rec in enumerate(records):
        data = rec.get("data", rec)
        response = ""
        if isinstance(data, dict):
            response = data.get("response", "") or data.get("output", "")
            if "messages" in data:
                for msg in data["messages"]:
                    if isinstance(msg, dict) and msg.get("role") == "assistant":
                        response = msg.get("content", "")
        if response and any(p.search(response) for p in refusal_patterns):
            refusal_indices.append(i)

    refusal_ratio = len(refusal_indices) / max(1, len(records))
    if refusal_ratio > threshold:
        removed = [records[i] for i in refusal_indices]
        kept = [rec for i, rec in enumerate(records) if i not in set(refusal_indices)]
        return kept, removed

    return records, []


# ── Pipeline Configuration and Execution ────────────────────────────

@dataclass
class CleaningConfig:
    """Which cleaning operations to enable and their parameters."""
    remove_exact_duplicates: bool = True
    remove_near_duplicates: bool = True
    near_duplicate_threshold: float = 0.95
    remove_empty: bool = True
    detect_corrupted_unicode: bool = True
    normalize_whitespace: bool = True
    filter_by_length: bool = True
    min_chars: int = 10
    max_chars: int = 50_000
    detect_low_information: bool = True
    detect_repeated_templates: bool = True
    template_threshold: float = 0.3
    detect_pii: bool = True
    detect_secrets: bool = True
    detect_unsafe_content: bool = True
    detect_refusal_overrepresentation: bool = True
    refusal_threshold: float = 0.25
    max_sample_removed: int = 5  # max removed examples to show per operation

    @staticmethod
    def from_dict(d: dict) -> "CleaningConfig":
        return CleaningConfig(**{k: v for k, v in d.items() if k in CleaningConfig.__dataclass_fields__})


def run_cleaning_pipeline(
    records: list[dict],
    config: CleaningConfig | None = None,
) -> CleaningReport:
    """Execute the full cleaning pipeline and return a detailed report.

    Records are not modified in place; the report contains the cleaned
    list in report.records.
    """
    config = config or CleaningConfig()
    report = CleaningReport(total_before=len(records))
    current = list(records)

    def _apply_filter(
        name: str,
        reason: str,
        fn: Callable[[list[dict]], tuple[list[dict], list[dict]]],
    ) -> None:
        nonlocal current
        before = len(current)
        kept, removed = fn(current)
        result = CleaningResult(
            operation=name,
            records_before=before,
            records_after=len(kept),
            removed_count=len(removed),
            reason=reason,
            sample_removed=removed[:config.max_sample_removed],
        )
        report.operations.append(result)
        current = kept

    # 1. Remove empty records
    if config.remove_empty:
        _apply_filter("remove_empty", "Empty or near-empty records", remove_empty_records)

    # 2. Detect corrupted Unicode
    if config.detect_corrupted_unicode:
        _apply_filter("detect_corrupted_unicode", "Corrupted Unicode characters", detect_corrupted_unicode)

    # 3. Normalize whitespace (transform, not removal)
    if config.normalize_whitespace:
        before = len(current)
        current = normalize_whitespace(current)
        report.operations.append(CleaningResult(
            operation="normalize_whitespace",
            records_before=before,
            records_after=len(current),
            removed_count=0,
            reason="Normalized whitespace (no records removed)",
        ))

    # 4. Remove exact duplicates
    if config.remove_exact_duplicates:
        _apply_filter("remove_exact_duplicates", "Exact duplicate content", remove_exact_duplicates)

    # 5. Remove near duplicates
    if config.remove_near_duplicates:
        _apply_filter(
            "remove_near_duplicates",
            f"Near-duplicate content (>{config.near_duplicate_threshold:.0%} similarity)",
            lambda recs: remove_near_duplicates(recs, config.near_duplicate_threshold),
        )

    # 6. Filter by length
    if config.filter_by_length:
        _apply_filter(
            "filter_by_length",
            f"Records outside {config.min_chars}–{config.max_chars} character range",
            lambda recs: filter_by_length(recs, config.min_chars, config.max_chars),
        )

    # 7. Detect low-information responses
    if config.detect_low_information:
        _apply_filter("detect_low_information", "Low-information / highly repetitive responses", detect_low_information)

    # 8. Detect repeated templates
    if config.detect_repeated_templates:
        _apply_filter(
            "detect_repeated_templates",
            f"Overrepresented response templates (>{config.template_threshold:.0%} of dataset)",
            lambda recs: detect_repeated_templates(recs, config.template_threshold),
        )

    # 9. Detect PII
    if config.detect_pii:
        _apply_filter("detect_pii", "Possible personal identifiable information", detect_pii)

    # 10. Detect secrets
    if config.detect_secrets:
        _apply_filter("detect_secrets", "Possible API keys or private keys", detect_secrets)

    # 11. Detect unsafe content
    if config.detect_unsafe_content:
        _apply_filter("detect_unsafe_content", "Potentially unsafe executable content", detect_unsafe_content)

    # 12. Detect teacher refusal overrepresentation
    if config.detect_refusal_overrepresentation:
        _apply_filter(
            "detect_refusal_overrepresentation",
            f"Teacher refusal overrepresentation (>{config.refusal_threshold:.0%} threshold)",
            lambda recs: detect_teacher_refusal_overrepresentation(recs, config.refusal_threshold),
        )

    report.total_after = len(current)
    report.records = current
    return report
