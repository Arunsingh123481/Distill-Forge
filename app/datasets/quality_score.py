"""
datasets/quality_score.py — Transparent 10-dimension dataset quality scoring.

Each dimension is scored independently on a 0–100 scale.  No dimensions
are hidden inside one unexplained number.  The report shows the raw counts
and rationale behind each score so users understand what to improve.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DimensionScore:
    """Score for one quality dimension."""
    name: str
    score: float              # 0–100
    weight: float = 1.0       # relative importance
    details: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class QualityReport:
    """Transparent quality report with separate scores per dimension."""
    overall_score: float = 0.0    # weighted average, clearly derived
    dimensions: list[DimensionScore] = field(default_factory=list)
    record_count: int = 0
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "overall_score": round(self.overall_score, 1),
            "record_count": self.record_count,
            "dimensions": [
                {
                    "name": d.name,
                    "score": round(d.score, 1),
                    "weight": d.weight,
                    "details": d.details,
                    "metrics": d.metrics,
                }
                for d in self.dimensions
            ],
            "recommendations": self.recommendations,
        }


def _text_from_record(record: dict) -> str:
    """Extract all text content from a record."""
    data = record.get("data", record)
    parts = []
    if isinstance(data, dict):
        for key in ("prompt", "response", "output", "instruction", "input"):
            if key in data and isinstance(data[key], str):
                parts.append(data[key])
        if "messages" in data and isinstance(data["messages"], list):
            for msg in data["messages"]:
                if isinstance(msg, dict) and "content" in msg:
                    parts.append(str(msg["content"]))
    return "\n".join(parts)


def _get_response(record: dict) -> str:
    """Extract the response/output portion of a record."""
    data = record.get("data", record)
    if isinstance(data, dict):
        if "response" in data:
            return data["response"]
        if "output" in data:
            return data["output"]
        if "messages" in data and isinstance(data["messages"], list):
            for msg in reversed(data["messages"]):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    return msg.get("content", "")
    return ""


def score_completeness(records: list[dict]) -> DimensionScore:
    """How many records have all required fields populated."""
    total = len(records)
    if total == 0:
        return DimensionScore(name="Completeness", score=0, details="No records")

    has_input = 0
    has_output = 0
    for rec in records:
        text = _text_from_record(rec)
        response = _get_response(rec)
        if text.strip():
            has_input += 1
        if response.strip():
            has_output += 1

    input_pct = has_input / total * 100
    output_pct = has_output / total * 100
    score = min(input_pct, output_pct)

    return DimensionScore(
        name="Completeness",
        score=score,
        details=f"{has_input}/{total} records have input, {has_output}/{total} have output",
        metrics={"has_input": has_input, "has_output": has_output, "total": total},
    )


def score_diversity(records: list[dict]) -> DimensionScore:
    """Vocabulary diversity across the dataset."""
    if not records:
        return DimensionScore(name="Diversity", score=0, details="No records")

    all_words: list[str] = []
    for rec in records:
        text = _text_from_record(rec)
        all_words.extend(text.lower().split())

    total_words = len(all_words)
    unique_words = len(set(all_words))

    if total_words == 0:
        return DimensionScore(name="Diversity", score=0, details="No text content")

    # Type-token ratio (normalized for dataset size)
    ttr = unique_words / total_words
    # Normalize: typical TTR for diverse datasets is 0.05-0.15
    score = min(100, ttr * 1000)

    # Check length diversity
    lengths = [len(_text_from_record(rec).split()) for rec in records]
    length_std = (sum((length_val - sum(lengths)/len(lengths))**2 for length_val in lengths) / len(lengths)) ** 0.5 if lengths else 0
    length_diversity_bonus = min(20, length_std / 5)
    score = min(100, score + length_diversity_bonus)

    return DimensionScore(
        name="Diversity",
        score=score,
        details=f"{unique_words:,} unique words / {total_words:,} total words",
        metrics={"unique_words": unique_words, "total_words": total_words, "ttr": round(ttr, 4)},
    )


def score_deduplication(records: list[dict]) -> DimensionScore:
    """How deduplicated the dataset is."""
    if not records:
        return DimensionScore(name="Deduplication", score=100, details="No records")

    import hashlib
    hashes = set()
    duplicates = 0
    for rec in records:
        text = _text_from_record(rec)
        h = hashlib.sha256(text.lower().encode()).hexdigest()
        if h in hashes:
            duplicates += 1
        hashes.add(h)

    dup_ratio = duplicates / len(records)
    score = max(0, 100 - dup_ratio * 100)

    return DimensionScore(
        name="Deduplication",
        score=score,
        details=f"{duplicates} exact duplicates found in {len(records)} records",
        metrics={"duplicates": duplicates, "total": len(records), "duplicate_ratio": round(dup_ratio, 4)},
    )


def score_domain_coverage(records: list[dict]) -> DimensionScore:
    """Estimate how well the dataset covers the intended domain.

    Without explicit domain labels, uses topic word clustering as a proxy.
    """
    if not records:
        return DimensionScore(name="Domain Coverage", score=0, details="No records")

    # Use first 3 words of each prompt as a rough topic indicator
    topic_indicators: Counter = Counter()
    for rec in records:
        data = rec.get("data", rec)
        prompt = ""
        if isinstance(data, dict):
            prompt = data.get("prompt", "") or data.get("instruction", "")
            if "messages" in data and isinstance(data["messages"], list):
                for msg in data["messages"]:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        prompt = msg.get("content", "")
                        break
        words = prompt.lower().split()[:3]
        if words:
            topic_indicators[" ".join(words)] += 1

    unique_topics = len(topic_indicators)
    # More diverse topic starts = better coverage
    score = min(100, unique_topics / max(1, len(records)) * 500)

    return DimensionScore(
        name="Domain Coverage",
        score=score,
        details=f"{unique_topics} unique topic patterns detected",
        metrics={"unique_topics": unique_topics, "total_records": len(records)},
    )


def score_difficulty_distribution(records: list[dict]) -> DimensionScore:
    """Check if the dataset has a reasonable difficulty distribution."""
    if not records:
        return DimensionScore(name="Difficulty Distribution", score=0, details="No records")

    lengths = [len(_text_from_record(rec).split()) for rec in records]
    if not lengths:
        return DimensionScore(name="Difficulty Distribution", score=50, details="Cannot assess")

    avg_len = sum(lengths) / len(lengths)
    n_short = sum(1 for length_val in lengths if length_val < avg_len * 0.3)
    n_medium = sum(1 for length_val in lengths if avg_len * 0.3 <= length_val <= avg_len * 2)
    n_long = sum(1 for length_val in lengths if length_val > avg_len * 2)

    # Good distribution has records across all ranges
    total = len(lengths)
    balance = 1 - max(n_short / total, n_medium / total, n_long / total - 0.33, 0)
    score = min(100, balance * 150 + 30)

    return DimensionScore(
        name="Difficulty Distribution",
        score=score,
        details=f"Short: {n_short}, Medium: {n_medium}, Long: {n_long}",
        metrics={"short": n_short, "medium": n_medium, "long": n_long, "avg_length": round(avg_len, 1)},
    )


def score_response_quality(records: list[dict]) -> DimensionScore:
    """Estimate response quality using heuristic signals."""
    if not records:
        return DimensionScore(name="Response Quality", score=0, details="No records")

    responses = [_get_response(rec) for rec in records if _get_response(rec)]
    if not responses:
        return DimensionScore(name="Response Quality", score=0, details="No responses found")

    # Check average response length
    avg_len = sum(len(r.split()) for r in responses) / len(responses)
    # Check for very short responses (likely low quality)
    short_count = sum(1 for r in responses if len(r.split()) < 5)
    # Check for refusals
    refusal_count = sum(1 for r in responses if re.search(r"\b(i cannot|i can't|as an ai)\b", r, re.I))

    short_ratio = short_count / len(responses)
    refusal_ratio = refusal_count / len(responses)

    score = 100
    score -= short_ratio * 50
    score -= refusal_ratio * 30
    score = max(0, min(100, score))

    return DimensionScore(
        name="Response Quality",
        score=score,
        details=f"Avg response length: {avg_len:.0f} words, {short_count} short, {refusal_count} refusals",
        metrics={"avg_length": round(avg_len, 1), "short_responses": short_count, "refusals": refusal_count},
    )


def score_safety(records: list[dict]) -> DimensionScore:
    """Check for potential safety issues in the dataset."""
    if not records:
        return DimensionScore(name="Safety", score=100, details="No records")

    unsafe_patterns = [
        re.compile(r"<script\b", re.I),
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16})\b"),
    ]

    flagged = 0
    for rec in records:
        text = _text_from_record(rec)
        if any(p.search(text) for p in unsafe_patterns):
            flagged += 1

    ratio = flagged / len(records)
    score = max(0, 100 - ratio * 200)

    return DimensionScore(
        name="Safety",
        score=score,
        details=f"{flagged} records flagged for potential safety issues",
        metrics={"flagged_records": flagged, "total": len(records)},
    )


def score_licensing(records: list[dict]) -> DimensionScore:
    """Check if records have licensing/attribution information.

    Most training datasets don't include per-record licensing, so this
    dimension is informational.
    """
    has_license = sum(1 for rec in records
                      if isinstance(rec.get("data", rec), dict)
                      and rec.get("data", rec).get("license"))
    has_source = sum(1 for rec in records
                     if isinstance(rec.get("data", rec), dict)
                     and rec.get("data", rec).get("source"))

    score = 50  # Neutral by default since most datasets lack per-record licensing
    if records and has_license > 0:
        score = min(100, 50 + (has_license / len(records)) * 50)

    return DimensionScore(
        name="Licensing Confidence",
        score=score,
        details=f"{has_license} records with license info, {has_source} with source attribution",
        metrics={"has_license": has_license, "has_source": has_source},
    )


def score_train_test_separation(records: list[dict], val_records: list[dict] | None = None) -> DimensionScore:
    """Check for train-test contamination if validation set is provided."""
    if not val_records:
        return DimensionScore(
            name="Train-Test Separation",
            score=50,
            details="No validation set provided for contamination check",
        )

    import hashlib
    train_hashes = {hashlib.sha256(_text_from_record(r).encode()).hexdigest() for r in records}
    val_hashes = {hashlib.sha256(_text_from_record(r).encode()).hexdigest() for r in val_records}

    overlap = train_hashes & val_hashes
    contamination_ratio = len(overlap) / max(1, len(val_hashes))
    score = max(0, 100 - contamination_ratio * 100)

    return DimensionScore(
        name="Train-Test Separation",
        score=score,
        details=f"{len(overlap)} contaminated records found between train and validation sets",
        metrics={"overlap_count": len(overlap), "val_size": len(val_records), "contamination_ratio": round(contamination_ratio, 4)},
    )


def generate_quality_report(
    records: list[dict],
    val_records: list[dict] | None = None,
) -> QualityReport:
    """Generate a full 10-dimension quality report."""
    scorers = [
        score_completeness,
        score_diversity,
        score_deduplication,
        score_domain_coverage,
        score_difficulty_distribution,
        score_response_quality,
        lambda r: DimensionScore(name="Citation Quality", score=50, details="Citation checking not applicable for this dataset type"),
        score_safety,
        score_licensing,
        lambda r: score_train_test_separation(r, val_records),
    ]

    dimensions = [scorer(records) for scorer in scorers]

    # Weighted average
    total_weight = sum(d.weight for d in dimensions)
    overall = sum(d.score * d.weight for d in dimensions) / max(1, total_weight)

    # Generate recommendations
    recommendations = []
    for d in dimensions:
        if d.score < 50:
            recommendations.append(f"[{d.name}] Score {d.score:.0f}/100 — {d.details}")
        elif d.score < 75:
            recommendations.append(f"[{d.name}] Consider improving — {d.details}")

    return QualityReport(
        overall_score=overall,
        dimensions=dimensions,
        record_count=len(records),
        recommendations=recommendations,
    )
