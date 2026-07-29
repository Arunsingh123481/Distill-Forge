"""Tests for the dataset quality scoring system."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.datasets.quality_score import (
    generate_quality_report,
    score_completeness,
    score_diversity,
    score_deduplication,
    score_safety,
    score_response_quality,
)


def _make_record(prompt: str, response: str) -> dict:
    return {"data": {"prompt": prompt, "response": response}}


def _make_chat_record(messages: list[dict]) -> dict:
    return {"data": {"messages": messages}}


def test_quality_report_has_10_dimensions():
    records = [
        _make_record("What is AI?", "Artificial intelligence is a broad field"),
        _make_record("Explain ML", "Machine learning is a subset of AI"),
    ]
    report = generate_quality_report(records)
    assert len(report.dimensions) == 10
    assert report.record_count == 2
    assert 0 <= report.overall_score <= 100


def test_completeness_scoring():
    complete_records = [
        _make_record("Q1", "A1"),
        _make_record("Q2", "A2"),
    ]
    score = score_completeness(complete_records)
    assert score.score == 100

    empty_records = [
        _make_record("Q1", ""),
        _make_record("", "A2"),
    ]
    score2 = score_completeness(empty_records)
    assert score2.score < 100


def test_deduplication_scoring():
    unique_records = [
        _make_record("Q1", "A1"),
        _make_record("Q2", "A2"),
    ]
    score = score_deduplication(unique_records)
    assert score.score == 100

    dup_records = [
        _make_record("Q1", "A1"),
        _make_record("Q1", "A1"),
    ]
    score2 = score_deduplication(dup_records)
    assert score2.score < 100


def test_safety_scoring():
    safe_records = [
        _make_record("Q1", "A normal safe response"),
        _make_record("Q2", "Another safe response"),
    ]
    score = score_safety(safe_records)
    assert score.score > 90

    unsafe_records = [
        _make_record("Q1", "sk-abc123def456ghi789jklmnop is my key"),
    ]
    score2 = score_safety(unsafe_records)
    assert score2.score < score.score


def test_response_quality_scoring():
    good_records = [
        _make_record("Q1", "This is a detailed and helpful response that addresses the question thoroughly"),
        _make_record("Q2", "Here is another well-formed answer with useful information"),
    ]
    score = score_response_quality(good_records)
    assert score.score > 50

    refusal_records = [
        _make_record("Q1", "I cannot help with that"),
        _make_record("Q2", "As an AI, I can't assist"),
    ]
    score2 = score_response_quality(refusal_records)
    assert score2.score < score.score


def test_diversity_scoring():
    diverse_records = [
        _make_record("What is machine learning?", "Machine learning uses algorithms to learn patterns"),
        _make_record("Explain quantum computing", "Quantum computing leverages quantum mechanical phenomena"),
        _make_record("Describe blockchain", "Blockchain is a distributed ledger technology"),
    ]
    score = score_diversity(diverse_records)
    assert score.score > 0


def test_report_to_dict():
    records = [_make_record("Q", "A")]
    report = generate_quality_report(records)
    d = report.to_dict()
    assert "overall_score" in d
    assert "dimensions" in d
    assert "recommendations" in d
    assert len(d["dimensions"]) == 10


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
