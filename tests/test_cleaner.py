"""Tests for the dataset cleaning pipeline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.datasets.cleaner import (
    CleaningConfig,
    remove_exact_duplicates,
    remove_empty_records,
    remove_near_duplicates,
    detect_pii,
    detect_secrets,
    detect_unsafe_content,
    filter_by_length,
    detect_low_information,
    detect_teacher_refusal_overrepresentation,
    run_cleaning_pipeline,
)


def _make_record(prompt: str, response: str) -> dict:
    return {"shape": "prompt_response", "data": {"prompt": prompt, "response": response}}


def test_remove_exact_duplicates():
    records = [
        _make_record("Hello", "World"),
        _make_record("Hello", "World"),
        _make_record("Foo", "Bar"),
    ]
    kept, removed = remove_exact_duplicates(records)
    assert len(kept) == 2
    assert len(removed) == 1


def test_remove_empty_records():
    records = [
        _make_record("", ""),
        _make_record("Hello", "World"),
        _make_record(" ", " "),
    ]
    kept, removed = remove_empty_records(records)
    assert len(kept) == 1
    assert len(removed) == 2


def test_filter_by_length():
    records = [
        _make_record("Hi", "Ok"),             # too short
        _make_record("Hello there", "This is a reasonable response with enough content"),
        _make_record("x" * 60000, "y" * 60000),   # too long
    ]
    kept, removed = filter_by_length(records, min_chars=10, max_chars=50000)
    assert len(kept) == 1
    assert len(removed) == 2


def test_detect_secrets():
    records = [
        _make_record("Here is my key", "sk-abc123def456ghi789jklmnop"),
        _make_record("Normal prompt", "Normal response"),
    ]
    kept, removed = detect_secrets(records)
    assert len(removed) == 1
    assert len(kept) == 1


def test_detect_pii_with_multiple_emails():
    records = [
        _make_record("Contacts", "john@example.com, jane@example.com, bob@example.com"),
        _make_record("Normal prompt", "Normal response"),
    ]
    kept, removed = detect_pii(records)
    assert len(removed) == 1
    assert len(kept) == 1


def test_detect_unsafe_content():
    records = [
        _make_record("Run this", "<script>alert('xss')</script>"),
        _make_record("Normal prompt", "Normal response"),
    ]
    kept, removed = detect_unsafe_content(records)
    assert len(removed) == 1
    assert len(kept) == 1


def test_detect_low_information():
    records = [
        _make_record("Explain", "the the the the the the the the the the the the"),
        _make_record("Explain", "This is a well-formed response with diverse vocabulary and good content"),
    ]
    kept, removed = detect_low_information(records)
    assert len(removed) == 1
    assert len(kept) == 1


def test_detect_refusal_overrepresentation():
    # 80% refusals — should trigger removal
    records = [
        _make_record("Do something", "I cannot help with that"),
        _make_record("Do another thing", "I can't assist with this"),
        _make_record("Something else", "As an AI, I cannot do that"),
        _make_record("Please help", "I'm not able to help"),
        _make_record("Good request", "Here is a helpful response"),
    ]
    kept, removed = detect_teacher_refusal_overrepresentation(records, threshold=0.25)
    assert len(removed) == 4
    assert len(kept) == 1


def test_full_pipeline():
    records = [
        _make_record("Hello", "World"),
        _make_record("Hello", "World"),  # duplicate
        _make_record("", ""),            # empty
        _make_record("Explain AI", "Artificial intelligence is a broad field encompassing many techniques"),
        _make_record("What is ML?", "Machine learning is a subset of AI that learns from data"),
    ]
    config = CleaningConfig(
        remove_near_duplicates=False,
        detect_low_information=False,
        detect_repeated_templates=False,
        detect_pii=False,
        detect_secrets=False,
        detect_unsafe_content=False,
        detect_refusal_overrepresentation=False,
    )
    report = run_cleaning_pipeline(records, config)
    assert report.total_before == 5
    assert report.total_after == 3  # 1 empty + 1 duplicate removed
    assert len(report.operations) > 0
    assert report.total_removed == 2


def test_near_duplicates():
    records = [
        _make_record("What is machine learning?", "Machine learning is a subset of artificial intelligence that allows systems to learn from data"),
        _make_record("What is machine learning?", "Machine learning is a subset of artificial intelligence that allows systems to learn from information"),
    ]
    kept, removed = remove_near_duplicates(records, threshold=0.85)
    assert len(removed) == 1


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
