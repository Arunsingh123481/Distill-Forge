import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.eval_gate import is_degenerate, repetition_ratio, run_heuristic_gate


def test_repetition_ratio_catches_loops():
    looped = "the cat sat on the mat " * 20
    assert repetition_ratio(looped) > 0.3


def test_normal_text_not_degenerate():
    ok, reason = is_degenerate("Paris is the capital of France, known for the Eiffel Tower.")
    assert not ok
    assert reason is None


def test_empty_output_is_degenerate():
    ok, reason = is_degenerate("   ")
    assert ok
    assert "empty" in reason


def test_gate_fails_on_mostly_degenerate_outputs():
    outputs = ["a a a a a a a a a a a a"] * 8 + ["A proper, varied answer about world history."] * 2
    report = run_heuristic_gate(outputs)
    assert not report.passed
    assert report.metrics["degenerate_ratio"] == 0.8


def test_gate_passes_on_healthy_outputs():
    outputs = [
        "The mitochondria is the powerhouse of the cell.",
        "Paris is the capital of France.",
        "Photosynthesis converts light energy into chemical energy.",
    ]
    report = run_heuristic_gate(outputs)
    assert report.passed
    assert report.reasons == []


def test_gate_refuses_to_auto_pass_with_no_samples():
    report = run_heuristic_gate([])
    assert not report.passed
    assert "no generated" in report.reasons[0]


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")

