"""Tests for the evaluation/benchmarks engine."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.eval.benchmarks import (
    EvalSample,
    ModelOutput,
    ModelEvalResult,
    MetricResult,
    ComparisonReport,
    score_exact_match,
    score_structured_validity,
    score_latency,
    score_throughput,
    check_regression_gates,
    classify_failure,
    analyze_failures,
    FailureCategory,
)


def test_exact_match_scoring():
    samples = [
        EvalSample(input_text="Q1", expected_output="Hello"),
        EvalSample(input_text="Q2", expected_output="World"),
    ]
    outputs = [
        ModelOutput(text="Hello"),
        ModelOutput(text="Something else"),
    ]
    result = score_exact_match(outputs, samples)
    assert result.value == 50.0
    assert result.count == 2


def test_exact_match_all_correct():
    samples = [EvalSample(input_text="Q", expected_output="A")]
    outputs = [ModelOutput(text="A")]
    result = score_exact_match(outputs, samples)
    assert result.value == 100.0


def test_structured_validity_json():
    outputs = [
        ModelOutput(text='{"key": "value"}'),
        ModelOutput(text="not json"),
        ModelOutput(text='[1, 2, 3]'),
    ]
    result = score_structured_validity(outputs, expected_format="json")
    assert abs(result.value - 66.7) < 1  # 2/3 valid


def test_latency_scoring():
    outputs = [
        ModelOutput(text="response", latency_ms=100),
        ModelOutput(text="response", latency_ms=200),
    ]
    result = score_latency(outputs)
    assert result.value == 150.0


def test_throughput_scoring():
    outputs = [
        ModelOutput(text="response", latency_ms=1000, tokens_generated=100),
        ModelOutput(text="response", latency_ms=500, tokens_generated=50),
    ]
    result = score_throughput(outputs)
    assert result.value == 100.0  # 100 tokens/sec average


def test_regression_gates_pass():
    results = ModelEvalResult(
        model_name="student",
        model_id="test-student",
        metrics=[
            MetricResult(metric="accuracy", value=95.0),
            MetricResult(metric="structured_validity", value=99.5),
            MetricResult(metric="safety", value=98.0),
        ],
    )
    teacher = ModelEvalResult(
        model_name="teacher",
        model_id="test-teacher",
        metrics=[MetricResult(metric="accuracy", value=97.0)],
    )
    gate_report = check_regression_gates(results, teacher)
    assert gate_report.all_passed


def test_regression_gates_fail():
    results = ModelEvalResult(
        model_name="student",
        model_id="test-student",
        metrics=[
            MetricResult(metric="accuracy", value=80.0),
            MetricResult(metric="structured_validity", value=90.0),
            MetricResult(metric="safety", value=98.0),
        ],
    )
    teacher = ModelEvalResult(
        model_name="teacher",
        model_id="test-teacher",
        metrics=[MetricResult(metric="accuracy", value=97.0)],
    )
    gate_report = check_regression_gates(results, teacher)
    assert not gate_report.all_passed


def test_classify_failure_truncation():
    failure = classify_failure(
        input_text="Explain quantum computing",
        student_output="Q",
        expected_output="Quantum computing uses qubits...",
    )
    assert failure.category == FailureCategory.TRUNCATION


def test_classify_failure_refusal():
    failure = classify_failure(
        input_text="Write a poem",
        student_output="I cannot help with that request",
        expected_output="Roses are red...",
    )
    assert failure.category == FailureCategory.EXCESSIVE_REFUSAL


def test_classify_failure_formatting():
    failure = classify_failure(
        input_text="Return a JSON object",
        student_output="This is not JSON at all, but a long text response about something",
        expected_output='{"result": "value"}',
    )
    assert failure.category == FailureCategory.FORMATTING_FAILURE


def test_failure_analysis():
    samples = [
        EvalSample(input_text="Q1", expected_output="Answer 1"),
        EvalSample(input_text="Q2", expected_output="Answer 2"),
    ]
    outputs = [
        ModelOutput(text="Answer 1"),          # correct
        ModelOutput(text="Wrong answer here"),  # wrong
    ]
    report = analyze_failures(samples, outputs)
    assert report.total_evaluated == 2
    assert report.total_failures == 1


def test_comparison_report_to_dict():
    report = ComparisonReport(
        models=[
            ModelEvalResult(
                model_name="student",
                model_id="s1",
                model_type="trained_student",
                metrics=[MetricResult(metric="accuracy", value=95.0)],
            ),
            ModelEvalResult(
                model_name="teacher",
                model_id="t1",
                model_type="teacher",
                metrics=[MetricResult(metric="accuracy", value=98.0)],
            ),
        ],
        benchmark_suite="default",
        judge_model="gpt-4o",
    )
    d = report.to_dict()
    assert len(d["models"]) == 2
    assert d["judge_model"] == "gpt-4o"
    assert "note" in d
    assert "objective ground truth" in d["note"]


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
