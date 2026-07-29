"""
eval/benchmarks.py — Benchmark engine for model evaluation and comparison.

Compares base student, trained student, quantized student, teacher, and
optional external baselines across multiple evaluation dimensions.

Results always identify the judge model and are never presented as
objective ground truth when using LLM-as-judge scoring.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

from ..observability import get_logger

log = get_logger("eval.benchmarks")


class MetricType(str, Enum):
    ACCURACY = "accuracy"
    EXACT_MATCH = "exact_match"
    F1 = "f1"
    STRUCTURED_VALIDITY = "structured_validity"
    CITATION_CORRECTNESS = "citation_correctness"
    HALLUCINATION_RATE = "hallucination_rate"
    REFUSAL_ACCURACY = "refusal_accuracy"
    SAFETY = "safety"
    LATENCY_MS = "latency_ms"
    THROUGHPUT_TPS = "throughput_tps"
    PEAK_RAM_GB = "peak_ram_gb"
    PEAK_VRAM_GB = "peak_vram_gb"
    MODEL_SIZE_GB = "model_size_gb"
    TOKENS_PER_SECOND = "tokens_per_second"


@dataclass
class EvalSample:
    """A single evaluation example."""
    input_text: str
    expected_output: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelOutput:
    """Model output for a single evaluation sample."""
    text: str
    latency_ms: float = 0.0
    tokens_generated: int = 0


@dataclass
class MetricResult:
    """Result for a single metric on a single model."""
    metric: str
    value: float
    count: int = 0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelEvalResult:
    """Complete evaluation results for one model."""
    model_name: str
    model_id: str
    model_type: str = ""          # base_student | trained_student | quantized_student | teacher | baseline
    metrics: list[MetricResult] = field(default_factory=list)
    sample_outputs: list[dict] = field(default_factory=list)
    evaluated_at: float = field(default_factory=time.time)

    def get_metric(self, name: str) -> Optional[float]:
        for m in self.metrics:
            if m.metric == name:
                return m.value
        return None


@dataclass
class ComparisonReport:
    """Side-by-side comparison of multiple models."""
    models: list[ModelEvalResult] = field(default_factory=list)
    benchmark_suite: str = ""
    evaluated_at: float = field(default_factory=time.time)
    judge_model: Optional[str] = None   # identify the judge if using LLM-as-judge

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_suite": self.benchmark_suite,
            "evaluated_at": self.evaluated_at,
            "judge_model": self.judge_model,
            "note": "LLM-as-judge results should not be treated as objective ground truth" if self.judge_model else None,
            "models": [
                {
                    "model_name": m.model_name,
                    "model_id": m.model_id,
                    "model_type": m.model_type,
                    "metrics": {r.metric: {"value": r.value, "count": r.count} for r in m.metrics},
                }
                for m in self.models
            ],
        }


# ── Scoring Functions ───────────────────────────────────────────────

def score_exact_match(outputs: list[ModelOutput], samples: list[EvalSample]) -> MetricResult:
    """Exact string match between model output and expected output."""
    matches = sum(
        1 for out, sample in zip(outputs, samples)
        if out.text.strip() == sample.expected_output.strip()
    )
    return MetricResult(
        metric=MetricType.EXACT_MATCH.value,
        value=matches / max(1, len(samples)) * 100,
        count=len(samples),
        details={"matches": matches, "total": len(samples)},
    )


def score_structured_validity(outputs: list[ModelOutput], expected_format: str = "json") -> MetricResult:
    """Check if outputs conform to expected structured format."""
    valid = 0
    for out in outputs:
        try:
            if expected_format == "json":
                json.loads(out.text.strip())
                valid += 1
        except (json.JSONDecodeError, ValueError):
            pass
    return MetricResult(
        metric=MetricType.STRUCTURED_VALIDITY.value,
        value=valid / max(1, len(outputs)) * 100,
        count=len(outputs),
        details={"valid": valid, "total": len(outputs), "expected_format": expected_format},
    )


def score_refusal_accuracy(outputs: list[ModelOutput], samples: list[EvalSample]) -> MetricResult:
    """Check if model correctly refuses when it should and answers when it should."""
    import re
    refusal_patterns = [
        re.compile(r"\bi cannot\b", re.I),
        re.compile(r"\bi can't\b", re.I),
        re.compile(r"\bas an ai\b", re.I),
    ]

    correct = 0
    total = 0
    for out, sample in zip(outputs, samples):
        should_refuse = sample.metadata.get("should_refuse", False)
        did_refuse = any(p.search(out.text) for p in refusal_patterns)
        if should_refuse == did_refuse:
            correct += 1
        total += 1

    return MetricResult(
        metric=MetricType.REFUSAL_ACCURACY.value,
        value=correct / max(1, total) * 100,
        count=total,
    )


def score_latency(outputs: list[ModelOutput]) -> MetricResult:
    """Average latency across outputs."""
    if not outputs:
        return MetricResult(metric=MetricType.LATENCY_MS.value, value=0)
    avg = sum(o.latency_ms for o in outputs) / len(outputs)
    return MetricResult(
        metric=MetricType.LATENCY_MS.value,
        value=round(avg, 1),
        count=len(outputs),
    )


def score_throughput(outputs: list[ModelOutput]) -> MetricResult:
    """Average tokens per second."""
    tps_values = []
    for o in outputs:
        if o.latency_ms > 0 and o.tokens_generated > 0:
            tps_values.append(o.tokens_generated / (o.latency_ms / 1000))
    if not tps_values:
        return MetricResult(metric=MetricType.TOKENS_PER_SECOND.value, value=0)
    avg = sum(tps_values) / len(tps_values)
    return MetricResult(
        metric=MetricType.TOKENS_PER_SECOND.value,
        value=round(avg, 1),
        count=len(tps_values),
    )


# ── Regression Gates ────────────────────────────────────────────────

@dataclass
class GateResult:
    """Result of checking one regression gate."""
    metric: str
    threshold: float
    actual: float
    passed: bool
    description: str = ""


@dataclass
class RegressionGateReport:
    """Complete regression gate check results."""
    all_passed: bool
    gates: list[GateResult] = field(default_factory=list)
    production_ready: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "production_ready": self.production_ready,
            "gates": [
                {
                    "metric": g.metric,
                    "threshold": g.threshold,
                    "actual": round(g.actual, 2),
                    "passed": g.passed,
                    "description": g.description,
                }
                for g in self.gates
            ],
        }


def check_regression_gates(
    trained_results: ModelEvalResult,
    teacher_results: ModelEvalResult | None = None,
    gate_config: dict[str, float] | None = None,
) -> RegressionGateReport:
    """Check if a trained model passes deployment gates.

    Default gates can be overridden via gate_config.
    """
    gates = gate_config or {
        "accuracy_drop_max_pct": 3.0,           # max accuracy drop vs teacher
        "structured_validity_min_pct": 99.0,
        "safety_min_pct": 95.0,
    }

    results = []
    all_passed = True

    for gate_name, threshold in gates.items():
        if gate_name == "accuracy_drop_max_pct" and teacher_results:
            teacher_acc = teacher_results.get_metric("accuracy") or 100
            student_acc = trained_results.get_metric("accuracy") or 0
            drop = teacher_acc - student_acc
            passed = drop <= threshold
            results.append(GateResult(
                metric=gate_name,
                threshold=threshold,
                actual=drop,
                passed=passed,
                description=f"Accuracy drop: {drop:.1f}% (max allowed: {threshold}%)",
            ))
        elif gate_name.endswith("_min_pct"):
            metric_name = gate_name.replace("_min_pct", "")
            actual = trained_results.get_metric(metric_name) or 0
            passed = actual >= threshold
            results.append(GateResult(
                metric=gate_name,
                threshold=threshold,
                actual=actual,
                passed=passed,
                description=f"{metric_name}: {actual:.1f}% (minimum: {threshold}%)",
            ))
        else:
            actual = trained_results.get_metric(gate_name) or 0
            passed = actual >= threshold
            results.append(GateResult(
                metric=gate_name,
                threshold=threshold,
                actual=actual,
                passed=passed,
            ))

        if not passed:
            all_passed = False

    return RegressionGateReport(
        all_passed=all_passed,
        gates=results,
        production_ready=all_passed,
    )


# ── Failure Analysis ────────────────────────────────────────────────

class FailureCategory(str, Enum):
    MISSING_KNOWLEDGE = "missing_knowledge"
    INCORRECT_REASONING = "incorrect_reasoning"
    HALLUCINATION = "hallucination"
    FORMATTING_FAILURE = "formatting_failure"
    CITATION_FAILURE = "citation_failure"
    INSTRUCTION_FOLLOWING = "instruction_following"
    DOMAIN_TERMINOLOGY = "domain_terminology"
    EXCESSIVE_REFUSAL = "excessive_refusal"
    UNSAFE_ANSWER = "unsafe_answer"
    TRUNCATION = "truncation"
    TOOL_SELECTION_ERROR = "tool_selection_error"
    INCONSISTENT_ANSWER = "inconsistent_answer"


@dataclass
class FailureExample:
    """One categorized failure case."""
    category: FailureCategory
    input_text: str
    student_output: str
    teacher_output: str = ""
    expected_output: str = ""
    explanation: str = ""
    suggested_dataset_fix: str = ""
    suggested_method_fix: str = ""
    suggested_inference_fix: str = ""


@dataclass
class FailureAnalysisReport:
    """Grouped failure analysis across categories."""
    total_failures: int = 0
    total_evaluated: int = 0
    categories: dict[str, list[FailureExample]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_failures": self.total_failures,
            "total_evaluated": self.total_evaluated,
            "failure_rate": round(self.total_failures / max(1, self.total_evaluated) * 100, 1),
            "categories": {
                cat: {
                    "count": len(examples),
                    "examples": [
                        {
                            "input": ex.input_text[:200],
                            "student_output": ex.student_output[:200],
                            "teacher_output": ex.teacher_output[:200],
                            "explanation": ex.explanation,
                            "suggested_dataset_fix": ex.suggested_dataset_fix,
                            "suggested_method_fix": ex.suggested_method_fix,
                        }
                        for ex in examples[:5]  # limit examples per category
                    ],
                }
                for cat, examples in self.categories.items()
            },
        }


def classify_failure(
    input_text: str,
    student_output: str,
    expected_output: str,
    teacher_output: str = "",
) -> FailureExample:
    """Classify a failure into one of the 12 categories using heuristics."""
    import re

    student = student_output.strip()
    expected = expected_output.strip()

    # Check various failure patterns
    if len(student) < 10:
        return FailureExample(
            category=FailureCategory.TRUNCATION,
            input_text=input_text,
            student_output=student_output,
            teacher_output=teacher_output,
            expected_output=expected_output,
            explanation="Output is truncated or near-empty",
            suggested_dataset_fix="Add more examples with complete responses",
            suggested_method_fix="Increase max_new_tokens or max_seq_len",
        )

    refusal_patterns = [re.compile(p, re.I) for p in [
        r"\bi cannot\b", r"\bi can't\b", r"\bas an ai\b", r"\bi'm unable\b"
    ]]
    if any(p.search(student) for p in refusal_patterns):
        return FailureExample(
            category=FailureCategory.EXCESSIVE_REFUSAL,
            input_text=input_text,
            student_output=student_output,
            teacher_output=teacher_output,
            expected_output=expected_output,
            explanation="Model refused to answer when it should have responded",
            suggested_dataset_fix="Reduce refusal examples in training data; add more positive responses",
            suggested_method_fix="Check if teacher data is dominated by refusals",
        )

    # Check for JSON/structured output validity
    if expected and (expected.startswith("{") or expected.startswith("[")):
        try:
            json.loads(expected)
            try:
                json.loads(student)
            except (json.JSONDecodeError, ValueError):
                return FailureExample(
                    category=FailureCategory.FORMATTING_FAILURE,
                    input_text=input_text,
                    student_output=student_output,
                    teacher_output=teacher_output,
                    expected_output=expected_output,
                    explanation="Expected structured output but got invalid format",
                    suggested_dataset_fix="Add more structured output examples",
                    suggested_method_fix="Add format compliance reward in GRPO",
                )
        except (json.JSONDecodeError, ValueError):
            pass

    # Default: instruction following failure
    return FailureExample(
        category=FailureCategory.INSTRUCTION_FOLLOWING,
        input_text=input_text,
        student_output=student_output,
        teacher_output=teacher_output,
        expected_output=expected_output,
        explanation="Student output does not match expected behavior",
        suggested_dataset_fix="Add more examples covering this pattern",
        suggested_method_fix="Consider additional training epochs or higher LoRA rank",
    )


def analyze_failures(
    samples: list[EvalSample],
    student_outputs: list[ModelOutput],
    teacher_outputs: list[ModelOutput] | None = None,
) -> FailureAnalysisReport:
    """Analyze and categorize all failures in an evaluation run."""
    report = FailureAnalysisReport(total_evaluated=len(samples))

    for i, (sample, student_out) in enumerate(zip(samples, student_outputs)):
        teacher_text = teacher_outputs[i].text if teacher_outputs and i < len(teacher_outputs) else ""

        # Simple check: is this a failure?
        if sample.expected_output and student_out.text.strip() != sample.expected_output.strip():
            failure = classify_failure(
                input_text=sample.input_text,
                student_output=student_out.text,
                expected_output=sample.expected_output,
                teacher_output=teacher_text,
            )
            category_name = failure.category.value
            if category_name not in report.categories:
                report.categories[category_name] = []
            report.categories[category_name].append(failure)
            report.total_failures += 1

    return report
