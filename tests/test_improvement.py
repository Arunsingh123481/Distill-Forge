"""Tests for the improvement loop."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.improvement.loop import (
    ImprovementConfig,
    ImprovementReport,
    ImprovementIteration,
    LoopStatus,
    generate_improvement_prompts,
    analyse_improvement_needs,
    should_continue_loop,
)


def test_generate_improvement_prompts():
    categories = {
        "missing_knowledge": 10,
        "formatting_failure": 5,
    }
    prompts = generate_improvement_prompts(categories, records_per_category=3)
    assert len(prompts) > 0
    assert all(p["shape"] == "prompt_only" for p in prompts)
    assert all("_meta" in p for p in prompts)


def test_analyse_improvement_needs():
    failure_report = {
        "categories": {
            "missing_knowledge": {"count": 15},
            "formatting_failure": {"count": 8},
            "truncation": {"count": 3},
        }
    }
    config = ImprovementConfig(max_records_per_iteration=100)
    plan = analyse_improvement_needs(failure_report, config)
    assert len(plan.target_categories) > 0
    assert plan.total_records_planned > 0
    assert "missing_knowledge" in plan.target_categories


def test_analyse_empty_failures():
    plan = analyse_improvement_needs(
        {"categories": {}},
        ImprovementConfig(),
    )
    assert plan.target_categories == []
    assert plan.total_records_planned == 0


def test_should_continue_no_iterations():
    report = ImprovementReport()
    config = ImprovementConfig(max_iterations=5)
    cont, reason = should_continue_loop(report, config)
    assert cont is True


def test_should_stop_at_max_iterations():
    report = ImprovementReport(total_iterations=5)
    config = ImprovementConfig(max_iterations=5)
    cont, reason = should_continue_loop(report, config)
    assert cont is False
    assert "maximum" in reason.lower()


def test_should_stop_on_failure():
    report = ImprovementReport(
        total_iterations=1,
        iterations=[
            ImprovementIteration(iteration=1, status="failed", error="Out of memory"),
        ],
    )
    config = ImprovementConfig()
    cont, reason = should_continue_loop(report, config)
    assert cont is False


def test_should_stop_on_low_improvement():
    report = ImprovementReport(
        total_iterations=2,
        iterations=[
            ImprovementIteration(
                iteration=1,
                status="completed",
                improvement_delta={"accuracy": 0.2},
            ),
        ],
    )
    config = ImprovementConfig(min_improvement_threshold=1.0)
    cont, reason = should_continue_loop(report, config)
    assert cont is False
    assert "threshold" in reason.lower()


def test_loop_status_enum():
    assert LoopStatus.IDLE.value == "idle"
    assert LoopStatus.TRAINING.value == "training"
    assert LoopStatus.COMPLETED.value == "completed"


def test_improvement_report_to_dict():
    report = ImprovementReport(
        total_iterations=1,
        status=LoopStatus.COMPLETED.value,
        iterations=[
            ImprovementIteration(
                iteration=1,
                status="completed",
                target_categories=["formatting_failure"],
                records_generated=50,
                improvement_delta={"accuracy": 2.5},
            ),
        ],
        overall_improvement={"accuracy": 2.5},
        recommendations=["Continue training with more data"],
    )
    d = report.to_dict()
    assert d["total_iterations"] == 1
    assert len(d["iterations"]) == 1
    assert d["iterations"][0]["records_generated"] == 50


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
