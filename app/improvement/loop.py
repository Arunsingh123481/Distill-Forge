"""
improvement/loop.py — Controlled automatic improvement loop.

Analyses student failures, generates targeted training data from the
teacher to address each weakness category, creates a new dataset version,
and triggers a follow-up training run.  The loop is bounded by
max_iterations and records detailed improvement deltas.

The loop operates in three phases per iteration:
1. ANALYSE — categorize failures from the latest evaluation
2. GENERATE — create targeted training data for the weakest categories
3. RETRAIN — fine-tune on the augmented dataset and re-evaluate

Safety constraints:
- Maximum iterations are bounded (default 5)
- Maximum records per iteration are bounded (default 500)
- Each iteration requires explicit approval in the UI (auto-approve disabled by default)
- All generated data goes through the cleaning pipeline before use
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from ..observability import get_logger

log = get_logger("improvement.loop")


class LoopStatus(str, Enum):
    IDLE = "idle"
    ANALYSING = "analysing"
    GENERATING = "generating"
    CLEANING = "cleaning"
    REVIEWING = "reviewing"      # waiting for user approval
    TRAINING = "training"
    EVALUATING = "evaluating"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass
class ImprovementPlan:
    """A plan for one iteration of improvement."""
    iteration: int
    target_categories: list[str]
    records_per_category: int
    total_records_planned: int
    generation_prompts: list[dict] = field(default_factory=list)


@dataclass
class ImprovementIteration:
    """Result of one improvement iteration."""
    iteration: int
    status: str = "pending"
    target_categories: list[str] = field(default_factory=list)
    records_generated: int = 0
    records_after_cleaning: int = 0
    training_run_id: Optional[str] = None
    metrics_before: dict[str, float] = field(default_factory=dict)
    metrics_after: dict[str, float] = field(default_factory=dict)
    improvement_delta: dict[str, float] = field(default_factory=dict)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    error: Optional[str] = None


@dataclass
class ImprovementConfig:
    """Configuration for the improvement loop."""
    max_iterations: int = 5
    max_records_per_iteration: int = 500
    min_records_per_category: int = 20
    auto_approve: bool = False
    min_improvement_threshold: float = 1.0   # minimum % improvement to continue
    target_categories: list[str] | None = None  # None = auto-detect from failures
    generation_temperature: float = 0.7


@dataclass
class ImprovementReport:
    """Complete report of the improvement loop."""
    total_iterations: int = 0
    status: str = LoopStatus.IDLE.value
    iterations: list[ImprovementIteration] = field(default_factory=list)
    overall_improvement: dict[str, float] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_iterations": self.total_iterations,
            "status": self.status,
            "iterations": [
                {
                    "iteration": it.iteration,
                    "status": it.status,
                    "target_categories": it.target_categories,
                    "records_generated": it.records_generated,
                    "records_after_cleaning": it.records_after_cleaning,
                    "improvement_delta": it.improvement_delta,
                    "error": it.error,
                }
                for it in self.iterations
            ],
            "overall_improvement": self.overall_improvement,
            "recommendations": self.recommendations,
        }


# ── Prompt Generation for Targeted Data ─────────────────────────────

CATEGORY_PROMPT_TEMPLATES = {
    "missing_knowledge": (
        "Generate a training example where the assistant demonstrates deep knowledge about {topic}. "
        "The question should test understanding of a specific concept, and the answer should be "
        "detailed, accurate, and educational."
    ),
    "incorrect_reasoning": (
        "Generate a training example that requires multi-step logical reasoning about {topic}. "
        "The question should have a definitive answer that requires careful analysis, "
        "and the response should show clear step-by-step reasoning."
    ),
    "hallucination": (
        "Generate a training example where the assistant correctly identifies what it knows "
        "and doesn't know about {topic}. When uncertain, the response should express "
        "appropriate epistemic humility rather than fabricating information."
    ),
    "formatting_failure": (
        "Generate a training example where the response must be in a specific structured format "
        "(JSON, markdown table, or numbered list). The question should clearly specify the "
        "required format, and the response must comply exactly."
    ),
    "citation_failure": (
        "Generate a training example where the assistant provides a well-sourced response about {topic}. "
        "Include specific references, dates, or attributions where appropriate."
    ),
    "instruction_following": (
        "Generate a training example with precise constraints (word count, format, tone, "
        "audience level). The response must follow every stated constraint exactly."
    ),
    "domain_terminology": (
        "Generate a training example about {topic} that correctly uses domain-specific "
        "terminology. The response should demonstrate expertise with precise technical vocabulary."
    ),
    "excessive_refusal": (
        "Generate a training example where the assistant helpfully answers a question about {topic} "
        "that a cautious model might incorrectly refuse. The response should be helpful, "
        "accurate, and appropriately scoped."
    ),
    "truncation": (
        "Generate a training example with a complete, well-structured response about {topic}. "
        "The response should have a clear beginning, middle, and conclusion."
    ),
    "tool_selection_error": (
        "Generate a training example where the assistant correctly identifies which tool or "
        "approach is most appropriate for solving a problem about {topic}."
    ),
}


def generate_improvement_prompts(
    failure_categories: dict[str, int],
    records_per_category: int,
    topics: list[str] | None = None,
) -> list[dict]:
    """Generate teacher prompts targeting specific failure categories.

    Returns records in schema_detect prompt_only format so they can be
    fed through the existing teacher generation pipeline.
    """
    topics = topics or ["the subject matter", "the domain"]
    prompts = []

    for category, count in sorted(failure_categories.items(), key=lambda x: -x[1]):
        template = CATEGORY_PROMPT_TEMPLATES.get(
            category,
            "Generate a diverse, high-quality training example about {topic} "
            "that tests the model's ability to provide accurate, complete responses."
        )

        n_to_generate = min(count * 2, records_per_category)
        for i in range(n_to_generate):
            topic = topics[i % len(topics)]
            prompt_text = template.format(topic=topic)
            prompts.append({
                "shape": "prompt_only",
                "data": {
                    "prompt": prompt_text,
                    "system": (
                        "You are generating training data for a specialized AI model. "
                        "Create a realistic user question and a high-quality assistant response. "
                        "Format your output as a JSON object with 'question' and 'answer' fields."
                    ),
                },
                "_meta": {
                    "category": category,
                    "iteration_source": "improvement_loop",
                },
            })

    return prompts


def analyse_improvement_needs(
    failure_report: dict[str, Any],
    config: ImprovementConfig,
) -> ImprovementPlan:
    """Determine which categories need the most improvement and how many records to generate."""
    categories = failure_report.get("categories", {})
    if not categories:
        return ImprovementPlan(
            iteration=1,
            target_categories=[],
            records_per_category=0,
            total_records_planned=0,
        )

    # Sort by failure count (most failures first)
    sorted_cats = sorted(categories.items(), key=lambda x: -x[1].get("count", len(x[1])) if isinstance(x[1], dict) else -len(x[1]))

    # Select target categories
    if config.target_categories:
        targets = [c for c, _ in sorted_cats if c in config.target_categories]
    else:
        # Auto-select top categories that have enough failures
        targets = [c for c, data in sorted_cats[:5]]

    records_per_cat = min(
        config.max_records_per_iteration // max(1, len(targets)),
        config.max_records_per_iteration,
    )
    records_per_cat = max(records_per_cat, config.min_records_per_category)

    return ImprovementPlan(
        iteration=1,
        target_categories=targets,
        records_per_category=records_per_cat,
        total_records_planned=records_per_cat * len(targets),
    )


def should_continue_loop(
    report: ImprovementReport,
    config: ImprovementConfig,
) -> tuple[bool, str]:
    """Decide whether to continue the improvement loop."""
    if report.total_iterations >= config.max_iterations:
        return False, f"Reached maximum iterations ({config.max_iterations})"

    if not report.iterations:
        return True, "No iterations completed yet"

    last = report.iterations[-1]

    if last.status == "failed":
        return False, f"Last iteration failed: {last.error}"

    # Check if improvement is sufficient
    if last.improvement_delta:
        max_improvement = max(last.improvement_delta.values(), default=0)
        if max_improvement < config.min_improvement_threshold:
            return False, (
                f"Improvement ({max_improvement:.1f}%) below threshold "
                f"({config.min_improvement_threshold}%)"
            )

    return True, "Continuing improvement loop"
