"""
router.py — sends each request to the cheap/fast student model by default,
and falls back to the (expensive, slow, but reliable) teacher when the
student looks unfamiliar with the request, or its actual answer looks bad.

This is the mechanism that CAN get you a >90% cost/latency reduction — but
that number depends on your traffic mix and how good your student turned out,
not on this file. What this file gives you is the routing decision itself
plus real instrumentation (RoutingStats) so you measure your own number
instead of trusting a marketing claim. tests/test_router.py works through a
concrete example: with realistic per-token price/latency ratios and a 96/4
student/teacher split, the math clears 90% on both axes — and a second test
shows a worse split honestly reporting a lower number, so you can see the
accounting isn't rigged to always say yes.

Two-phase design (a cascade, not a single classifier):
  pre_generation_route()   decide BEFORE running the student at all, so an
                            out-of-distribution prompt skips straight to the
                            teacher instead of burning student latency first
  post_generation_check()  decide AFTER the student has answered — catches a
                            familiar-looking prompt that the student still
                            answered badly (reuses eval_gate.py's degeneracy
                            and refusal checks, rather than new logic)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .eval_gate import is_degenerate, looks_like_refusal


def _tokenize(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class RouteDecision:
    route: str  # "student" | "teacher"
    reason: str
    similarity: float


class Router:
    """Dependency-free default similarity: word-overlap (Jaccard) against
    the training corpus. This is deliberately cheap and a bit crude — swap in
    real embeddings (sentence-transformers, or the student's own encoder) for
    production; nothing else about the interface changes."""

    def __init__(
        self,
        training_corpus_texts: list,
        similarity_threshold: float = 0.12,
        always_escalate_patterns: "list | None" = None,
    ):
        self._corpus = [_tokenize(t) for t in training_corpus_texts if t and t.strip()]
        self.similarity_threshold = similarity_threshold
        self._escalate_re = [re.compile(p, re.I) for p in (always_escalate_patterns or [])]

    @property
    def corpus_size(self) -> int:
        return len(self._corpus)

    def best_similarity(self, prompt: str) -> float:
        if not self._corpus:
            return 0.0
        toks = _tokenize(prompt)
        return max((_jaccard(toks, c) for c in self._corpus), default=0.0)

    def pre_generation_route(self, prompt: str) -> RouteDecision:
        for pat in self._escalate_re:
            if pat.search(prompt):
                return RouteDecision("teacher", f"matched always-escalate pattern /{pat.pattern}/", 0.0)

        sim = self.best_similarity(prompt)
        if sim < self.similarity_threshold:
            return RouteDecision("teacher", f"looks out-of-distribution (similarity {sim:.2f} < {self.similarity_threshold})", sim)
        return RouteDecision("student", f"similar enough to training data (similarity {sim:.2f})", sim)

    def post_generation_check(self, student_output: str, similarity: float) -> RouteDecision:
        degenerate, reason = is_degenerate(student_output)
        if degenerate:
            return RouteDecision("teacher", f"student output was degenerate: {reason}", similarity)
        if looks_like_refusal(student_output):
            return RouteDecision("teacher", "student refused — escalating for a real answer", similarity)
        return RouteDecision("student", "student answer passed quality checks", similarity)


@dataclass
class RoutingStats:
    """Feed it every routing decision plus YOUR OWN measured $/1K-token and
    ms/request numbers for each model — it computes the actual savings from
    that, rather than asserting a fixed percentage. The example numbers in
    tests/test_router.py are illustrative, not real prices; replace them with
    what you actually pay and actually measure."""
    teacher_cost_per_1k: float
    student_cost_per_1k: float
    teacher_latency_ms: float
    student_latency_ms: float
    avg_tokens_per_request: float = 500

    student_count: int = 0
    teacher_count: int = 0

    def record(self, route: str) -> None:
        if route == "student":
            self.student_count += 1
        else:
            self.teacher_count += 1

    def report(self) -> dict:
        total = self.student_count + self.teacher_count
        if total == 0:
            return {"total_requests": 0}

        scale = self.avg_tokens_per_request / 1000
        actual_cost = (self.student_count * self.student_cost_per_1k + self.teacher_count * self.teacher_cost_per_1k) * scale
        baseline_cost = total * self.teacher_cost_per_1k * scale

        actual_latency = (self.student_count * self.student_latency_ms + self.teacher_count * self.teacher_latency_ms) / total
        baseline_latency = self.teacher_latency_ms

        return {
            "total_requests": total,
            "routed_to_student_pct": round(100 * self.student_count / total, 1),
            "cost_reduction_pct": round(100 * (1 - actual_cost / baseline_cost), 1) if baseline_cost else 0.0,
            "latency_reduction_pct": round(100 * (1 - actual_latency / baseline_latency), 1) if baseline_latency else 0.0,
        }


