import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.router import Router, RoutingStats

TRAINING_CORPUS = [
    "How do I reset my password?",
    "Can I get a refund on my order?",
    "How do I export my data as a CSV file?",
    "My file upload keeps failing, what should I do?",
    "Is there a mobile app available?",
    "Do you offer a student discount?",
]


def test_familiar_prompt_routes_to_student():
    router = Router(TRAINING_CORPUS)
    d = router.pre_generation_route("How do I reset my account password?")
    assert d.route == "student"


def test_unfamiliar_prompt_escalates_to_teacher():
    router = Router(TRAINING_CORPUS)
    d = router.pre_generation_route("Derive the Navier-Stokes equations from first principles.")
    assert d.route == "teacher"
    assert "out-of-distribution" in d.reason


def test_always_escalate_pattern_overrides_similarity():
    router = Router(TRAINING_CORPUS, always_escalate_patterns=[r"\brefund\b"])
    d = router.pre_generation_route("Can I get a refund, my card was charged twice?")
    assert d.route == "teacher"
    assert "always-escalate" in d.reason


def test_post_generation_check_catches_degenerate_output():
    router = Router(TRAINING_CORPUS)
    d = router.post_generation_check("the the the the the the the the the the the the", similarity=0.5)
    assert d.route == "teacher"


def test_post_generation_check_catches_refusal():
    router = Router(TRAINING_CORPUS)
    d = router.post_generation_check("I cannot help with that request.", similarity=0.5)
    assert d.route == "teacher"


def test_post_generation_check_passes_good_output():
    router = Router(TRAINING_CORPUS)
    d = router.post_generation_check("Click 'Forgot password' on the login page and follow the emailed link.", similarity=0.5)
    assert d.route == "student"


def test_routing_stats_clears_90_percent_with_realistic_split():
    # Illustrative numbers, not real prices — plug in what you actually pay/measure.
    stats = RoutingStats(
        teacher_cost_per_1k=15.0, student_cost_per_1k=0.15,
        teacher_latency_ms=3000, student_latency_ms=100,
        avg_tokens_per_request=600,
    )
    for _ in range(96):
        stats.record("student")
    for _ in range(4):
        stats.record("teacher")

    report = stats.report()
    assert report["total_requests"] == 100
    assert report["routed_to_student_pct"] == 96.0
    assert report["cost_reduction_pct"] > 90.0
    assert report["latency_reduction_pct"] > 90.0


def test_routing_stats_honestly_reports_a_worse_split():
    # Same prices/latencies, but only 60% of traffic is confidently routable —
    # the report should show a real, much lower number, not a rigged one.
    stats = RoutingStats(
        teacher_cost_per_1k=15.0, student_cost_per_1k=0.15,
        teacher_latency_ms=3000, student_latency_ms=100,
        avg_tokens_per_request=600,
    )
    for _ in range(60):
        stats.record("student")
    for _ in range(40):
        stats.record("teacher")

    report = stats.report()
    assert report["routed_to_student_pct"] == 60.0
    assert report["cost_reduction_pct"] < 65.0  # meaningfully lower than the 96/4 case
    assert report["latency_reduction_pct"] < 65.0


def test_routing_stats_handles_zero_requests():
    stats = RoutingStats(teacher_cost_per_1k=1, student_cost_per_1k=1, teacher_latency_ms=1, student_latency_ms=1)
    assert stats.report() == {"total_requests": 0}


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")


