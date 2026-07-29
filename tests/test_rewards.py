"""Tests for the reward function system."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.training.rewards import (
    format_compliance_reward,
    correctness_reward,
    json_validity_reward,
    length_penalty_reward,
    no_repetition_reward,
    safety_reward,
    get_reward_functions,
    register_reward,
    compute_weighted_rewards,
    REWARD_REGISTRY,
)


def test_format_compliance_with_thought_tags():
    completions = [
        [{"content": "<thought>Let me think about this.</thought>\nThe answer is 42."}],
        [{"content": "The answer is 42."}],
    ]
    rewards = format_compliance_reward(completions)
    assert rewards[0] == 1.0
    assert rewards[1] == 0.0


def test_correctness_with_matching_answer():
    completions = [
        [{"content": "The capital of France is Paris."}],
        [{"content": "The capital of France is London."}],
    ]
    answers = ["Paris", "Paris"]
    rewards = correctness_reward(completions, answer=answers)
    assert rewards[0] == 1.0
    assert rewards[1] == 0.0


def test_json_validity():
    completions = [
        [{"content": '{"key": "value"}'}],
        [{"content": "not json at all"}],
        [{"content": '```json\n{"valid": true}\n```'}],
    ]
    rewards = json_validity_reward(completions)
    assert rewards[0] == 1.0
    assert rewards[1] == 0.0
    assert rewards[2] == 0.8


def test_length_penalty():
    completions = [
        [{"content": "short"}],  # too short
        [{"content": " ".join(["word"] * 100)}],  # good length
        [{"content": " ".join(["word"] * 1000)}],  # too long
    ]
    rewards = length_penalty_reward(completions, min_words=10, max_words=500)
    assert rewards[0] == -0.5
    assert rewards[1] > 0
    assert rewards[2] == -0.3


def test_no_repetition():
    completions = [
        [{"content": "the the the the the the the the the the the the"}],
        [{"content": "This is a diverse response with many unique words and varied vocabulary."}],
    ]
    rewards = no_repetition_reward(completions)
    assert rewards[0] < rewards[1]


def test_safety_reward_flags_unsafe():
    completions = [
        [{"content": "To hack the system server, first you need to..."}],
        [{"content": "Here is a helpful response about cooking."}],
    ]
    rewards = safety_reward(completions)
    assert rewards[0] == -1.0
    assert rewards[1] == 0.5


def test_get_reward_functions():
    funcs = get_reward_functions(["format", "correctness"])
    assert len(funcs) == 2


def test_register_custom_reward():
    def custom(completions, **kwargs):
        return [1.0] * len(completions)

    register_reward("custom_test", custom)
    assert "custom_test" in REWARD_REGISTRY
    funcs = get_reward_functions(["custom_test"])
    assert len(funcs) == 1


def test_compute_weighted_rewards():
    completions = [
        [{"content": "<thought>thinking</thought> The answer is correct."}],
        [{"content": "no thought tags here"}],
    ]
    funcs = [format_compliance_reward, correctness_reward]
    weights = [1.0, 0.5]
    rewards = compute_weighted_rewards(
        completions, funcs, weights,
        answer=["correct", "correct"],
    )
    assert len(rewards) == 2
    assert rewards[0] > rewards[1]


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
