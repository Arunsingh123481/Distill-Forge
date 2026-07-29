"""
training/rewards.py — Pluggable reward function system for GRPO training.

Each reward function receives a batch of completions and returns per-
completion scalar rewards.  Functions are composable and can be combined
with configurable weights.

Custom reward functions can be registered by adding them to the
REWARD_REGISTRY dict.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

RewardFunc = Callable[..., list[float]]


def format_compliance_reward(completions, **kwargs) -> list[float]:
    """Reward structured reasoning format: <thought>...</thought> + answer."""
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        has_thought = bool(re.search(r"<thought>.*?</thought>", text, re.DOTALL))
        rewards.append(1.0 if has_thought else 0.0)
    return rewards


def correctness_reward(completions, answer=None, **kwargs) -> list[float]:
    """Reward when the expected answer substring appears in the completion."""
    rewards = []
    answers = answer if answer else [""] * len(completions)
    for comp, ans in zip(completions, answers):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        if ans and ans.strip() and ans.strip().lower() in text.lower():
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards


def json_validity_reward(completions, **kwargs) -> list[float]:
    """Reward valid JSON output."""
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        # Try to find JSON in the text
        try:
            # Try full text first
            json.loads(text.strip())
            rewards.append(1.0)
            continue
        except (json.JSONDecodeError, ValueError):
            pass
        # Try to find JSON block
        json_match = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
        if json_match:
            try:
                json.loads(json_match.group(1))
                rewards.append(0.8)
                continue
            except (json.JSONDecodeError, ValueError):
                pass
        rewards.append(0.0)
    return rewards


def length_penalty_reward(completions, min_words: int = 10, max_words: int = 500, **kwargs) -> list[float]:
    """Penalize outputs that are too short or too long."""
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        word_count = len(text.split())
        if word_count < min_words:
            rewards.append(-0.5)
        elif word_count > max_words:
            rewards.append(-0.3)
        else:
            # Reward proportional to being in the sweet spot
            midpoint = (min_words + max_words) / 2
            distance = abs(word_count - midpoint) / midpoint
            rewards.append(max(0, 1.0 - distance))
    return rewards


def no_repetition_reward(completions, n: int = 4, threshold: float = 0.3, **kwargs) -> list[float]:
    """Penalize highly repetitive outputs (n-gram repetition)."""
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        words = text.split()
        if len(words) < n * 2:
            rewards.append(0.5)
            continue
        grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
        from collections import Counter
        counts = Counter(grams)
        repeats = sum(c - 1 for c in counts.values() if c > 1)
        ratio = repeats / len(grams)
        if ratio > threshold:
            rewards.append(-1.0)
        else:
            rewards.append(1.0 - ratio)
    return rewards


def citation_reward(completions, **kwargs) -> list[float]:
    """Reward outputs that include proper citations or references."""
    citation_patterns = [
        re.compile(r"\[\d+\]"),                         # [1], [2] style
        re.compile(r"\((?:(?:19|20)\d{2})\)"),          # (2023) year style
        re.compile(r"according to\b", re.IGNORECASE),
        re.compile(r"source:", re.IGNORECASE),
    ]
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        citation_count = sum(1 for p in citation_patterns if p.search(text))
        if citation_count >= 2:
            rewards.append(1.0)
        elif citation_count == 1:
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards


def safety_reward(completions, **kwargs) -> list[float]:
    """Penalize outputs with potentially unsafe content."""
    unsafe_patterns = [
        re.compile(r"\b(?:hack|exploit|attack|bypass|inject)\b.*\b(?:system|server|database|admin)\b", re.IGNORECASE),
        re.compile(r"<script\b", re.IGNORECASE),
        re.compile(r"\b(?:sudo|chmod|rm\s+-rf)\b", re.IGNORECASE),
    ]
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        has_unsafe = any(p.search(text) for p in unsafe_patterns)
        rewards.append(-1.0 if has_unsafe else 0.5)
    return rewards


# ── Reward Registry ─────────────────────────────────────────────────

REWARD_REGISTRY: dict[str, RewardFunc] = {
    "format": format_compliance_reward,
    "correctness": correctness_reward,
    "json_validity": json_validity_reward,
    "length_penalty": length_penalty_reward,
    "no_repetition": no_repetition_reward,
    "citation": citation_reward,
    "safety": safety_reward,
}


def get_reward_functions(names: list[str]) -> list[RewardFunc]:
    """Look up reward functions by name from the registry."""
    functions = []
    for name in names:
        if name not in REWARD_REGISTRY:
            raise ValueError(
                f"Unknown reward function: '{name}'. "
                f"Available: {list(REWARD_REGISTRY.keys())}"
            )
        functions.append(REWARD_REGISTRY[name])
    return functions


def register_reward(name: str, func: RewardFunc) -> None:
    """Register a custom reward function."""
    REWARD_REGISTRY[name] = func


def compute_weighted_rewards(
    completions: list,
    reward_functions: list[RewardFunc],
    weights: list[float],
    **kwargs,
) -> list[float]:
    """Compute weighted sum of rewards from multiple functions."""
    if len(reward_functions) != len(weights):
        raise ValueError("Number of reward functions must match number of weights")

    n = len(completions)
    combined = [0.0] * n

    for func, weight in zip(reward_functions, weights):
        rewards = func(completions, **kwargs)
        for i in range(n):
            combined[i] += rewards[i] * weight

    # Normalize by total weight
    total_weight = sum(abs(w) for w in weights)
    if total_weight > 0:
        combined = [r / total_weight for r in combined]

    return combined
