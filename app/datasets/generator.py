"""
datasets/generator.py — Teacher-powered training data generator.

Generates synthetic training data by prompting a teacher model and converting
responses into the distill-forge JSONL format.  Works with any provider
supported by teacher_client.py and the registry adapters.

Supports:
  - Bulk generation from a topic/seed list
  - Augmentation of existing examples (rephrase, add variants)
  - Format: messages (chat), prompt-response pair, or alpaca

All generated records are tagged with _meta.generated=True so the cleaning
pipeline and quality scorer can apply extra scrutiny.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..observability import get_logger

log = get_logger("datasets.generator")


@dataclass
class GeneratorConfig:
    """Configuration for teacher-based data generation."""
    provider: str = "openai_api"           # which teacher provider to use
    teacher_model: str = "gpt-4o-mini"    # cost-efficient teacher default
    temperature: float = 0.85
    max_tokens: int = 1024
    batch_size: int = 10
    max_retries: int = 3
    system_prompt: str = (
        "You are generating high-quality training data for a specialized AI model. "
        "Return ONLY a JSON object with fields: 'question' (string) and 'answer' (string). "
        "Make the question realistic and the answer accurate, detailed, and educational."
    )
    output_format: str = "messages"        # "messages" | "prompt_response" | "alpaca"
    include_cot: bool = False              # wrap answer in <thought>...</thought>


DOMAIN_SEED_TEMPLATES: dict[str, list[str]] = {
    "customer_support": [
        "How do I reset my password?",
        "I have a billing issue with my subscription.",
        "My order hasn't arrived after 2 weeks.",
        "How do I cancel my account?",
        "Can I get a refund for a defective product?",
        "How do I update my payment method?",
        "I'm having trouble logging into my account.",
        "Where can I find my invoice?",
    ],
    "code_review": [
        "Review this Python function for bugs and best practices.",
        "How can I make this SQL query more efficient?",
        "What design patterns should I use for this class?",
        "Is this REST API endpoint following best practices?",
        "Identify security vulnerabilities in this code.",
    ],
    "medical_qa": [
        "What are the common symptoms of Type 2 diabetes?",
        "How does ibuprofen work to reduce pain?",
        "What is the difference between a virus and bacteria?",
        "What dietary changes can help lower blood pressure?",
        "When should someone see a doctor for a headache?",
    ],
    "legal_qa": [
        "What is the difference between civil and criminal law?",
        "How does the statute of limitations work?",
        "What are my rights if I'm arrested?",
        "What is intellectual property law?",
        "How does a contract become legally binding?",
    ],
    "general": [
        "Explain the concept of machine learning in simple terms.",
        "What are the main causes of climate change?",
        "How does compound interest work?",
        "What is the difference between a democracy and a republic?",
        "How do vaccines work?",
    ],
}


def _format_as_messages(question: str, answer: str, system: str = "") -> dict[str, Any]:
    """Convert Q/A pair to messages format."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": question})
    messages.append({"role": "assistant", "content": answer})
    return {
        "shape": "messages",
        "data": {"messages": messages},
        "_meta": {"generated": True, "generated_at": time.time()},
    }


def _format_as_prompt_response(question: str, answer: str) -> dict[str, Any]:
    """Convert Q/A pair to prompt-response format."""
    return {
        "shape": "prompt_response",
        "data": {"prompt": question, "response": answer},
        "_meta": {"generated": True, "generated_at": time.time()},
    }


def _format_as_alpaca(question: str, answer: str) -> dict[str, Any]:
    """Convert Q/A pair to alpaca format."""
    return {
        "shape": "alpaca",
        "data": {"instruction": question, "output": answer, "input": ""},
        "_meta": {"generated": True, "generated_at": time.time()},
    }


def _apply_cot(answer: str) -> str:
    """Wrap answer in chain-of-thought tags if not already present."""
    if "<thought>" in answer:
        return answer
    # Add a synthetic thought wrapper
    return f"<thought>\nLet me think through this carefully.\n</thought>\n{answer}"


def generate_from_seeds(
    seeds: list[str],
    config: Optional[GeneratorConfig] = None,
    call_teacher: Optional[Callable[[str, str], str]] = None,
) -> list[dict[str, Any]]:
    """
    Generate training records from a list of seed questions.

    Args:
        seeds: List of user question seeds.
        config: Generator configuration.
        call_teacher: Optional function(system, user) -> str for calling a live teacher.
                      If None, returns placeholder records for offline testing.

    Returns:
        List of training records in the configured output format.
    """
    config = config or GeneratorConfig()
    records = []

    for i, seed in enumerate(seeds):
        for attempt in range(config.max_retries):
            try:
                if call_teacher is not None:
                    raw = call_teacher(config.system_prompt, seed)
                    try:
                        parsed = json.loads(raw)
                        question = parsed.get("question", seed)
                        answer = parsed.get("answer", raw)
                    except (json.JSONDecodeError, AttributeError):
                        question = seed
                        answer = raw
                else:
                    # Offline / test mode — return placeholder
                    question = seed
                    answer = f"[Generated answer for: {seed}]"

                if config.include_cot:
                    answer = _apply_cot(answer)

                if config.output_format == "messages":
                    record = _format_as_messages(question, answer)
                elif config.output_format == "prompt_response":
                    record = _format_as_prompt_response(question, answer)
                else:
                    record = _format_as_alpaca(question, answer)

                record["_meta"]["seed_index"] = i
                record["_meta"]["provider"] = config.provider
                record["_meta"]["teacher_model"] = config.teacher_model
                records.append(record)
                break
            except Exception as e:
                log.warning("generation_failed", extra={"seed": seed, "attempt": attempt, "error": str(e)})
                if attempt == config.max_retries - 1:
                    log.error("generation_exhausted", extra={"seed": seed})
    return records


def generate_for_domain(
    domain: str,
    n_records: int = 50,
    config: Optional[GeneratorConfig] = None,
    call_teacher: Optional[Callable[[str, str], str]] = None,
) -> list[dict[str, Any]]:
    """
    Generate training records for a specific domain using built-in seed templates.

    Args:
        domain: One of the keys in DOMAIN_SEED_TEMPLATES, or 'general'.
        n_records: How many records to generate.
        config: Generator configuration.
        call_teacher: Optional live teacher function.
    """
    seeds_pool = DOMAIN_SEED_TEMPLATES.get(domain, DOMAIN_SEED_TEMPLATES["general"])
    # Repeat seeds until we have n_records worth (with variation prompts)
    augmented_seeds = []
    variations = [
        "Explain {seed}",
        "Give me a step-by-step guide: {seed}",
        "What should I know about: {seed}",
        "Provide a detailed answer to: {seed}",
        "{seed}",
    ]
    while len(augmented_seeds) < n_records:
        seed = random.choice(seeds_pool)
        template = random.choice(variations)
        augmented_seeds.append(template.format(seed=seed))

    return generate_from_seeds(augmented_seeds[:n_records], config, call_teacher)


def augment_existing(
    records: list[dict[str, Any]],
    n_variants: int = 2,
    config: Optional[GeneratorConfig] = None,
    call_teacher: Optional[Callable[[str, str], str]] = None,
) -> list[dict[str, Any]]:
    """
    Augment an existing dataset by generating paraphrase/variant records.

    For each record in the input, generates n_variants new records by
    rephrasing the original question.
    """
    rephrase_system = (
        "You are paraphrasing training data. Given a question and answer, "
        "create a DIFFERENT but equivalent question that tests the same knowledge. "
        "Return ONLY a JSON object with 'question' and 'answer' fields. "
        "Keep the answer identical or very similar to the original."
    )
    config = config or GeneratorConfig(system_prompt=rephrase_system)

    augmented = []
    for record in records:
        data = record.get("data", {})
        # Extract Q/A from various shapes
        if "messages" in data:
            msgs = data["messages"]
            user_msgs = [m["content"] for m in msgs if m["role"] == "user"]
            asst_msgs = [m["content"] for m in msgs if m["role"] == "assistant"]
            original_q = user_msgs[0] if user_msgs else ""
            original_a = asst_msgs[0] if asst_msgs else ""
        elif "prompt" in data:
            original_q = data.get("prompt", "")
            original_a = data.get("response", "")
        elif "instruction" in data:
            original_q = data.get("instruction", "")
            original_a = data.get("output", "")
        else:
            continue

        for _ in range(n_variants):
            seed = f"Original question: {original_q}\nOriginal answer: {original_a[:200]}..."
            variants = generate_from_seeds([seed], config, call_teacher)
            for v in variants:
                v["_meta"]["augmented_from"] = record.get("_meta", {}).get("seed_index")
                augmented.append(v)

    return augmented


def records_to_jsonl(records: list[dict[str, Any]]) -> str:
    """Serialize records to JSONL string for saving."""
    lines = []
    for record in records:
        data = record.get("data", {})
        if "messages" in data:
            lines.append(json.dumps({"messages": data["messages"]}, ensure_ascii=False))
        elif "prompt" in data:
            lines.append(json.dumps({"prompt": data["prompt"], "response": data.get("response", "")}, ensure_ascii=False))
        elif "instruction" in data:
            lines.append(json.dumps(data, ensure_ascii=False))
    return "\n".join(lines)
