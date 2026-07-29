"""Tests for dataset generator, DPO, and quantization modules."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.datasets.generator import (
    GeneratorConfig,
    generate_from_seeds,
    generate_for_domain,
    records_to_jsonl,
)
from app.training.dpo import (
    DPOConfig,
    PreferencePair,
    validate_preference_dataset,
    generate_preference_pairs_from_outputs,
    pairs_to_jsonl,
)
from app.training.quantize import (
    QuantConfig,
    recommend_quant_config,
    estimate_gguf_size,
    quant_size_table,
)


def test_generator_from_seeds_offline():
    seeds = ["How do I reset my password?", "What is your refund policy?"]
    config = GeneratorConfig(output_format="messages")
    records = generate_from_seeds(seeds, config)
    assert len(records) == 2
    assert records[0]["shape"] == "messages"
    assert records[0]["_meta"]["generated"] is True


def test_generator_for_domain():
    records = generate_for_domain("customer_support", n_records=5)
    assert len(records) == 5


def test_records_to_jsonl():
    records = generate_for_domain("general", n_records=2)
    jsonl_str = records_to_jsonl(records)
    assert len(jsonl_str.splitlines()) == 2


def test_dpo_preference_validation():
    records = [
        {"prompt": "What is Python?", "chosen": "A programming language.", "rejected": "A snake."},
        {"invalid": "missing chosen/rejected"},
    ]
    valid, errors = validate_preference_dataset(records)
    assert len(valid) == 1
    assert len(errors) == 1
    assert valid[0].chosen == "A programming language."


def test_dpo_pair_generation():
    prompts = ["Q1", "Q2"]
    good = ["Good 1", "Good 2"]
    bad = ["Bad 1", "Bad 2"]
    pairs = generate_preference_pairs_from_outputs(prompts, good, bad)
    assert len(pairs) == 2
    assert pairs[0].chosen == "Good 1"
    assert pairs[0].rejected == "Bad 1"

    jsonl_str = pairs_to_jsonl(pairs)
    assert len(jsonl_str.splitlines()) == 2


def test_quantize_recommendation():
    rec_edge = recommend_quant_config("edge", params_billion=0.5)
    assert rec_edge.method == "gguf"
    assert rec_edge.gguf_type == "Q4_K_M"

    rec_server = recommend_quant_config("server", vram_gb=24.0)
    assert rec_server.method == "bnb_int8"


def test_quantize_size_estimation():
    size_q4 = estimate_gguf_size(1.5, "Q4_K_M")
    size_f16 = estimate_gguf_size(1.5, "F16")
    assert size_q4 < size_f16
    assert size_q4 > 0.5

    table = quant_size_table(7.0)
    assert "Q4_K_M" in table
    assert "F16" in table
    assert table["Q4_K_M"] < table["F16"]


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
