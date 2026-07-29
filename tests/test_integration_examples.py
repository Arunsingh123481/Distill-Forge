import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import data_pipeline, schema_detect

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_prompts_only_example_detected_correctly():
    payload = json.loads((EXAMPLES_DIR / "prompts_only.json").read_text())
    report = schema_detect.detect(payload)
    assert report.dataset_shape == schema_detect.Shape.PROMPT_ONLY
    assert report.needs_teacher_generation
    assert report.valid == len(payload)
    assert report.errors == []


def test_paired_chat_example_full_pipeline_to_jsonl():
    payload = json.loads((EXAMPLES_DIR / "paired_chat.json").read_text())
    report = schema_detect.detect(payload)
    assert report.dataset_shape == schema_detect.Shape.CHAT_MESSAGES
    assert not report.needs_teacher_generation
    assert report.valid == len(payload)

    train, val, stats = data_pipeline.build_dataset(report.records, val_ratio=0.0)
    assert stats.input_records == len(payload)
    assert stats.deduped == 0  # every record here is distinct
    assert len(train) == len(payload)

    with tempfile.TemporaryDirectory() as d:
        out_path = Path(d) / "train.jsonl"
        data_pipeline.write_jsonl(out_path, train)
        lines = out_path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == len(payload)
        first = json.loads(lines[0])
        assert "messages" in first
        assert first["messages"][-1]["role"] == "assistant"


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")


