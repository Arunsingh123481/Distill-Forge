import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.data_pipeline import build_dataset, to_messages


def test_alpaca_to_messages():
    msgs = to_messages("alpaca", {"instruction": "Summarize", "input": "text", "output": "short"})
    assert msgs[0]["role"] == "user" and "Summarize" in msgs[0]["content"]
    assert msgs[1] == {"role": "assistant", "content": "short"}


def test_prompt_response_to_messages_with_system():
    msgs = to_messages("prompt_response", {"prompt": "hi", "response": "hello", "system": "be nice"})
    assert msgs[0] == {"role": "system", "content": "be nice"}
    assert msgs[-1] == {"role": "assistant", "content": "hello"}


def test_dedup():
    recs = [{"shape": "alpaca", "data": {"instruction": "hi", "output": "yo"}}] * 5
    train, val, stats = build_dataset(recs, val_ratio=0.0)
    assert stats.deduped == 4
    assert len(train) == 1


def test_length_filters():
    recs = [
        {"shape": "alpaca", "data": {"instruction": "x", "output": "y"}},         # too short (min_chars default 2 -> "x"+"y" = 2, keep)
        {"shape": "alpaca", "data": {"instruction": "a" * 30000, "output": "b"}},  # too long
    ]
    train, val, stats = build_dataset(recs, val_ratio=0.0, min_chars=5, max_chars=25000)
    assert stats.filtered_short == 1
    assert stats.filtered_long == 1
    assert len(train) == 0


def test_val_split_only_kicks_in_above_threshold():
    recs = [{"shape": "alpaca", "data": {"instruction": f"q{i}", "output": f"a{i}"}} for i in range(5)]
    train, val, stats = build_dataset(recs, val_ratio=0.2)
    assert len(val) == 0  # dataset too small (<=20) to bother splitting
    assert len(train) == 5


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")


