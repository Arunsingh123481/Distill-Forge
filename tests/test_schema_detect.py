import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.schema_detect import Shape, detect


def test_prompt_only():
    r = detect([{"prompt": "hi"}, {"prompt": "there"}])
    assert r.dataset_shape == Shape.PROMPT_ONLY
    assert r.needs_teacher_generation
    assert r.valid == 2


def test_prompt_response_pair():
    r = detect([{"prompt": "2+2?", "response": "4"}])
    assert r.dataset_shape == Shape.PROMPT_RESPONSE
    assert not r.needs_teacher_generation


def test_chat_messages():
    r = detect([{"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]}])
    assert r.dataset_shape == Shape.CHAT_MESSAGES
    assert not r.needs_teacher_generation


def test_alpaca():
    r = detect([{"instruction": "add", "input": "2+2", "output": "4"}])
    assert r.dataset_shape == Shape.ALPACA


def test_mixed_invalid_reported_with_reasons():
    r = detect([{"prompt": "ok"}, {"foo": "bar"}, {}])
    assert len(r.errors) == 2
    assert r.valid == 1
    assert all(e.reason for e in r.errors)


def test_mixed_valid_shapes_are_all_retained():
    payload = [
        {"prompt": "2+2?", "response": "4"},
        {"prompt": "3+3?", "response": "6"},
        {"prompt": "Explain gravity."},
        {"messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]},
        {"not": "a supported record"},
    ]
    r = detect(payload)

    assert r.dataset_shape == Shape.PROMPT_RESPONSE  # dominant shape
    assert r.valid == 4
    assert r.needs_teacher_generation  # one retained prompt-only row is enough
    assert r.inconsistent == [2, 3]
    assert [record["shape"] for record in r.records] == [
        Shape.PROMPT_RESPONSE.value,
        Shape.PROMPT_RESPONSE.value,
        Shape.PROMPT_ONLY.value,
        Shape.CHAT_MESSAGES.value,
    ]
    assert [record["data"] for record in r.records] == payload[:4]
    assert [error.index for error in r.errors] == [4]


def test_wrapped_in_data_key():
    r = detect({"data": [{"prompt": "hi"}]})
    assert r.dataset_shape == Shape.PROMPT_ONLY


def test_empty_top_level_is_invalid():
    r = detect([])
    assert r.dataset_shape == Shape.INVALID
    assert r.valid == 0


def test_messages_missing_assistant_turn_is_invalid():
    r = detect([{"messages": [{"role": "user", "content": "hi"}]}])
    assert r.valid == 0
    assert "user" in r.errors[0].reason or "assistant" in r.errors[0].reason


def test_heuristic_fallback():
    r = detect([{"question": "2+2?", "context": "Math", "response": "4"}])
    assert r.dataset_shape == Shape.PROMPT_RESPONSE
    assert r.valid == 1
    assert r.records[0]["data"]["prompt"] == "Context:\nMath\n\nQuestion:\n2+2?"
    assert r.records[0]["data"]["response"] == "4"


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")

