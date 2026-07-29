"""Tests for the observability module (structured logging, redaction)."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.observability import (
    _redact,
    setup_logging,
    get_logger,
    generate_request_id,
    request_id_var,
    run_id_var,
)


def test_redact_api_keys():
    msg = "Using key sk-abc123def456ghi789jklmnop for inference"
    result = _redact(msg)
    assert "abc123def456ghi789jklmnop" not in result
    assert "[REDACTED]" in result


def test_redact_aws_keys():
    msg = "AWS key AKIAIOSFODNN7EXAMPLE found"
    result = _redact(msg)
    assert "IOSFODNN7EXAMPLE" not in result
    assert "[REDACTED]" in result


def test_redact_bearer_tokens():
    msg = "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.abc123"
    result = _redact(msg)
    assert "eyJhbGciOiJIUzI1NiJ9" not in result
    assert "[REDACTED]" in result


def test_no_false_positives():
    msg = "Training loss decreased from 2.34 to 1.56"
    result = _redact(msg)
    assert result == msg  # Should not redact normal text


def test_generate_request_id():
    rid = generate_request_id()
    assert len(rid) == 8
    rid2 = generate_request_id()
    assert rid != rid2  # Should be unique


def test_setup_logging():
    logger = setup_logging(level="DEBUG")
    assert logger.name == "distill_forge"
    assert logger.level == logging.DEBUG


def test_get_child_logger():
    setup_logging()
    child = get_logger("test_module")
    assert child.name == "distill_forge.test_module"


def test_context_vars():
    token1 = request_id_var.set("req-123")
    token2 = run_id_var.set("run-456")
    try:
        assert request_id_var.get() == "req-123"
        assert run_id_var.get() == "run-456"
    finally:
        request_id_var.reset(token1)
        run_id_var.reset(token2)


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
