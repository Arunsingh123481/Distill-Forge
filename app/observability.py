"""
observability.py — Structured logging with request and run context.

Provides a configured logger that attaches request_id and run_id to every
log record, and redacts known secret patterns from output.
"""
from __future__ import annotations

import logging
import re
import sys
import uuid
from contextvars import ContextVar
from typing import Optional

# Context variables for tracing
request_id_var: ContextVar[str] = ContextVar("request_id", default="")
run_id_var: ContextVar[str] = ContextVar("run_id", default="")

# Patterns to redact from log output
_SECRET_PATTERNS = [
    re.compile(r"(sk-[A-Za-z0-9_-]{16,})"),
    re.compile(r"(AKIA[0-9A-Z]{16})"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE),
    re.compile(r"(api[_-]?key[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9_-]{8,}", re.IGNORECASE),
    re.compile(r"(-----BEGIN [A-Z ]*PRIVATE KEY-----).+?(-----END [A-Z ]*PRIVATE KEY-----)", re.DOTALL),
]


def _redact(message: str) -> str:
    """Replace secret-like patterns with [REDACTED]."""
    result = message
    for pattern in _SECRET_PATTERNS:
        result = pattern.sub(lambda m: m.group(0)[:4] + "[REDACTED]", result)
    return result


class RedactingFormatter(logging.Formatter):
    """Formatter that attaches context IDs and redacts secrets."""

    def format(self, record: logging.LogRecord) -> str:
        record.request_id = request_id_var.get("")
        record.run_id = run_id_var.get("")
        formatted = super().format(record)
        return _redact(formatted)


def generate_request_id() -> str:
    return str(uuid.uuid4())[:8]


def setup_logging(*, level: str = "INFO", json_format: bool = False) -> logging.Logger:
    """Configure the application-wide logger.

    Returns the root 'distill_forge' logger.  All app modules should use
    ``logging.getLogger('distill_forge.module_name')`` so they inherit
    this configuration automatically.
    """
    logger = logging.getLogger("distill_forge")
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    handler = logging.StreamHandler(sys.stderr)

    if json_format:
        fmt = (
            '{"time":"%(asctime)s","level":"%(levelname)s",'
            '"module":"%(name)s","request_id":"%(request_id)s",'
            '"run_id":"%(run_id)s","message":"%(message)s"}'
        )
    else:
        fmt = "%(asctime)s %(levelname)-8s [%(request_id)s/%(run_id)s] %(name)s: %(message)s"

    handler.setFormatter(RedactingFormatter(fmt, datefmt="%Y-%m-%dT%H:%M:%S"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a child logger under the distill_forge namespace."""
    return logging.getLogger(f"distill_forge.{name}")
