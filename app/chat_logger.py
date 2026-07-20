"""
chat_logger.py — turns ordinary chat turns into training data automatically.

The key design decision: every session is stored in exactly the canonical
`messages` shape schema_detect.py / data_pipeline.py already understand
(Shape.CHAT_MESSAGES). "Fine-tune on what we've chatted about" is therefore
not a new code path — it's export_all_sessions_as_records() feeding straight
into the same schema_detect.detect() / data_pipeline.build_dataset() that a
JSON upload goes through. See tests/test_chat_logger.py, which proves this by
passing logged sessions through the real detector.

Pure stdlib (sqlite3), so this runs with zero ML dependencies, same as
schema_detect.py / data_pipeline.py / jobs.py.
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class ChatLog:
    def __init__(self, db_path: str):
        parent = Path(db_path).parent
        if str(parent) != "":
            parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        with self._conn() as c:
            c.execute("""
                CREATE TABLE IF NOT EXISTS turns (
                    session_id TEXT, seq INTEGER, role TEXT, content TEXT,
                    source TEXT, ts REAL
                )
            """)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        """Open a transaction and always close its file handle.

        ``sqlite3.Connection``'s own context manager commits or rolls back,
        but it deliberately does not close the connection.  Closing here is
        important on Windows, where a lingering handle prevents temporary
        databases and run directories from being removed.
        """
        connection = sqlite3.connect(self.db_path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def log_turn(self, session_id: str, role: str, content: str, source: "str | None" = None) -> None:
        """`source` is only meaningful for role='assistant': "student" or
        "teacher", so later you can tell which turns were the cheap model's
        own (already-confident) work vs. escalated hard cases worth
        re-training on more heavily."""
        with self._conn() as c:
            seq = c.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 FROM turns WHERE session_id=?", (session_id,)
            ).fetchone()[0]
            c.execute(
                "INSERT INTO turns VALUES (?,?,?,?,?,?)",
                (session_id, seq, role, content, source, time.time()),
            )

    def get_session(self, session_id: str) -> list:
        with self._conn() as c:
            rows = c.execute(
                "SELECT role, content FROM turns WHERE session_id=? ORDER BY seq", (session_id,)
            ).fetchall()
        return [{"role": r, "content": content} for r, content in rows]

    def all_session_ids(self) -> list:
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT DISTINCT session_id FROM turns").fetchall()]

    def session_count(self) -> int:
        return len(self.all_session_ids())


def export_all_sessions_as_records(db_path: str, min_turns: int = 2) -> list:
    """Returns records already shaped for schema_detect.detect() /
    data_pipeline.build_dataset() — i.e.
    [{"shape": "chat_messages", "data": {"messages": [...]}}, ...].
    Sessions with fewer than `min_turns` messages, or with no assistant turn
    at all (abandoned before anything was answered), are skipped."""
    log = ChatLog(db_path)
    records = []
    for sid in log.all_session_ids():
        messages = log.get_session(sid)
        if len(messages) >= min_turns and any(m["role"] == "assistant" for m in messages):
            records.append({"shape": "chat_messages", "data": {"messages": messages}})
    return records

