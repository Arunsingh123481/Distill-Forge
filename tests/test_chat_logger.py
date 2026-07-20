import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chat_logger import ChatLog, export_all_sessions_as_records
from app.schema_detect import Shape, detect
from app.data_pipeline import build_dataset


def test_log_turn_and_get_session_preserves_order():
    with tempfile.TemporaryDirectory() as d:
        log = ChatLog(str(Path(d) / "chat.db"))
        log.log_turn("s1", "user", "How do I reset my password?")
        log.log_turn("s1", "assistant", "Click 'Forgot password' on the login page.", source="teacher")
        msgs = log.get_session("s1")
        assert msgs == [
            {"role": "user", "content": "How do I reset my password?"},
            {"role": "assistant", "content": "Click 'Forgot password' on the login page."},
        ]


def test_sessions_are_isolated():
    with tempfile.TemporaryDirectory() as d:
        log = ChatLog(str(Path(d) / "chat.db"))
        log.log_turn("s1", "user", "hi")
        log.log_turn("s2", "user", "hello")
        assert len(log.get_session("s1")) == 1
        assert len(log.get_session("s2")) == 1
        assert set(log.all_session_ids()) == {"s1", "s2"}


def test_sqlite_file_handle_is_released_after_each_operation():
    """Renaming is denied on Windows while any SQLite handle remains open."""
    with tempfile.TemporaryDirectory() as d:
        db_path = Path(d) / "chat.db"
        log = ChatLog(str(db_path))
        log.log_turn("s1", "user", "hello")
        assert log.get_session("s1")

        moved_path = Path(d) / "chat-moved.db"
        db_path.replace(moved_path)
        assert moved_path.exists()


def test_short_or_unanswered_sessions_excluded_from_export():
    with tempfile.TemporaryDirectory() as d:
        db = str(Path(d) / "chat.db")
        log = ChatLog(db)
        log.log_turn("too_short", "user", "hi")  # only 1 turn, no answer yet
        log.log_turn("complete", "user", "How do I export my data?")
        log.log_turn("complete", "assistant", "Settings > Export > CSV.", source="student")
        records = export_all_sessions_as_records(db)
        assert len(records) == 1
        assert records[0]["data"]["messages"][0]["content"] == "How do I export my data?"


def test_exported_chat_records_pass_the_real_schema_detector():
    """The point of storing chats in canonical `messages` shape: they need
    zero special-casing to flow through the exact same detect()/build_dataset()
    a JSON upload goes through."""
    with tempfile.TemporaryDirectory() as d:
        db = str(Path(d) / "chat.db")
        log = ChatLog(db)
        log.log_turn("s1", "user", "Can I get a refund?")
        log.log_turn("s1", "assistant", "Yes, within 30 days of purchase.", source="teacher")
        log.log_turn("s2", "user", "Is there a mobile app?")
        log.log_turn("s2", "assistant", "Yes, for iOS and Android.", source="student")

        records = export_all_sessions_as_records(db)
        payload = [r["data"] for r in records]  # what an upload's JSON body would look like

        report = detect(payload)
        assert report.dataset_shape == Shape.CHAT_MESSAGES
        assert report.valid == 2
        assert report.errors == []

        train, val, stats = build_dataset(report.records, val_ratio=0.0)
        assert stats.input_records == 2
        assert len(train) == 2


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")

