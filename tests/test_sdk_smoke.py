import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.sdk import Distiller
from app.chat_logger import ChatLog

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_add_json_ingests_the_real_example_file():
    with tempfile.TemporaryDirectory() as d:
        distiller = Distiller(teacher="test-teacher", student="test/student-3b", work_dir=d)
        distiller.add_json(str(EXAMPLES_DIR / "paired_chat.json"))
        assert len(distiller._records) == 6  # matches the shipped example file


def test_add_json_rejects_a_file_with_no_valid_records():
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "bad.json"
        bad.write_text('[{"nonsense": "field"}]')
        distiller = Distiller(teacher="test-teacher", student="test/student-3b", work_dir=d)
        try:
            distiller.add_json(str(bad))
            assert False, "should have raised"
        except ValueError as e:
            assert "no valid records" in str(e)


def test_add_chat_sessions_pulls_in_logged_conversations():
    with tempfile.TemporaryDirectory() as d:
        distiller = Distiller(teacher="test-teacher", student="test/student-3b", task="support", work_dir=d)
        db = str(Path(distiller.work_dir) / "chat_log.db")
        log = ChatLog(db)
        log.log_turn("s1", "user", "Do you offer a student discount?")
        log.log_turn("s1", "assistant", "Yes, 50% off with a valid .edu email.", source="teacher")

        distiller.add_chat_sessions()
        assert len(distiller._records) == 1
        assert distiller._records[0]["shape"] == "chat_messages"


def test_add_json_then_add_chat_sessions_combine():
    with tempfile.TemporaryDirectory() as d:
        distiller = Distiller(teacher="test-teacher", student="test/student-3b", work_dir=d)
        distiller.add_json(str(EXAMPLES_DIR / "paired_chat.json"))
        db = str(Path(distiller.work_dir) / "chat_log.db")
        log = ChatLog(db)
        log.log_turn("extra", "user", "hi")
        log.log_turn("extra", "assistant", "hello!", source="student")
        distiller.add_chat_sessions()
        assert len(distiller._records) == 7  # 6 from JSON + 1 from chat


def test_as_router_calibrates_against_ingested_prompts():
    with tempfile.TemporaryDirectory() as d:
        distiller = Distiller(teacher="test-teacher", student="test/student-3b", work_dir=d)
        distiller.add_json(str(EXAMPLES_DIR / "paired_chat.json"))
        router = distiller.as_router(similarity_threshold=0.12)
        assert router.similarity_threshold == 0.12
        # 6 records, but one is multi-turn with 2 user messages -> 7 user-turn strings
        assert router.corpus_size == 7
        decision = router.pre_generation_route("How do I reset my password?")
        assert decision.route == "student"  # close to a real training prompt


def test_train_without_data_raises_a_clear_error():
    with tempfile.TemporaryDirectory() as d:
        distiller = Distiller(teacher="test-teacher", student="test/student-3b", work_dir=d)
        try:
            distiller.train()
            assert False, "should have raised"
        except ValueError as e:
            assert "no training data" in str(e)


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")

