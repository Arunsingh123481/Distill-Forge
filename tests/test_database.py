"""Tests for the database layer (SQLAlchemy models, session management)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import AppConfig, DatabaseConfig
from app.db.database import init_db, create_tables, get_session
from app.db.models import (
    Base,
    User,
    RegisteredModel,
    Dataset,
    DatasetVersion,
    TrainingRun,
    EvaluationRun,
    ExportArtifact,
    AuditEvent,
)


def _setup_test_db():
    """Create a temporary in-memory database for testing."""
    config = AppConfig(database=DatabaseConfig(url="sqlite:///:memory:"))
    init_db(config)
    create_tables()


def test_create_tables():
    _setup_test_db()
    # If we got here without error, tables were created successfully
    with get_session() as session:
        # Verify we can query empty tables
        users = session.query(User).all()
        assert users == []


def test_create_user():
    _setup_test_db()
    with get_session() as session:
        user = User(username="testuser", email="test@example.com", role="admin")
        session.add(user)
        session.flush()
        assert user.id is not None
        assert user.username == "testuser"
        assert user.created_at is not None


def test_create_registered_model():
    _setup_test_db()
    with get_session() as session:
        model = RegisteredModel(
            display_name="Qwen 2.5 0.5B",
            provider="huggingface",
            model_id="Qwen/Qwen2.5-0.5B",
            model_family="qwen",
            parameter_count=0.5,
            context_length=32768,
            precision="bf16",
        )
        session.add(model)
        session.flush()
        assert model.id is not None
        assert model.display_name == "Qwen 2.5 0.5B"


def test_create_dataset_with_version():
    _setup_test_db()
    with get_session() as session:
        dataset = Dataset(
            name="customer_support_v1",
            source_type="json",
            description="Customer support training data",
        )
        session.add(dataset)
        session.flush()

        version = DatasetVersion(
            dataset_id=dataset.id,
            version_number=1,
            file_path="./runs/datasets/customer_support_v1/v1.jsonl",
            record_count=1000,
        )
        session.add(version)
        session.flush()
        assert version.id is not None
        assert version.dataset_id == dataset.id


def test_create_training_run():
    _setup_test_db()
    with get_session() as session:
        run = TrainingRun(
            status="queued",
            method="sft",
            current_step=0,
            total_steps=1000,
        )
        session.add(run)
        session.flush()
        assert run.id is not None
        assert run.status == "queued"


def test_training_run_status_update():
    _setup_test_db()
    with get_session() as session:
        run = TrainingRun(status="queued", method="sft")
        session.add(run)
        session.flush()
        run_id = run.id

    with get_session() as session:
        run = session.query(TrainingRun).filter_by(id=run_id).first()
        run.status = "training"
        run.current_step = 50
        run.current_loss = 1.234
        session.flush()

    with get_session() as session:
        run = session.query(TrainingRun).filter_by(id=run_id).first()
        assert run.status == "training"
        assert run.current_step == 50
        assert run.current_loss == 1.234


def test_audit_event_creation():
    _setup_test_db()
    with get_session() as session:
        event = AuditEvent(
            action="model.registered",
            resource_type="registered_models",
            resource_id="test-model-id",
            details_json='{"model": "Qwen2.5"}',
        )
        session.add(event)
        session.flush()
        assert event.id is not None
        assert event.created_at is not None


def test_foreign_key_relationships():
    _setup_test_db()
    with get_session() as session:
        # Create model and training run linked to it
        model = RegisteredModel(
            display_name="Test Model",
            provider="huggingface",
            model_id="test/model",
        )
        session.add(model)
        session.flush()

        run = TrainingRun(
            status="queued",
            student_model_id=model.id,
            method="sft",
        )
        session.add(run)
        session.flush()
        assert run.student_model_id == model.id


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
