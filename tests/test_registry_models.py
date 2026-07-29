"""Tests for model registry CRUD service."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.registry.models import (
    register_model,
    get_model,
    list_models,
    update_model_status,
    delete_model,
    add_model_revision,
    search_models,
    registry_summary,
)


def test_register_model():
    rec = register_model(
        name="Test Qwen 0.5B",
        provider="huggingface",
        model_id="Qwen/Qwen2.5-0.5B",
        model_type="student",
        params_billion=0.5,
        description="Small student model for testing",
        tags=["qwen", "small", "test"],
    )
    assert rec.id.startswith("mdl_")
    assert rec.name == "Test Qwen 0.5B"
    assert rec.status == "registered"
    assert rec.params_billion == 0.5


def test_get_model():
    rec = register_model(
        name="GPT-4o Teacher",
        provider="openai_api",
        model_id="gpt-4o",
        model_type="teacher",
    )
    fetched = get_model(rec.id)
    assert fetched is not None
    assert fetched.model_id == "gpt-4o"
    assert fetched.provider == "openai_api"


def test_list_models_with_filters():
    register_model(name="Student A", provider="huggingface", model_id="a", model_type="student")
    register_model(name="Teacher B", provider="openai_api", model_id="b", model_type="teacher")

    students = list_models(model_type="student")
    teachers = list_models(model_type="teacher")
    assert any(m.model_id == "a" for m in students)
    assert any(m.model_id == "b" for m in teachers)


def test_update_status():
    rec = register_model(name="Update Test", provider="ollama", model_id="llama3")
    assert rec.status == "registered"

    updated = update_model_status(rec.id, "validated")
    assert updated is not None
    assert updated.status == "validated"
    assert updated.validated_at is not None


def test_add_revision():
    rec = register_model(name="Rev Model", provider="huggingface", model_id="rev-1")
    rev = add_model_revision(rec.id, "/tmp/ckpt-100", metrics={"eval_loss": 0.45})
    assert rev is not None
    assert rev["model_id"] == rec.id
    assert rec.latest_revision == rev["id"]


def test_search_models():
    register_model(name="Specialized Support Model", provider="huggingface", model_id="support-v1", tags=["support"])
    results = search_models("support")
    assert len(results) >= 1
    assert any(r.model_id == "support-v1" for r in results)


def test_delete_model():
    rec = register_model(name="To Delete", provider="custom", model_id="delete-me")
    assert get_model(rec.id) is not None
    deleted = delete_model(rec.id)
    assert deleted is True
    assert get_model(rec.id) is None


def test_registry_summary():
    summary = registry_summary()
    assert "total" in summary
    assert "by_type" in summary
    assert "by_status" in summary


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
