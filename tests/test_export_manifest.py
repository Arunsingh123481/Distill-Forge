import json
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.export_gguf import (
    ExportArtifacts,
    export,
    package_adapter,
    sha256_file,
    to_merged_safetensors,
    write_checksums,
    write_manifest,
)


def test_manifest_written_and_readable():
    with tempfile.TemporaryDirectory() as d:
        path = write_manifest(
            d, base_model="Qwen/Qwen2.5-3B-Instruct", teacher_label="claude-sonnet-4-6",
            task="customer_support", formats=["gguf:Q4_K_M"],
        )
        assert path.exists()
        data = json.loads(path.read_text())
        assert data["task"] == "customer_support"
        assert data["base_student_model"] == "Qwen/Qwen2.5-3B-Instruct"
        assert "claude-sonnet-4-6" in data["check_before_you_redistribute"]
        assert "LoRA adapter" in data["ownership"]
        assert "base student model" in data["ownership"]


def test_manifest_creates_out_dir_if_missing():
    with tempfile.TemporaryDirectory() as d:
        nested = str(Path(d) / "a" / "b" / "c")
        path = write_manifest(nested, base_model="x", teacher_label="y", task="z", formats=[])
        assert path.exists()


def test_adapter_is_packaged_as_a_downloadable_zip():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        adapter = root / "adapter"
        (adapter / "metadata").mkdir(parents=True)
        (adapter / "adapter_config.json").write_text('{"r": 16}')
        (adapter / "adapter_model.safetensors").write_bytes(b"weights")
        (adapter / "metadata" / "notes.txt").write_text("test")
        (adapter / "checkpoint-1").mkdir()
        (adapter / "checkpoint-1" / "old-adapter.safetensors").write_bytes(b"old")
        (adapter / "training_args.bin").write_bytes(b"pickle-not-needed-for-inference")

        archive = package_adapter(str(adapter), str(root / "export"))

        assert archive.is_file()
        assert archive.name == "student-adapter.zip"
        with zipfile.ZipFile(archive) as bundle:
            assert set(bundle.namelist()) == {
                "adapter_config.json",
                "adapter_model.safetensors",
                "metadata/notes.txt",
            }
            assert bundle.read("adapter_model.safetensors") == b"weights"


def test_merged_safetensors_are_copied_and_returned_as_a_zip():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        merged = root / "merged"
        (merged / "tokenizer").mkdir(parents=True)
        (merged / "model.safetensors").write_bytes(b"merged-weights")
        (merged / "config.json").write_text('{"model_type": "test"}')
        (merged / "tokenizer" / "vocab.json").write_text("{}")

        staging = root / "export" / "safetensors"
        archive = to_merged_safetensors(str(merged), str(staging))

        assert archive.is_file()
        assert archive.name == "student-safetensors.zip"
        assert (staging / "model.safetensors").is_file()
        with zipfile.ZipFile(archive) as bundle:
            assert set(bundle.namelist()) == {
                "config.json",
                "model.safetensors",
                "tokenizer/vocab.json",
            }


def test_artifact_bundle_mapping_manifest_and_checksums_are_stable():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        adapter = root / "student-adapter.zip"
        merged = root / "student-safetensors.zip"
        adapter.write_bytes(b"adapter")
        merged.write_bytes(b"merged")

        artifacts = ExportArtifacts({"adapter": adapter, "safetensors": merged})
        assert list(artifacts) == [adapter, merged]
        assert artifacts.as_mapping() == {
            "adapter": adapter,
            "safetensors": merged,
        }
        assert artifacts.as_job_artifacts()["adapter"] == str(adapter)

        manifest = write_manifest(
            str(root),
            base_model="student/base",
            teacher_label="teacher",
            task="test",
            formats=["safetensors"],
            artifacts=artifacts.as_mapping(),
        )
        manifest_data = json.loads(manifest.read_text())
        assert manifest_data["artifacts"]["adapter"]["sha256"] == sha256_file(adapter)
        assert manifest_data["artifacts"]["safetensors"]["size_bytes"] == len(b"merged")

        checksums = write_checksums(
            str(root),
            {**artifacts.as_mapping(), "manifest": manifest},
        )
        assert checksums.name == "checksums.sha256"
        checksum_text = checksums.read_text()
        assert f"{sha256_file(adapter)}  {adapter.name}" in checksum_text
        assert f"{sha256_file(manifest)}  {manifest.name}" in checksum_text


def test_adapter_only_export_returns_regular_downloadable_files():
    """Exercises export() without importing the optional ML stack."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        adapter = root / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text("{}")
        (adapter / "adapter_model.safetensors").write_bytes(b"weights")

        artifacts = export(
            base_model="student/base",
            adapter_dir=str(adapter),
            work_dir=str(root / "work"),
            out_dir=str(root / "export"),
            formats=["adapter"],
            teacher_label="teacher",
            task="test",
        )

        assert isinstance(artifacts, list)
        assert set(artifacts.as_mapping()) == {"adapter", "manifest", "checksums"}
        assert all(path.is_file() for path in artifacts)
        assert artifacts.as_mapping()["adapter"].name == "student-adapter.zip"


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")
