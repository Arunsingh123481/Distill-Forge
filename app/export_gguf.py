"""Merge LoRA adapters and package downloadable model artifacts.

GGUF conversion uses a local llama.cpp checkout. Adapter and merged
safetensors outputs are ZIP files so every path returned by export() is a
regular file suitable for FastAPI FileResponse.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping


SUPPORTED_QUANTS = ("F16", "Q8_0", "Q5_K_M", "Q4_K_M", "Q3_K_M")


class ExportArtifacts(list[Path]):
    """Downloadable export files with stable logical keys.

    This remains a list of Path objects for backward compatibility: existing
    callers, including app.main, can iterate it exactly as before. New callers
    should use as_mapping() or as_job_artifacts() instead of deriving a format
    from a filename.

    Stable keys are adapter, safetensors, GGUF quant names such as Q4_K_M,
    manifest, and checksums. Every value is a regular downloadable file;
    directories are never returned.
    """

    def __init__(self, paths_by_format: Mapping[str, "str | Path"]):
        self._paths_by_format = {
            key: Path(path) for key, path in paths_by_format.items()
        }
        super().__init__(self._paths_by_format.values())

    @property
    def paths_by_format(self) -> Mapping[str, Path]:
        return MappingProxyType(self._paths_by_format)

    def as_mapping(self) -> dict[str, Path]:
        return dict(self._paths_by_format)

    def as_job_artifacts(self) -> dict[str, str]:
        """Return the JSON-serializable mapping expected by JobStore."""
        return {key: str(path) for key, path in self._paths_by_format.items()}


def merge_adapter(base_model: str, adapter_dir: str, merged_out_dir: str) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=False,
    )
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.config.use_cache = True
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)

    Path(merged_out_dir).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_out_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_out_dir)
    return merged_out_dir


def _find_quantize_bin(llama_cpp_dir: Path) -> Path:
    candidates = [
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "llama-quantize.exe",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-quantize.exe",
        llama_cpp_dir / "llama-quantize",
        llama_cpp_dir / "llama-quantize.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"couldn't find llama-quantize in {[str(c) for c in candidates]} - "
        "build llama.cpp first with CMake"
    )


def to_gguf(
    merged_dir: str,
    out_dir: str,
    quants: list[str],
    llama_cpp_dir: str,
    model_name: str = "student",
) -> list[Path]:
    """Convert merged Hugging Face weights to one or more GGUF files."""
    for quant in quants:
        if quant not in SUPPORTED_QUANTS:
            raise ValueError(
                f"unsupported quant '{quant}', choose from {SUPPORTED_QUANTS}"
            )

    llama_cpp_path = Path(llama_cpp_dir)
    convert_script = llama_cpp_path / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        raise FileNotFoundError(
            f"expected {convert_script} - is LLAMA_CPP_DIR set correctly?"
        )
    quantize_bin = _find_quantize_bin(llama_cpp_path)

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    f16_path = output_dir / f"{model_name}-F16.gguf"

    subprocess.run(
        [
            sys.executable,
            str(convert_script),
            merged_dir,
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    outputs = [f16_path] if "F16" in quants else []
    for quant in quants:
        if quant == "F16":
            continue
        quant_path = output_dir / f"{model_name}-{quant}.gguf"
        subprocess.run(
            [str(quantize_bin), str(f16_path), str(quant_path), quant],
            check=True,
        )
        outputs.append(quant_path)

    if "F16" not in quants:
        f16_path.unlink(missing_ok=True)
    return outputs


def _zip_directory(
    source_dir: "str | Path",
    archive_path: "str | Path",
    *,
    exclude_top_level_prefixes: tuple[str, ...] = (),
    exclude_names: tuple[str, ...] = (),
) -> Path:
    """Package a directory as a Zip64-capable downloadable file.

    Model weights are already effectively incompressible, so ZIP_STORED avoids
    wasting substantial CPU. Symlinks are skipped so an unexpected link cannot
    include a file from outside the model directory.
    """
    source = Path(source_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {source}")

    archive = Path(archive_path)
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive_resolved = archive.resolve()
    with zipfile.ZipFile(
        archive,
        mode="w",
        compression=zipfile.ZIP_STORED,
        allowZip64=True,
        strict_timestamps=False,
    ) as bundle:
        for path in sorted(source.rglob("*"), key=lambda item: item.as_posix()):
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(source)
            if path.name in exclude_names:
                continue
            if relative.parts and any(relative.parts[0].startswith(prefix) for prefix in exclude_top_level_prefixes):
                continue
            if path.resolve() == archive_resolved:
                continue
            bundle.write(path, arcname=relative.as_posix())
    return archive


def package_adapter(
    adapter_dir: str,
    out_dir: str,
    model_name: str = "student",
) -> Path:
    """Return a ZIP containing the PEFT adapter weights and metadata."""
    return _zip_directory(
        adapter_dir,
        Path(out_dir) / f"{model_name}-adapter.zip",
        exclude_top_level_prefixes=("checkpoint-",),
        exclude_names=("training_args.bin",),
    )


def to_merged_safetensors(
    merged_dir: str,
    out_dir: str,
    model_name: str = "student",
) -> Path:
    """Package merged Hugging Face/safetensors files as a ZIP.

    For compatibility with callers that expect out_dir to contain a copy of
    the merged Hugging Face model, that directory is still populated. The
    return value is the neighboring student-safetensors.zip file.
    """
    source = Path(merged_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"merged model directory does not exist: {source}")

    staging = Path(out_dir)
    staging.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.iterdir(), key=lambda item: item.name):
        if path.is_symlink():
            continue
        destination = staging / path.name
        if path.is_dir():
            shutil.copytree(path, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(path, destination)

    return _zip_directory(
        staging,
        staging.parent / f"{model_name}-safetensors.zip",
    )


def sha256_file(path: "str | Path", chunk_size: int = 1024 * 1024) -> str:
    """Hash an artifact without loading multi-gigabyte weights into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(
    out_dir: str,
    *,
    base_model: str,
    teacher_label: str,
    task: str,
    formats: list[str],
    artifacts: "Mapping[str, str | Path] | None" = None,
) -> Path:
    """Write provenance, redistribution caveats, and artifact checksums."""
    artifact_metadata = {}
    for key, artifact_path in (artifacts or {}).items():
        path = Path(artifact_path)
        if not path.is_file():
            raise ValueError(f"manifest artifact is not a file: {path}")
        artifact_metadata[key] = {
            "filename": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    manifest = {
        "task": task,
        "base_student_model": base_model,
        "teacher_label": teacher_label,
        "formats": formats,
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "artifacts": artifact_metadata,
        "ownership": (
            "These artifacts were produced from the configured data and compute. "
            "Merged safetensors and GGUF exports run without a callback to "
            "Distill Forge or the teacher API. The LoRA adapter still requires "
            "the exact compatible base student model at inference time."
        ),
        "check_before_you_redistribute": (
            f"Whether you may train on and redistribute a model distilled "
            f"from '{teacher_label}' depends on the teacher provider's terms, "
            f"your data rights, and the base model license. Check all three "
            f"before commercial distribution."
        ),
    }
    path = Path(out_dir) / "MANIFEST.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def write_checksums(
    out_dir: str,
    artifacts: "Mapping[str, str | Path] | Iterable[str | Path]",
) -> Path:
    """Write a standard SHA-256 checksum file for downloadable artifacts."""
    values: Iterable[str | Path]
    values = artifacts.values() if isinstance(artifacts, Mapping) else artifacts
    unique: dict[str, Path] = {}
    for value in values:
        path = Path(value)
        if not path.is_file():
            raise ValueError(f"checksum artifact is not a file: {path}")
        unique[str(path.resolve())] = path

    lines = [
        f"{sha256_file(path)}  {path.name}"
        for path in sorted(unique.values(), key=lambda item: item.name.casefold())
    ]
    # Lower-case filename keeps the stable ``checksums`` key even for the
    # legacy main.py path-based fallback (Path.stem), while the keyed bundle
    # exposes the same spelling directly.
    checksum_path = Path(out_dir) / "checksums.sha256"
    checksum_path.parent.mkdir(parents=True, exist_ok=True)
    checksum_path.write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8",
    )
    return checksum_path


def export(
    base_model: str,
    adapter_dir: str,
    work_dir: str,
    out_dir: str,
    formats: list[str],
    llama_cpp_dir: "str | None" = None,
    teacher_label: str = "unspecified",
    task: str = "default",
) -> ExportArtifacts:
    """Create artifacts and return a list-compatible, keyed bundle.

    Existing code may iterate the result as Path objects. Code persisting job
    artifacts should prefer result.as_job_artifacts() for stable keys.
    """
    unsupported = [
        item for item in formats
        if item not in {"adapter", "safetensors"} and not item.startswith("gguf:")
    ]
    if unsupported:
        raise ValueError(f"unsupported export formats: {unsupported}")

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths_by_format: dict[str, Path] = {
        "adapter": package_adapter(adapter_dir, str(output_dir)),
    }

    gguf_quants = list(dict.fromkeys(
        item.split(":", 1)[1] for item in formats if item.startswith("gguf:")
    ))
    needs_merged_model = bool(gguf_quants or "safetensors" in formats)
    merged_dir = None
    if needs_merged_model:
        merged_dir = merge_adapter(
            base_model,
            adapter_dir,
            str(Path(work_dir) / "merged"),
        )

    if gguf_quants:
        if not llama_cpp_dir:
            raise ValueError(
                "llama_cpp_dir (or LLAMA_CPP_DIR) is required for GGUF export"
            )
        assert merged_dir is not None
        for path in to_gguf(
            merged_dir,
            out_dir,
            gguf_quants,
            llama_cpp_dir,
        ):
            quant = path.stem.rsplit("-", 1)[-1]
            paths_by_format[quant] = path

    if "safetensors" in formats:
        assert merged_dir is not None
        paths_by_format["safetensors"] = to_merged_safetensors(
            merged_dir,
            str(output_dir / "safetensors"),
        )

    paths_by_format["manifest"] = write_manifest(
        out_dir,
        base_model=base_model,
        teacher_label=teacher_label,
        task=task,
        formats=formats,
        artifacts=paths_by_format,
    )
    paths_by_format["checksums"] = write_checksums(out_dir, paths_by_format)
    return ExportArtifacts(paths_by_format)
