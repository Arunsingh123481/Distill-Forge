from __future__ import annotations

import hashlib
import inspect
import json
import os
import shutil
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .catalog import MODEL_CATALOG, model_is_cached, training_capabilities
from .recipes import recommend_recipe
from .store import JsonStore, utc_now

TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


class JobManager:
    def __init__(self, store: JsonStore) -> None:
        self.store = store
        worker_count = max(1, min(int(os.environ.get("DF_JOB_WORKERS", "1")), 2))
        self._executor = ThreadPoolExecutor(
            max_workers=worker_count, thread_name_prefix="distill-forge"
        )
        self._cancel_events: dict[str, threading.Event] = {}
        self._manager_lock = threading.RLock()

    def create(
        self,
        *,
        dataset: dict[str, Any],
        model_id: str,
        execution_mode: str,
        name: str | None,
        overrides: dict[str, Any],
        rights_confirmed: bool,
    ) -> dict[str, Any]:
        recommendation = recommend_recipe(
            dataset=dataset,
            goal=str(overrides.get("goal") or "Build a helpful instruction-following assistant"),
            requested_model=model_id,
            execution_mode=execution_mode,
            epochs=_as_float(overrides.get("epochs")),
            rank=_as_int(overrides.get("rank")),
            max_seq_length=_as_int(overrides.get("max_seq_length")),
            local_files_only=bool(overrides.get("local_files_only", True)),
        )
        recipe = {**recommendation["recipe"], **_allowed_recipe_overrides(overrides)}
        recipe["model_id"] = model_id
        recipe["execution_mode"] = execution_mode
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        timestamp = utc_now()
        stage_names = (
            ["dataset", "preflight", "plan"]
            if execution_mode == "validate"
            else ["dataset", "preflight", "load_model", "train", "save_adapter", "package"]
        )
        job = {
            "id": job_id,
            "name": (name or f"{dataset['name']} · {execution_mode.title()}")[:120],
            "dataset_id": dataset["id"],
            "dataset_name": dataset["name"],
            "model_id": model_id,
            "execution_mode": execution_mode,
            "rights_confirmed": rights_confirmed,
            "status": "queued",
            "stage": "queued",
            "progress": 0,
            "recipe": recipe,
            "stages": [
                {
                    "name": stage,
                    "status": "pending",
                    "started_at": None,
                    "completed_at": None,
                    "message": None,
                }
                for stage in stage_names
            ],
            "created_at": timestamp,
            "started_at": None,
            "completed_at": None,
            "updated_at": timestamp,
            "cancel_requested": False,
            "error": None,
            "result": None,
            "artifacts": [],
            "warnings": recommendation["warnings"],
        }

        def mutate(state: dict[str, Any]) -> dict[str, Any]:
            state["jobs"][job_id] = job
            return job

        stored = self.store.update(mutate)
        self.store.add_event(
            "job.queued",
            f"{execution_mode.title()} job “{job['name']}” was queued.",
            entity_id=job_id,
            details={"dataset_id": dataset["id"], "mode": execution_mode},
        )
        cancel_event = threading.Event()
        with self._manager_lock:
            self._cancel_events[job_id] = cancel_event
        self._executor.submit(self._run, job_id, cancel_event)
        return stored

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._manager_lock:
            cancel_event = self._cancel_events.get(job_id)
            if cancel_event:
                cancel_event.set()

        timestamp = utc_now()

        def mutate(state: dict[str, Any]) -> dict[str, Any] | None:
            job = state["jobs"].get(job_id)
            if not job:
                return None
            if job["status"] in TERMINAL_STATUSES:
                return job
            job["cancel_requested"] = True
            job["status"] = "cancelling"
            job["updated_at"] = timestamp
            return job

        job = self.store.update(mutate)
        if job and job["status"] == "cancelling":
            self.store.add_event(
                "job.cancel_requested",
                "Cancellation was requested. The current operation may need to finish first.",
                entity_id=job_id,
            )
        return job

    def _run(self, job_id: str, cancel_event: threading.Event) -> None:
        try:
            job = self._get_job(job_id)
            if not job:
                return
            self._start(job_id)
            if job["execution_mode"] == "validate":
                self._run_validation(job_id, cancel_event)
            else:
                self._run_training(job_id, cancel_event)
        except JobCancelled:
            self._finish_cancelled(job_id)
        except Exception as exc:
            self._finish_failed(job_id, exc)
        finally:
            with self._manager_lock:
                self._cancel_events.pop(job_id, None)

    def _run_validation(self, job_id: str, cancel_event: threading.Event) -> None:
        job = self._require_job(job_id)
        self._enter_stage(job_id, "dataset", 15, "Reading normalized records.")
        records = self.store.load_records(job["dataset_id"])
        self._check_cancel(cancel_event)
        if not records:
            raise RuntimeError("The normalized dataset contains no records.")
        self._complete_stage(job_id, "dataset", f"{len(records):,} records are readable.")

        self._enter_stage(job_id, "preflight", 45, "Checking the local execution environment.")
        supported = any(model["id"] == job["model_id"] for model in MODEL_CATALOG)
        if not supported:
            raise RuntimeError("The selected model is not supported by this build.")
        capabilities = training_capabilities()
        cached = model_is_cached(job["model_id"])
        self._complete_stage(
            job_id,
            "preflight",
            "Plan checks completed. No model weights were loaded.",
        )
        self._check_cancel(cancel_event)

        self._enter_stage(job_id, "plan", 75, "Building an execution plan.")
        plan = {
            "records": len(records),
            "model_id": job["model_id"],
            "recipe": job["recipe"],
            "training_dependencies_ready": capabilities["lora_training"],
            "model_cached": cached,
            "next_action": (
                "A train-mode job can run locally."
                if capabilities["lora_training"] and cached and len(records) >= 2
                else "Resolve the preflight warnings before starting train mode."
            ),
        }
        self._complete_stage(job_id, "plan", "Validation-only plan is ready.")
        self._finish_completed(
            job_id,
            result={
                "mode": "validation_only",
                "trained": False,
                "message": "Validation completed. No training was performed and no weights changed.",
                "plan": plan,
            },
            artifacts=[],
        )

    def _run_training(self, job_id: str, cancel_event: threading.Event) -> None:
        job = self._require_job(job_id)
        self._enter_stage(job_id, "dataset", 5, "Reading normalized records.")
        records = self.store.load_records(job["dataset_id"])
        if len(records) < 2:
            raise RuntimeError("Real training requires at least two valid records.")
        self._complete_stage(job_id, "dataset", f"Loaded {len(records):,} records.")
        self._check_cancel(cancel_event)

        self._enter_stage(job_id, "preflight", 12, "Checking dependencies and cached model files.")
        capabilities = training_capabilities()
        if not capabilities["lora_training"]:
            missing = [
                package
                for package, ready in capabilities["dependencies"].items()
                if not ready
            ]
            raise RuntimeError(
                "Real LoRA training is unavailable. Missing packages: "
                + ", ".join(missing)
                + "."
            )
        local_files_only = bool(job["recipe"].get("local_files_only", True))
        if local_files_only and not model_is_cached(job["model_id"]):
            raise RuntimeError(
                "The base model is not cached locally. Disable offline mode only if "
                "this job may download model files."
            )
        self._complete_stage(job_id, "preflight", "Training preflight passed.")
        self._check_cancel(cancel_event)
        artifacts, metrics = self._train_lora(job_id, job, records, cancel_event)
        self._finish_completed(
            job_id,
            result={
                "mode": "train",
                "trained": True,
                "message": "LoRA training completed and the adapter was packaged.",
                "metrics": metrics,
            },
            artifacts=artifacts,
        )

    def _train_lora(
        self,
        job_id: str,
        job: dict[str, Any],
        records: list[dict[str, Any]],
        cancel_event: threading.Event,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        import torch
        from peft import LoraConfig, get_peft_model
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainerCallback,
            TrainingArguments,
        )

        recipe = job["recipe"]
        max_length = int(recipe.get("max_seq_length", 512))
        local_files_only = bool(recipe.get("local_files_only", True))
        source_label = "local cache" if local_files_only else "Hugging Face or local cache"
        self._enter_stage(
            job_id,
            "load_model",
            20,
            f"Loading tokenizer and base model from {source_label}.",
        )
        tokenizer = AutoTokenizer.from_pretrained(
            job["model_id"],
            local_files_only=local_files_only,
            trust_remote_code=False,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            job["model_id"],
            local_files_only=local_files_only,
            trust_remote_code=False,
            torch_dtype=torch.float32,
        )
        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=int(recipe.get("rank", 8)),
            lora_alpha=int(recipe.get("alpha", 16)),
            lora_dropout=float(recipe.get("dropout", 0.05)),
            bias="none",
            target_modules="all-linear",
        )
        model = get_peft_model(model, lora_config)
        self._complete_stage(job_id, "load_model", "Base model and LoRA layers loaded.")
        self._check_cancel(cancel_event)

        class TokenizedDataset(Dataset):
            def __init__(self, rows: list[dict[str, Any]]) -> None:
                self.examples: list[dict[str, torch.Tensor]] = []
                for row in rows:
                    messages = row.get("messages") or [
                        {"role": "user", "content": row["prompt"]},
                        {"role": "assistant", "content": row["response"]},
                    ]
                    try:
                        full_text = tokenizer.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=False
                        )
                        prompt_text = tokenizer.apply_chat_template(
                            messages[:-1], tokenize=False, add_generation_prompt=True
                        )
                    except (ValueError, TypeError, AttributeError):
                        prompt_text = f"User: {row['prompt']}\nAssistant:"
                        full_text = f"{prompt_text} {row['response']}"
                    full = tokenizer(
                        full_text,
                        truncation=True,
                        max_length=max_length,
                        add_special_tokens=True,
                    )
                    prompt_ids = tokenizer(
                        prompt_text,
                        truncation=True,
                        max_length=max_length,
                        add_special_tokens=True,
                    )["input_ids"]
                    labels = list(full["input_ids"])
                    prompt_length = min(len(prompt_ids), len(labels) - 1)
                    labels[:prompt_length] = [-100] * prompt_length
                    self.examples.append(
                        {
                            "input_ids": torch.tensor(full["input_ids"], dtype=torch.long),
                            "attention_mask": torch.tensor(
                                full["attention_mask"], dtype=torch.long
                            ),
                            "labels": torch.tensor(labels, dtype=torch.long),
                        }
                    )

            def __len__(self) -> int:
                return len(self.examples)

            def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
                return self.examples[index]

        def collate(features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
            longest = max(int(feature["input_ids"].shape[0]) for feature in features)

            def padded(key: str, fill: int) -> torch.Tensor:
                tensors = []
                for feature in features:
                    tensor = feature[key]
                    padding = longest - int(tensor.shape[0])
                    if padding:
                        tensor = torch.nn.functional.pad(tensor, (0, padding), value=fill)
                    tensors.append(tensor)
                return torch.stack(tensors)

            return {
                "input_ids": padded("input_ids", int(tokenizer.pad_token_id)),
                "attention_mask": padded("attention_mask", 0),
                "labels": padded("labels", -100),
            }

        class CancelCallback(TrainerCallback):
            def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
                if cancel_event.is_set():
                    control.should_training_stop = True
                return control

        output_root = self.store.artifacts_dir / job_id
        trainer_output = output_root / "trainer"
        adapter_dir = output_root / "adapter"
        output_root.mkdir(parents=True, exist_ok=True)
        training_kwargs: dict[str, Any] = {
            "output_dir": str(trainer_output),
            "num_train_epochs": float(recipe.get("epochs", 1)),
            "per_device_train_batch_size": int(recipe.get("batch_size", 1)),
            "gradient_accumulation_steps": int(
                recipe.get("gradient_accumulation_steps", 8)
            ),
            "learning_rate": float(recipe.get("learning_rate", 0.0002)),
            "logging_steps": 1,
            "save_strategy": "no",
            "report_to": [],
            "remove_unused_columns": False,
            "dataloader_pin_memory": False,
        }
        arguments_parameters = inspect.signature(TrainingArguments.__init__).parameters
        if "use_cpu" in arguments_parameters:
            training_kwargs["use_cpu"] = not torch.cuda.is_available()
        elif "no_cuda" in arguments_parameters:
            training_kwargs["no_cuda"] = not torch.cuda.is_available()

        training_args = TrainingArguments(**training_kwargs)
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=TokenizedDataset(records),
            data_collator=collate,
            callbacks=[CancelCallback()],
        )
        self._enter_stage(job_id, "train", 38, "Optimizing LoRA adapter weights.")
        train_result = trainer.train()
        if cancel_event.is_set():
            raise JobCancelled()
        self._complete_stage(job_id, "train", "LoRA optimization completed.")

        self._enter_stage(job_id, "save_adapter", 82, "Saving adapter and tokenizer.")
        model.save_pretrained(adapter_dir, safe_serialization=True)
        tokenizer.save_pretrained(adapter_dir)
        self._complete_stage(job_id, "save_adapter", "Adapter files saved.")
        self._check_cancel(cancel_event)

        self._enter_stage(job_id, "package", 92, "Writing manifest and ZIP archive.")
        manifest = {
            "format": "distill-forge-adapter",
            "schema_version": 1,
            "job_id": job_id,
            "created_at": utc_now(),
            "trained": True,
            "base_model": job["model_id"],
            "dataset": {
                "id": job["dataset_id"],
                "name": job["dataset_name"],
                "record_count": len(records),
                "fingerprint": self._dataset_fingerprint(job["dataset_id"]),
            },
            "recipe": recipe,
            "metrics": _json_safe(train_result.metrics),
            "limitations": [
                "This artifact contains LoRA adapter weights, not the base model.",
                "Model quality must be evaluated on data not used for training.",
                "The base model license and dataset rights remain the operator's responsibility.",
            ],
        }
        manifest_path = adapter_dir / "distill-forge-manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        archive_base = output_root / f"{job_id}-adapter"
        archive_path = Path(
            shutil.make_archive(str(archive_base), "zip", root_dir=adapter_dir)
        )
        checksum = _file_sha256(archive_path)
        relative = archive_path.relative_to(self.store.data_dir).as_posix()
        artifact = {
            "name": archive_path.name,
            "kind": "lora_adapter",
            "path": relative,
            "size_bytes": archive_path.stat().st_size,
            "sha256": checksum,
            "download_url": f"/api/jobs/{job_id}/artifacts/{archive_path.name}",
        }
        self._complete_stage(job_id, "package", "Adapter ZIP and manifest are ready.")
        return [artifact], _json_safe(train_result.metrics)

    def _dataset_fingerprint(self, dataset_id: str) -> str | None:
        state = self.store.read()
        dataset = state["datasets"].get(dataset_id)
        return dataset.get("fingerprint") if dataset else None

    def _get_job(self, job_id: str) -> dict[str, Any] | None:
        return self.store.read()["jobs"].get(job_id)

    def _require_job(self, job_id: str) -> dict[str, Any]:
        job = self._get_job(job_id)
        if not job:
            raise RuntimeError("Job no longer exists.")
        return job

    def _start(self, job_id: str) -> None:
        timestamp = utc_now()

        def mutate(state: dict[str, Any]) -> None:
            job = state["jobs"][job_id]
            job.update(
                status="running",
                stage="starting",
                started_at=timestamp,
                updated_at=timestamp,
            )

        self.store.update(mutate)
        self.store.add_event("job.started", "Job execution started.", entity_id=job_id)

    def _enter_stage(self, job_id: str, stage_name: str, progress: int, message: str) -> None:
        timestamp = utc_now()

        def mutate(state: dict[str, Any]) -> None:
            job = state["jobs"][job_id]
            job["stage"] = stage_name
            job["progress"] = progress
            job["updated_at"] = timestamp
            for stage in job["stages"]:
                if stage["name"] == stage_name:
                    stage["status"] = "running"
                    stage["started_at"] = timestamp
                    stage["message"] = message

        self.store.update(mutate)
        self.store.add_event(
            "job.stage",
            message,
            entity_id=job_id,
            details={"stage": stage_name, "progress": progress},
        )

    def _complete_stage(self, job_id: str, stage_name: str, message: str) -> None:
        timestamp = utc_now()

        def mutate(state: dict[str, Any]) -> None:
            job = state["jobs"][job_id]
            job["updated_at"] = timestamp
            for stage in job["stages"]:
                if stage["name"] == stage_name:
                    stage["status"] = "completed"
                    stage["completed_at"] = timestamp
                    stage["message"] = message

        self.store.update(mutate)

    def _finish_completed(
        self,
        job_id: str,
        *,
        result: dict[str, Any],
        artifacts: list[dict[str, Any]],
    ) -> None:
        timestamp = utc_now()

        def mutate(state: dict[str, Any]) -> None:
            job = state["jobs"][job_id]
            job.update(
                status="completed",
                stage="completed",
                progress=100,
                completed_at=timestamp,
                updated_at=timestamp,
                result=result,
                artifacts=artifacts,
                error=None,
            )

        self.store.update(mutate)
        self.store.add_event(
            "job.completed",
            "Job completed successfully.",
            entity_id=job_id,
            details={"trained": bool(result.get("trained")), "mode": result.get("mode")},
        )

    def _finish_cancelled(self, job_id: str) -> None:
        timestamp = utc_now()

        def mutate(state: dict[str, Any]) -> None:
            job = state["jobs"].get(job_id)
            if not job:
                return
            for stage in job["stages"]:
                if stage["status"] == "running":
                    stage["status"] = "cancelled"
                    stage["completed_at"] = timestamp
            job.update(
                status="cancelled",
                stage="cancelled",
                completed_at=timestamp,
                updated_at=timestamp,
                error=None,
            )

        self.store.update(mutate)
        self.store.add_event("job.cancelled", "Job was cancelled.", entity_id=job_id)

    def _finish_failed(self, job_id: str, exc: Exception) -> None:
        timestamp = utc_now()
        message = str(exc).strip() or exc.__class__.__name__
        error = {
            "code": _error_code(exc),
            "message": message,
            "type": exc.__class__.__name__,
        }
        if os.environ.get("DF_DEBUG_ERRORS") == "1":
            error["traceback"] = traceback.format_exc()

        def mutate(state: dict[str, Any]) -> None:
            job = state["jobs"].get(job_id)
            if not job:
                return
            for stage in job["stages"]:
                if stage["status"] == "running":
                    stage["status"] = "failed"
                    stage["completed_at"] = timestamp
                    stage["message"] = message
            job.update(
                status="failed",
                stage="failed",
                completed_at=timestamp,
                updated_at=timestamp,
                error=error,
            )

        self.store.update(mutate)
        self.store.add_event(
            "job.failed",
            message,
            entity_id=job_id,
            details={"code": error["code"]},
        )

    @staticmethod
    def _check_cancel(cancel_event: threading.Event) -> None:
        if cancel_event.is_set():
            raise JobCancelled()


class JobCancelled(Exception):
    pass


def _allowed_recipe_overrides(source: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "goal",
        "epochs",
        "rank",
        "alpha",
        "dropout",
        "learning_rate",
        "batch_size",
        "gradient_accumulation_steps",
        "max_seq_length",
        "method",
        "deployment_target",
        "priority",
        "local_files_only",
    }
    return {key: value for key, value in source.items() if key in allowed and value is not None}


def _as_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        if isinstance(value, dict):
            return {str(key): _json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_json_safe(item) for item in value]
        if hasattr(value, "item"):
            return value.item()
        return str(value)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _error_code(exc: Exception) -> str:
    message = str(exc).lower()
    if "missing packages" in message:
        return "dependencies_missing"
    if "not cached" in message:
        return "model_not_cached"
    if "dataset" in message or "records" in message:
        return "dataset_invalid"
    return "execution_failed"
