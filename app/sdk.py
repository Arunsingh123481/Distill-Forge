"""
sdk.py — the entire distillation workflow behind about eight method calls, so
the canonical usage example (quickstart.py, at the repo root) fits in ~25
lines. Nothing in here is new logic — it's a thin front door over modules
that already do the real work: schema_detect, data_pipeline, chat_logger,
train, export_gguf, eval_gate, router. If you need more control than this
gives you, drop down to those modules directly; Distiller is convenience,
not a replacement.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import chat_logger, data_pipeline, eval_gate, schema_detect
from .router import Router


class Distiller:
    def __init__(self, teacher, student: str, task: str = "default", work_dir: str = "./runs/sdk"):
        """`teacher` is a label for your own records (any frontier model
        reachable through teacher_client.py — Anthropic, an OpenAI-compatible
        endpoint, or a local open-weight model). `student` is any HF repo id
        in roughly the 0.5B-32B range — see app/main.py's SUPPORTED_STUDENTS
        for a curated starting list, or pass your own directly."""
        self.teacher_client = teacher if hasattr(teacher, "generate_batch") else None
        self.teacher_name = (
            getattr(teacher, "model", None)
            or getattr(teacher, "model_path", None)
            or str(teacher)
        )
        self.student_model = student
        self.task = task
        self.work_dir = Path(work_dir) / task
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._records: list = []
        self._adapter_dir = None

    def _materialize_teacher_answers(self) -> None:
        pending = [record for record in self._records if record["shape"] == schema_detect.Shape.PROMPT_ONLY.value]
        if not pending:
            return
        if self.teacher_client is None:
            raise ValueError(
                "prompt-only data needs a TeacherClient instance; pass an "
                "AnthropicTeacherClient, OpenAICompatibleTeacherClient, or LocalHFTeacherClient as teacher="
            )
        from .teacher_client import ChatPrompt

        prompts = [
            ChatPrompt(user=record["data"]["prompt"], system=record["data"].get("system"))
            for record in pending
        ]
        answers = self.teacher_client.generate_batch(prompts)
        if len(answers) != len(pending):
            raise RuntimeError("teacher returned an incomplete response batch")
        answer_iter = iter(answers)
        materialized = []
        for record in self._records:
            if record["shape"] != schema_detect.Shape.PROMPT_ONLY.value:
                materialized.append(record)
                continue
            answer = next(answer_iter)
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("teacher returned an empty response")
            data = dict(record["data"])
            data["response"] = answer.strip()
            materialized.append({"shape": schema_detect.Shape.PROMPT_RESPONSE.value, "data": data})
        self._records = materialized

    def add_json(self, path: str) -> "Distiller":
        """Ingest an uploaded JSON file — any of the four shapes schema_detect.py
        recognizes (prompts-only, prompt+response, chat messages, Alpaca)."""
        payload = json.loads(Path(path).read_text())
        report = schema_detect.detect(payload)
        if report.valid == 0:
            raise ValueError(f"no valid records in {path}: {report.errors[:3]}")
        self._records.extend(report.records)
        return self

    def add_chat_sessions(self, log_path: "str | None" = None, min_turns: int = 2) -> "Distiller":
        """Ingest sessions previously recorded with :class:`ChatLog`.

        This programmatic helper remains useful for custom data-collection
        tools; the shipped browser is a requirements wizard and does not log
        general user conversations as training data.
        """
        db = log_path or str(self.work_dir / "chat_log.db")
        self._records.extend(chat_logger.export_all_sessions_as_records(db, min_turns=min_turns))
        return self

    def train(self, mode: str = "sft", **overrides) -> "Distiller":
        """mode='sft': works with any teacher, including closed APIs.
        mode='kd': needs an open-weight teacher sharing the student's
        tokenizer — see distill_loss.py's caveat before using this."""
        if not self._records:
            raise ValueError("no training data yet — call add_json() and/or add_chat_sessions() first")

        self._materialize_teacher_answers()

        train_data, val_data, stats = data_pipeline.build_dataset(self._records)
        self.last_stats = stats
        data_pipeline.write_jsonl(self.work_dir / "train.jsonl", train_data)
        data_pipeline.write_jsonl(self.work_dir / "val.jsonl", val_data)

        from . import train as train_mod  # heavy import deferred until actually training
        cfg = train_mod.TrainConfig(
            student_model=self.student_model,
            train_jsonl=str(self.work_dir / "train.jsonl"),
            val_jsonl=str(self.work_dir / "val.jsonl"),
            output_dir=str(self.work_dir / "adapter"),
            mode=mode,
            teacher_model=self.teacher_name if mode == "kd" else None,
            **overrides,
        )
        self._adapter_dir = train_mod.run(cfg)
        return self

    def evaluate(self, sample_outputs: "list | None" = None) -> "Distiller":
        """Generate or accept real student outputs and block bad exports."""
        if not self._adapter_dir:
            raise ValueError("call train() before evaluate()")
        if sample_outputs is None:
            val_path = self.work_dir / "val.jsonl"
            source = val_path if val_path.exists() and val_path.stat().st_size else self.work_dir / "train.jsonl"
            sample_outputs = eval_gate.generate_adapter_samples(
                base_model=self.student_model,
                adapter_dir=str(self._adapter_dir),
                jsonl_path=str(source),
            )
        report = eval_gate.run_heuristic_gate(sample_outputs)
        if not report.passed:
            raise RuntimeError(f"eval gate failed — refusing to export: {report.reasons}")
        return self

    def export(self, formats: list, llama_cpp_dir: "str | None" = None) -> list:
        """formats e.g. ["gguf:Q4_K_M", "gguf:Q8_0", "safetensors"]."""
        if not self._adapter_dir:
            raise ValueError("call train() before export()")
        from . import export_gguf
        import os
        return export_gguf.export(
            base_model=self.student_model, adapter_dir=str(self._adapter_dir),
            work_dir=str(self.work_dir), out_dir=str(self.work_dir / "export"),
            formats=formats, llama_cpp_dir=llama_cpp_dir or os.environ.get("LLAMA_CPP_DIR"),
        )

    def as_router(self, **kwargs) -> Router:
        """Builds a Router calibrated against this Distiller's own training
        prompts, so out-of-distribution requests get detected against data
        the student actually saw."""
        user_turns = [
            m["content"]
            for rec in self._records
            for m in data_pipeline.to_messages(rec["shape"], rec["data"])
            if m["role"] == "user"
        ]
        return Router(training_corpus_texts=user_turns, **kwargs)
