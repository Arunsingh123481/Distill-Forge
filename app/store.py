from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Iterator


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


class JsonStore:
    """Small atomic JSON store guarded across threads and processes."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.datasets_dir = data_dir / "datasets"
        self.artifacts_dir = data_dir / "artifacts"
        self.state_path = data_dir / "state.json"
        self.lock_path = data_dir / ".state.lock"
        self._thread_lock = threading.RLock()

        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        if not self.state_path.exists():
            with self._exclusive_lock():
                if not self.state_path.exists():
                    self._write_unlocked(self._empty_state())

    @staticmethod
    def _empty_state() -> dict[str, Any]:
        return {
            "schema_version": 1,
            "datasets": {},
            "jobs": {},
            "events": [],
        }

    @contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            with self.lock_path.open("a+b") as lock_file:
                lock_file.seek(0, os.SEEK_END)
                if lock_file.tell() == 0:
                    lock_file.write(b"\0")
                    lock_file.flush()
                lock_file.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    lock_file.seek(0)
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _read_unlocked(self) -> dict[str, Any]:
        try:
            with self.state_path.open("r", encoding="utf-8") as handle:
                state = json.load(handle)
        except (FileNotFoundError, json.JSONDecodeError):
            state = self._empty_state()
        state.setdefault("schema_version", 1)
        state.setdefault("datasets", {})
        state.setdefault("jobs", {})
        state.setdefault("events", [])
        return state

    def _write_unlocked(self, state: dict[str, Any]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.data_dir,
            prefix=".state-",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            json.dump(state, temporary, ensure_ascii=False, indent=2)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, self.state_path)

    def read(self) -> dict[str, Any]:
        with self._exclusive_lock():
            return deepcopy(self._read_unlocked())

    def update(self, mutate: Callable[[dict[str, Any]], Any]) -> Any:
        with self._exclusive_lock():
            state = self._read_unlocked()
            result = mutate(state)
            self._write_unlocked(state)
            return deepcopy(result)

    def add_event(
        self,
        event_type: str,
        message: str,
        *,
        entity_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import uuid

        event = {
            "id": f"evt_{uuid.uuid4().hex[:12]}",
            "type": event_type,
            "message": message,
            "entity_id": entity_id,
            "details": details or {},
            "created_at": utc_now(),
        }

        def mutate(state: dict[str, Any]) -> dict[str, Any]:
            state["events"].append(event)
            state["events"] = state["events"][-500:]
            return event

        return self.update(mutate)

    def save_records(self, dataset_id: str, records: list[dict[str, Any]]) -> Path:
        destination = self.datasets_dir / f"{dataset_id}.jsonl"
        with self._thread_lock:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.datasets_dir,
                prefix=f".{dataset_id}-",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                for record in records:
                    temporary.write(json.dumps(record, ensure_ascii=False) + "\n")
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_path = Path(temporary.name)
            os.replace(temporary_path, destination)
        return destination

    def load_records(self, dataset_id: str) -> list[dict[str, Any]]:
        source = self.datasets_dir / f"{dataset_id}.jsonl"
        records: list[dict[str, Any]] = []
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
        return records

    def remove_records(self, dataset_id: str) -> None:
        source = self.datasets_dir / f"{dataset_id}.jsonl"
        try:
            source.unlink()
        except FileNotFoundError:
            pass

    def recover_interrupted_jobs(self) -> int:
        recovered: list[str] = []
        timestamp = utc_now()

        def mutate(state: dict[str, Any]) -> int:
            for job in state["jobs"].values():
                if job.get("status") in {"queued", "running", "cancelling"}:
                    job["status"] = "failed"
                    job["stage"] = "interrupted"
                    job["progress"] = int(job.get("progress") or 0)
                    job["completed_at"] = timestamp
                    job["updated_at"] = timestamp
                    job["error"] = {
                        "code": "process_restarted",
                        "message": "The server restarted before this job finished.",
                    }
                    recovered.append(job["id"])
            return len(recovered)

        count = self.update(mutate)
        for job_id in recovered:
            self.add_event(
                "job.interrupted",
                "A previously active job was marked failed after server restart.",
                entity_id=job_id,
            )
        return count
