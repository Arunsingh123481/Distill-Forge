"""
jobs.py — job state machine + persistence. Pure stdlib (sqlite3), so it runs
identically whether or not the ML stack is installed. Each pipeline step
(validate / generate_teacher_data / train / evaluate / export) is injected as
a plain callable, so the *same* orchestrator that runs real training/export
in production can be smoke-tested here with fake steps — see
tests/test_jobs_smoke.py.
"""
from __future__ import annotations

import json
import sqlite3
import time
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Iterator


class JobState(str, Enum):
    UPLOADED = "uploaded"
    VALIDATING = "validating"
    GENERATING_TEACHER_DATA = "generating_teacher_data"
    TRAINING = "training"
    EVALUATING = "evaluating"
    EXPORTING = "exporting"
    READY = "ready"
    FAILED = "failed"


TERMINAL_STATES = {JobState.READY, JobState.FAILED}


@dataclass
class Job:
    id: str
    state: JobState
    config: dict
    created_at: float
    updated_at: float
    error: "str | None" = None
    artifacts: dict = field(default_factory=dict)  # format -> filesystem path


class JobStore:
    """SQLite-backed so jobs survive an API restart — no external DB needed
    for a single-node deployment."""

    def __init__(self, db_path: str = "jobs.db"):
        self.db_path = db_path
        parent = Path(db_path).parent
        if str(parent) != "":
            parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, state TEXT, config TEXT,
                    created_at REAL, updated_at REAL, error TEXT, artifacts TEXT
                )
            """)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        """Open a transaction and explicitly release the SQLite handle.

        The connection object's built-in context manager handles transaction
        commit/rollback only; it does not close.  Explicit closure makes run
        directory cleanup reliable on Windows and on non-refcounting Python
        implementations.
        """
        connection = sqlite3.connect(self.db_path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def create(self, config: dict) -> Job:
        job = Job(id=str(uuid.uuid4()), state=JobState.UPLOADED, config=config,
                   created_at=time.time(), updated_at=time.time())
        with self._conn() as c:
            c.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?)", (
                job.id, job.state.value, json.dumps(config),
                job.created_at, job.updated_at, None, json.dumps({}),
            ))
        return job

    def get(self, job_id: str) -> "Job | None":
        with self._conn() as c:
            row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            return None
        return Job(
            id=row[0], state=JobState(row[1]), config=json.loads(row[2]),
            created_at=row[3], updated_at=row[4], error=row[5],
            artifacts=json.loads(row[6]),
        )

    def update(self, job_id: str, **changes) -> None:
        job = self.get(job_id)
        if not job:
            raise KeyError(job_id)
        for k, v in changes.items():
            setattr(job, k, v)
        job.updated_at = time.time()
        with self._conn() as c:
            c.execute(
                "UPDATE jobs SET state=?, config=?, error=?, artifacts=?, updated_at=? WHERE id=?",
                (job.state.value, json.dumps(job.config), job.error,
                 json.dumps(job.artifacts), job.updated_at, job.id),
            )


@dataclass
class PipelineSteps:
    """Each step has signature (job, store) -> None and mutates state itself
    via store.update(...) so it can record partial progress/config/artifacts
    before the orchestrator advances to the next stage."""
    validate: Callable[[Job, JobStore], None]
    generate_teacher_data: Callable[[Job, JobStore], None]
    train: Callable[[Job, JobStore], None]
    evaluate: Callable[[Job, JobStore], None]
    export: Callable[[Job, JobStore], None]


class Orchestrator:
    def __init__(self, store: JobStore, steps: PipelineSteps):
        self.store, self.steps = store, steps

    def run(self, job_id: str) -> None:
        if self.store.get(job_id) is None:
            raise KeyError(job_id)

        sequence: list[tuple[JobState, Callable[[Job, JobStore], None]]] = [
            (JobState.VALIDATING, self.steps.validate),
            (JobState.GENERATING_TEACHER_DATA, self.steps.generate_teacher_data),
            (JobState.TRAINING, self.steps.train),
            (JobState.EVALUATING, self.steps.evaluate),
            (JobState.EXPORTING, self.steps.export),
        ]

        for state, step in sequence:
            self.store.update(job_id, state=state)
            job = self.store.get(job_id)
            try:
                step(job, self.store)
            except Exception as e:  # noqa: BLE001 - any step failure becomes a FAILED job, never crashes the worker
                self.store.update(
                    job_id, state=JobState.FAILED,
                    error=f"{state.value}: {e}\n{traceback.format_exc(limit=3)}",
                )
                return

        self.store.update(job_id, state=JobState.READY)

