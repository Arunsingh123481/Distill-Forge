import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.jobs import JobState, JobStore, Orchestrator, PipelineSteps


def test_happy_path_runs_every_step_in_order():
    with tempfile.TemporaryDirectory() as d:
        store = JobStore(str(Path(d) / "jobs.db"))
        job = store.create({"mode": "sft"})

        calls = []

        def step(name):
            def _inner(job, store):
                calls.append(name)
            return _inner

        steps = PipelineSteps(
            validate=step("validate"),
            generate_teacher_data=step("gen"),
            train=step("train"),
            evaluate=step("eval"),
            export=step("export"),
        )
        Orchestrator(store, steps).run(job.id)

        final = store.get(job.id)
        assert final.state == JobState.READY
        assert calls == ["validate", "gen", "train", "eval", "export"]


def test_failure_marks_failed_and_stops_the_pipeline():
    with tempfile.TemporaryDirectory() as d:
        store = JobStore(str(Path(d) / "jobs.db"))
        job = store.create({})

        def boom(job, store):
            raise RuntimeError("teacher API down")

        def should_not_run(job, store):
            raise AssertionError("pipeline continued past a failed step")

        steps = PipelineSteps(
            validate=lambda j, s: None,
            generate_teacher_data=boom,
            train=should_not_run,
            evaluate=should_not_run,
            export=should_not_run,
        )
        Orchestrator(store, steps).run(job.id)

        final = store.get(job.id)
        assert final.state == JobState.FAILED
        assert "teacher API down" in final.error


def test_job_persists_across_a_fresh_store_instance():
    with tempfile.TemporaryDirectory() as d:
        db_path = str(Path(d) / "jobs.db")
        job = JobStore(db_path).create({"mode": "kd"})

        reloaded = JobStore(db_path).get(job.id)  # simulates an API restart
        assert reloaded is not None
        assert reloaded.config == {"mode": "kd"}
        assert reloaded.state == JobState.UPLOADED


def test_sqlite_file_handle_is_released_after_each_operation():
    """Renaming is denied on Windows while any SQLite handle remains open."""
    with tempfile.TemporaryDirectory() as d:
        db_path = Path(d) / "jobs.db"
        store = JobStore(str(db_path))
        job = store.create({"mode": "sft"})
        store.update(job.id, state=JobState.VALIDATING)
        assert store.get(job.id).state == JobState.VALIDATING

        moved_path = Path(d) / "jobs-moved.db"
        db_path.replace(moved_path)
        assert moved_path.exists()


ALL_TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(ALL_TESTS)} passed")

