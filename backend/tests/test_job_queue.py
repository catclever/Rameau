"""Tests for SQLite persistent job queue atomicity, recovery, and Worker.run_once()."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from rameau.config import Settings
from rameau.db import connect, init_db
from rameau.services.jobs import (
    claim_next_job,
    complete_job,
    enqueue_job,
    fail_job,
    get_job,
    recover_stale_jobs,
)
from rameau.worker import Worker


def _setup_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "data" / "rameau.db"
    init_db(db_path)
    return db_path


def test_claim_next_job_fifo_and_no_double_claim(tmp_path: Path) -> None:
    db_path = _setup_db(tmp_path)
    first = enqueue_job(db_path, job_type="analyze_audio", payload={"seq": 1})
    second = enqueue_job(db_path, job_type="analyze_audio", payload={"seq": 2})

    claimed_1 = claim_next_job(db_path, "worker-a")
    claimed_2 = claim_next_job(db_path, "worker-b")
    claimed_3 = claim_next_job(db_path, "worker-a")

    assert claimed_1 is not None and claimed_1["id"] == first["id"]
    assert claimed_1["status"] == "running"
    assert claimed_1["worker_id"] == "worker-a"
    assert claimed_1["attempts"] == 1

    assert claimed_2 is not None and claimed_2["id"] == second["id"]
    assert claimed_2["status"] == "running"
    assert claimed_2["worker_id"] == "worker-b"
    assert claimed_2["attempts"] == 1

    assert claimed_3 is None


def test_complete_and_fail_job(tmp_path: Path) -> None:
    db_path = _setup_db(tmp_path)
    ok_job = enqueue_job(db_path, job_type="align_vocal")
    bad_job = enqueue_job(db_path, job_type="export_bundle")

    claim_next_job(db_path, "w1")
    completed = complete_job(db_path, ok_job["id"], result={"semitone_shift": 2})
    assert completed is not None
    assert completed["status"] == "completed"
    assert completed["progress"] == 100
    assert completed["locked_at"] is None
    assert completed["result"] == {"semitone_shift": 2}

    claim_next_job(db_path, "w1")
    failed = fail_job(db_path, bad_job["id"], error="boom")
    assert failed is not None
    assert failed["status"] == "failed"
    assert failed["locked_at"] is None
    assert failed["error"] == "boom"


def test_recover_stale_jobs_requeues_and_fails_exhausted(tmp_path: Path) -> None:
    db_path = _setup_db(tmp_path)
    retryable = enqueue_job(db_path, job_type="analyze_audio", max_attempts=3)
    exhausted = enqueue_job(db_path, job_type="analyze_audio", max_attempts=1)
    fresh = enqueue_job(db_path, job_type="analyze_audio", max_attempts=3)

    claim_next_job(db_path, "dead-worker-1")
    claim_next_job(db_path, "dead-worker-2")
    claim_next_job(db_path, "live-worker")

    now = datetime.now(UTC)
    stale_ts = (now - timedelta(seconds=600)).isoformat()
    fresh_ts = (now - timedelta(seconds=10)).isoformat()

    conn = connect(db_path)
    try:
        conn.execute(
            "UPDATE jobs SET locked_at = ? WHERE id IN (?, ?)",
            (stale_ts, retryable["id"], exhausted["id"]),
        )
        conn.execute(
            "UPDATE jobs SET locked_at = ? WHERE id = ?",
            (fresh_ts, fresh["id"]),
        )
    finally:
        conn.close()

    stats = recover_stale_jobs(db_path, lease_seconds=300, now=now)
    assert stats == {"requeued": 1, "failed": 1}

    retryable_after = get_job(db_path, retryable["id"])
    assert retryable_after is not None
    assert retryable_after["status"] == "queued"
    assert retryable_after["worker_id"] is None
    assert retryable_after["locked_at"] is None

    exhausted_after = get_job(db_path, exhausted["id"])
    assert exhausted_after is not None
    assert exhausted_after["status"] == "failed"
    assert exhausted_after["locked_at"] is None
    assert "max_attempts" in (exhausted_after["error"] or "")

    fresh_after = get_job(db_path, fresh["id"])
    assert fresh_after is not None
    assert fresh_after["status"] == "running"
    assert fresh_after["worker_id"] == "live-worker"


def test_worker_run_once_executes_stub_and_unknown_type(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    settings = Settings(data_dir=data_dir, db_path=data_dir / "rameau.db")
    settings.ensure_dirs()
    init_db(settings.db_path)

    enqueue_job(settings.db_path, job_type="analyze_audio")
    enqueue_job(settings.db_path, job_type="nonexistent_job")

    worker = Worker(settings, worker_id="test-worker")

    res_1 = worker.run_once()
    assert res_1 is not None
    assert res_1["status"] == "completed"
    assert res_1["progress"] == 100
    assert res_1["result"]["status"] == "stub"

    res_2 = worker.run_once()
    assert res_2 is not None
    assert res_2["status"] == "failed"
    assert "nonexistent_job" in (res_2["error"] or "")

    assert worker.run_once() is None
