"""SQLite-backed persistent job queue with atomic BEGIN IMMEDIATE claiming."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from rameau.db import connect, transaction, utc_now


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def row_to_job(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite jobs row into an API-ready dictionary."""
    payload_raw = row["payload_json"]
    result_raw = row["result_json"]
    return {
        "id": row["id"],
        "song_id": row["song_id"],
        "job_type": row["job_type"],
        "payload": json.loads(payload_raw) if payload_raw else {},
        "status": row["status"],
        "stage": row["stage"],
        "progress": row["progress"],
        "attempts": row["attempts"],
        "max_attempts": row["max_attempts"],
        "worker_id": row["worker_id"],
        "locked_at": row["locked_at"],
        "error": row["error"],
        "result": json.loads(result_raw) if result_raw else None,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def enqueue_job(
    db_path: Path,
    *,
    job_type: str,
    song_id: str | None = None,
    payload: dict[str, Any] | None = None,
    max_attempts: int = 3,
    conn: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    """Insert a new job in 'queued' state and return its serialized dictionary."""
    job_id = str(uuid.uuid4())
    now = utc_now()
    payload_json = json.dumps(payload or {}, ensure_ascii=False)

    def _insert(c: sqlite3.Connection) -> dict[str, Any]:
        c.execute(
            """
            INSERT INTO jobs (
                id, song_id, job_type, payload_json, status, stage,
                progress, attempts, max_attempts, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, 'queued', 'queued', 0, 0, ?, ?, ?)
            """,
            (job_id, song_id, job_type, payload_json, max_attempts, now, now),
        )
        row = c.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        assert row is not None
        return row_to_job(row)

    if conn is not None:
        return _insert(conn)

    owned = connect(db_path)
    try:
        with transaction(owned, immediate=True):
            return _insert(owned)
    finally:
        owned.close()


def get_job(db_path: Path, job_id: str) -> dict[str, Any] | None:
    """Fetch a single job by ID, or None if not found."""
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return row_to_job(row) if row is not None else None
    finally:
        conn.close()


def list_jobs(
    db_path: Path,
    *,
    status: str | None = None,
    song_id: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """List jobs ordered newest-first, optionally filtered by status or song_id."""
    clauses: list[str] = []
    params: list[Any] = []
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    if song_id is not None:
        clauses.append("song_id = ?")
        params.append(song_id)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)

    conn = connect(db_path)
    try:
        rows = conn.execute(
            f"SELECT * FROM jobs {where_sql} ORDER BY created_at DESC, rowid DESC LIMIT ?",
            params,
        ).fetchall()
        return [row_to_job(row) for row in rows]
    finally:
        conn.close()


def find_active_song_job(
    db_path: Path,
    song_id: str,
    job_type: str,
) -> dict[str, Any] | None:
    """Return the newest queued or running job for a song and job_type, or None."""
    conn = connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT * FROM jobs
            WHERE song_id = ? AND job_type = ? AND status IN ('queued', 'running')
            ORDER BY created_at DESC, rowid DESC
            LIMIT 1
            """,
            (song_id, job_type),
        ).fetchone()
        return row_to_job(row) if row is not None else None
    finally:
        conn.close()


def count_jobs_by_status(db_path: Path, status: str) -> int:
    """Return the number of jobs currently in the specified status."""
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM jobs WHERE status = ?", (status,)).fetchone()
        return int(row["cnt"]) if row is not None else 0
    finally:
        conn.close()


def claim_next_job(db_path: Path, worker_id: str) -> dict[str, Any] | None:
    """Atomically claim the oldest queued job using a BEGIN IMMEDIATE transaction.

    Guarantees FIFO order (created_at, rowid) and prevents double-claiming across
    concurrent worker processes.
    """
    now = utc_now()
    conn = connect(db_path)
    try:
        with transaction(conn, immediate=True):
            row = conn.execute(
                """
                SELECT id FROM jobs
                WHERE status = 'queued'
                ORDER BY created_at ASC, rowid ASC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None

            job_id = row["id"]
            conn.execute(
                """
                UPDATE jobs
                SET status = 'running',
                    stage = 'claimed',
                    attempts = attempts + 1,
                    worker_id = ?,
                    locked_at = ?,
                    updated_at = ?
                WHERE id = ? AND status = 'queued'
                """,
                (worker_id, now, now, job_id),
            )
            claimed = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return row_to_job(claimed) if claimed is not None else None
    finally:
        conn.close()


def update_job_progress(
    db_path: Path,
    job_id: str,
    *,
    stage: str,
    progress: int,
) -> dict[str, Any] | None:
    """Update a running job's stage label and progress percentage (clamped 0-100)."""
    clamped = max(0, min(100, int(progress)))
    now = utc_now()
    conn = connect(db_path)
    try:
        with transaction(conn, immediate=True):
            conn.execute(
                """
                UPDATE jobs
                SET stage = ?, progress = ?, updated_at = ?
                WHERE id = ?
                """,
                (stage, clamped, now, job_id),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return row_to_job(row) if row is not None else None
    finally:
        conn.close()


def complete_job(
    db_path: Path,
    job_id: str,
    *,
    result: dict[str, Any] | None = None,
    stage: str = "completed",
) -> dict[str, Any] | None:
    """Mark a job as completed, release its lock, and store its JSON result."""
    now = utc_now()
    result_json = json.dumps(result, ensure_ascii=False) if result is not None else None
    conn = connect(db_path)
    try:
        with transaction(conn, immediate=True):
            conn.execute(
                """
                UPDATE jobs
                SET status = 'completed',
                    stage = ?,
                    progress = 100,
                    locked_at = NULL,
                    error = NULL,
                    result_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (stage, result_json, now, job_id),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return row_to_job(row) if row is not None else None
    finally:
        conn.close()


def fail_job(
    db_path: Path,
    job_id: str,
    *,
    error: str,
    stage: str = "failed",
) -> dict[str, Any] | None:
    """Mark a job as failed, release its lock, and record the error message."""
    now = utc_now()
    conn = connect(db_path)
    try:
        with transaction(conn, immediate=True):
            conn.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    stage = ?,
                    locked_at = NULL,
                    error = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (stage, error, now, job_id),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return row_to_job(row) if row is not None else None
    finally:
        conn.close()


def recover_stale_jobs(
    db_path: Path,
    lease_seconds: int,
    *,
    now: datetime | None = None,
) -> dict[str, int]:
    """Recover running jobs whose worker lease has expired.

    Expired jobs with remaining retry budget (attempts < max_attempts) are reset
    back to 'queued'. Exhausted jobs are marked 'failed'.
    """
    reference_now = (now or datetime.now(UTC)).astimezone(UTC)
    cutoff = reference_now - timedelta(seconds=lease_seconds)
    now_iso = reference_now.isoformat()

    requeued = 0
    failed = 0

    conn = connect(db_path)
    try:
        with transaction(conn, immediate=True):
            rows = conn.execute(
                "SELECT id, attempts, max_attempts, locked_at FROM jobs WHERE status = 'running'"
            ).fetchall()
            for row in rows:
                locked_dt = _parse_iso_utc(row["locked_at"])
                if locked_dt is not None and locked_dt > cutoff:
                    continue

                if int(row["attempts"]) < int(row["max_attempts"]):
                    conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'queued',
                            stage = 'requeued',
                            worker_id = NULL,
                            locked_at = NULL,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (now_iso, row["id"]),
                    )
                    requeued += 1
                else:
                    conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'failed',
                            stage = 'failed',
                            locked_at = NULL,
                            error = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            f"Worker lease expired after reaching max_attempts ({row['attempts']}/{row['max_attempts']}).",
                            now_iso,
                            row["id"],
                        ),
                    )
                    failed += 1
    finally:
        conn.close()

    return {"requeued": requeued, "failed": failed}
