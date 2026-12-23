"""Standalone SQLite-backed background worker process (`rameau-worker`)."""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rameau.config import Settings, get_settings
from rameau.db import init_db
from rameau.services.jobs import (
    claim_next_job,
    complete_job,
    fail_job,
    recover_stale_jobs,
    update_job_progress,
)

logger = logging.getLogger("rameau.worker")


@dataclass(slots=True)
class JobContext:
    """Execution context passed to job handlers."""

    job: dict[str, Any]
    settings: Settings

    def report_progress(self, stage: str, progress: int) -> None:
        """Persist stage and progress updates (0-100) for frontend polling."""
        update_job_progress(self.settings.db_path, self.job["id"], stage=stage, progress=progress)


JobHandler = Callable[[JobContext], dict[str, Any]]


def _handle_analyze_audio_stub(context: JobContext) -> dict[str, Any]:
    context.report_progress("stub_prepare", 25)
    context.report_progress("stub_engines_pending", 75)
    return {
        "status": "stub",
        "job_type": "analyze_audio",
        "message": (
            "Audio analysis pipeline stub completed. Wire demucs_sep, chordino, "
            "basic_pitch_ext, crepe_pitch, quantizer, and key_align engines to enable inference."
        ),
    }


def _handle_align_vocal_stub(context: JobContext) -> dict[str, Any]:
    context.report_progress("stub_vocal_align", 50)
    return {
        "status": "stub",
        "job_type": "align_vocal",
        "message": (
            "Vocal alignment stub completed. Wire crepe_pitch and key_align (DTW) "
            "to compute semitone shift."
        ),
    }


def _handle_export_bundle_stub(context: JobContext) -> dict[str, Any]:
    context.report_progress("stub_export", 50)
    return {
        "status": "stub",
        "job_type": "export_bundle",
        "message": (
            "Export bundle stub completed. Wire exporter (music21 + pyrubberband) "
            "to produce transposed asset archives."
        ),
    }


def default_handlers() -> dict[str, JobHandler]:
    """Return the default registry of stub job handlers."""
    return {
        "analyze_audio": _handle_analyze_audio_stub,
        "align_vocal": _handle_align_vocal_stub,
        "export_bundle": _handle_export_bundle_stub,
    }


class Worker:
    """Polls the SQLite jobs table, executes handlers, and recovers stale leases."""

    def __init__(
        self,
        settings: Settings,
        *,
        worker_id: str | None = None,
        handlers: dict[str, JobHandler] | None = None,
        recovery_interval_seconds: float | None = None,
    ) -> None:
        self.settings = settings
        default_id = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.worker_id = worker_id or default_id
        self.handlers: dict[str, JobHandler] = (
            dict(handlers) if handlers is not None else default_handlers()
        )
        self.recovery_interval_seconds = (
            recovery_interval_seconds
            if recovery_interval_seconds is not None
            else max(5.0, float(settings.job_lease_seconds) / 2.0)
        )

    def recover_stale(self) -> dict[str, int]:
        """Requeue or fail expired running jobs."""
        stats = recover_stale_jobs(self.settings.db_path, self.settings.job_lease_seconds)
        if stats["requeued"] or stats["failed"]:
            logger.warning(
                "Recovered stale jobs: requeued=%d failed=%d",
                stats["requeued"],
                stats["failed"],
            )
        return stats

    def run_once(self) -> dict[str, Any] | None:
        """Claim and execute at most one queued job. Returns final job record or None."""
        job = claim_next_job(self.settings.db_path, self.worker_id)
        if job is None:
            return None

        job_id = job["id"]
        job_type = job["job_type"]
        handler = self.handlers.get(job_type)
        if handler is None:
            logger.error("Job %s has unsupported job_type=%r", job_id, job_type)
            return fail_job(
                self.settings.db_path,
                job_id,
                error=f"No handler registered for job_type '{job_type}'.",
            )

        context = JobContext(job=job, settings=self.settings)
        try:
            logger.info("Worker %s running job %s (%s)", self.worker_id, job_id, job_type)
            result = handler(context)
        except Exception as exc:
            logger.exception("Job %s (%s) failed", job_id, job_type)
            return fail_job(self.settings.db_path, job_id, error=f"{type(exc).__name__}: {exc}")

        return complete_job(self.settings.db_path, job_id, result=result)

    def run_forever(self, *, stop_event: threading.Event | None = None) -> None:
        """Run the polling loop until interrupted by SIGINT/SIGTERM or stop_event."""
        self.settings.ensure_dirs()
        init_db(self.settings.db_path)

        event = stop_event or threading.Event()
        if stop_event is None and threading.current_thread() is threading.main_thread():
            def _handle_signal(signum: int, _frame: Any) -> None:
                logger.info("Received signal %d; shutting down worker %s", signum, self.worker_id)
                event.set()

            signal.signal(signal.SIGINT, _handle_signal)
            signal.signal(signal.SIGTERM, _handle_signal)

        logger.info(
            "Starting rameau-worker id=%s db=%s poll=%.2fs lease=%ds",
            self.worker_id,
            self.settings.db_path,
            self.settings.worker_poll_interval,
            self.settings.job_lease_seconds,
        )
        self.recover_stale()
        last_recovery = time.monotonic()

        while not event.is_set():
            now_mono = time.monotonic()
            if now_mono - last_recovery >= self.recovery_interval_seconds:
                self.recover_stale()
                last_recovery = now_mono

            processed = self.run_once()
            if processed is None:
                event.wait(self.settings.worker_poll_interval)


def main() -> None:
    """Console script entry point for `rameau-worker`."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    settings = get_settings()
    Worker(settings).run_forever()


if __name__ == "__main__":
    main()
