"""Standalone SQLite-backed background worker process (`rameau-worker`)."""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rameau.config import Settings, get_settings
from rameau.db import init_db
from rameau.engines.chordino import ChordinoExtractor
from rameau.engines.key_align import KeyAligner
from rameau.services.audio_io import normalize_to_wav, probe_audio, resolve_audio_source
from rameau.services.jobs import (
    claim_next_job,
    complete_job,
    fail_job,
    recover_stale_jobs,
    update_job_progress,
)
from rameau.services.songs import update_song_status, upsert_asset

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


def _relative_to_data_dir(file_path: Path, data_dir: Path, fallback: str) -> str:
    """Return POSIX path of file_path relative to data_dir, or fallback if outside."""
    try:
        return file_path.resolve().relative_to(data_dir.resolve()).as_posix()
    except ValueError:
        return fallback


def handle_analyze_audio(context: JobContext) -> dict[str, Any]:
    """Run audio resolution, normalization, Chordino extraction, key finding, and persistence."""
    song_id = context.job.get("song_id")
    if not isinstance(song_id, str) or not song_id.strip():
        raise ValueError("analyze_audio job requires a non-empty 'song_id'.")

    payload = context.job.get("payload") or {}
    source_ref = payload.get("source_ref")
    if not isinstance(source_ref, str) or not source_ref.strip():
        raise ValueError("analyze_audio job payload requires a non-empty 'source_ref'.")

    song_dir = context.settings.songs_dir / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    update_song_status(context.settings.db_path, song_id, status="processing")

    context.report_progress("resolve_audio", 10)
    source_path = resolve_audio_source(source_ref, song_dir)

    context.report_progress("normalize_audio", 25)
    normalized_wav = normalize_to_wav(
        source_path,
        song_dir / "normalized.wav",
        sample_rate=44100,
        channels=1,
    )
    probe = probe_audio(normalized_wav)
    norm_rel_path = _relative_to_data_dir(
        normalized_wav,
        context.settings.data_dir,
        fallback=f"songs/{song_id}/normalized.wav",
    )
    upsert_asset(
        context.settings.db_path,
        song_id=song_id,
        asset_type="normalized_wav",
        rel_path=norm_rel_path,
        meta={
            "duration_sec": round(probe.duration_sec, 4),
            "sample_rate": probe.sample_rate,
            "channels": probe.channels,
        },
    )

    context.report_progress("extract_chords", 60)
    extraction = ChordinoExtractor().extract_chords(
        normalized_wav,
        duration_sec=probe.duration_sec,
    )

    context.report_progress("estimate_key", 80)
    key_est = KeyAligner().estimate_key(
        audio_path=normalized_wav,
        chords=extraction.segments,
    )

    context.report_progress("persist_assets", 95)
    key_confidence = round(key_est.confidence, 4)
    duration_sec = round(extraction.duration_sec, 4)
    chords_payload = {
        "original_key": key_est.key,
        "key_confidence": key_confidence,
        "duration_sec": duration_sec,
        "engine": extraction.engine,
        "chords": [
            {
                "start_sec": round(seg.start_sec, 4),
                "end_sec": round(seg.end_sec, 4),
                "chord": seg.chord,
                "confidence": seg.confidence,
            }
            for seg in extraction.segments
        ],
    }

    chords_path = song_dir / "chords.json"
    chords_path.write_text(
        json.dumps(chords_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    chords_rel_path = _relative_to_data_dir(
        chords_path,
        context.settings.data_dir,
        fallback=f"songs/{song_id}/chords.json",
    )
    upsert_asset(
        context.settings.db_path,
        song_id=song_id,
        asset_type="chords_json",
        rel_path=chords_rel_path,
        meta={
            "engine": extraction.engine,
            "chord_count": len(extraction.segments),
            "original_key": key_est.key,
            "key_confidence": key_confidence,
            "duration_sec": duration_sec,
        },
    )
    update_song_status(
        context.settings.db_path,
        song_id,
        status="ready",
        original_key=key_est.key,
    )

    return {
        "song_id": song_id,
        "original_key": key_est.key,
        "key_confidence": key_confidence,
        "engine": extraction.engine,
        "chord_count": len(extraction.segments),
        "duration_sec": duration_sec,
        "chords_asset": chords_rel_path,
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
    """Return the default registry of job handlers."""
    return {
        "analyze_audio": handle_analyze_audio,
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
            song_id = job.get("song_id")
            if song_id:
                try:
                    update_song_status(self.settings.db_path, song_id, status="failed")
                except Exception:
                    logger.exception("Failed to mark song %s as failed", song_id)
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
