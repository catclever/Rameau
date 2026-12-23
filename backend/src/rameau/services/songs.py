"""Song persistence and dual-track ingestion service (ChordPro fast path & audio queue)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from rameau.db import connect, transaction, utc_now
from rameau.services.chordpro import parse_chordpro_header
from rameau.services.jobs import enqueue_job, row_to_job


def _row_to_song(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "artist": row["artist"],
        "source_type": row["source_type"],
        "source_ref": row["source_ref"],
        "original_key": row["original_key"],
        "chordpro_text": row["chordpro_text"],
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _row_to_asset(row: sqlite3.Row) -> dict[str, Any]:
    meta_raw = row["meta_json"]
    return {
        "id": row["id"],
        "song_id": row["song_id"],
        "asset_type": row["asset_type"],
        "rel_path": row["rel_path"],
        "semitone_shift": row["semitone_shift"],
        "meta": json.loads(meta_raw) if meta_raw else {},
        "created_at": row["created_at"],
    }


def create_chordpro_song(
    db_path: Path,
    *,
    title: str | None,
    artist: str | None,
    original_key: str | None,
    chordpro_text: str,
) -> dict[str, Any]:
    """Ingest a ChordPro chart immediately (status='ready') without queueing heavy AI work."""
    headers = parse_chordpro_header(chordpro_text)
    resolved_title = (title or "").strip() or headers.get("title")
    if not resolved_title:
        raise ValueError("Song title is required via request body or {title: ...} directive.")

    resolved_artist = (artist or "").strip() or headers.get("artist")
    resolved_key = (original_key or "").strip() or headers.get("key")

    song_id = str(uuid.uuid4())
    now = utc_now()

    conn = connect(db_path)
    try:
        with transaction(conn, immediate=True):
            conn.execute(
                """
                INSERT INTO songs (
                    id, title, artist, source_type, source_ref, original_key,
                    chordpro_text, status, created_at, updated_at
                )
                VALUES (?, ?, ?, 'chordpro', NULL, ?, ?, 'ready', ?, ?)
                """,
                (
                    song_id,
                    resolved_title,
                    resolved_artist,
                    resolved_key,
                    chordpro_text,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
            assert row is not None
            return _row_to_song(row)
    finally:
        conn.close()


def create_audio_song(
    db_path: Path,
    *,
    title: str,
    artist: str | None,
    source_ref: str,
    job_type: str = "analyze_audio",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create a pending audio song and enqueue its analysis job in one atomic transaction."""
    song_id = str(uuid.uuid4())
    now = utc_now()
    clean_title = title.strip()
    clean_artist = artist.strip() if artist else None
    clean_ref = source_ref.strip()

    conn = connect(db_path)
    try:
        with transaction(conn, immediate=True):
            conn.execute(
                """
                INSERT INTO songs (
                    id, title, artist, source_type, source_ref, original_key,
                    chordpro_text, status, created_at, updated_at
                )
                VALUES (?, ?, ?, 'audio', ?, NULL, NULL, 'pending', ?, ?)
                """,
                (song_id, clean_title, clean_artist, clean_ref, now, now),
            )
            song_row = conn.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
            assert song_row is not None
            job = enqueue_job(
                db_path,
                job_type=job_type,
                song_id=song_id,
                payload={"source_ref": clean_ref, "title": clean_title},
                conn=conn,
            )
            return _row_to_song(song_row), job
    finally:
        conn.close()


def list_songs(db_path: Path, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    """Return songs ordered newest-first."""
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM songs ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [_row_to_song(row) for row in rows]
    finally:
        conn.close()


def get_song_detail(db_path: Path, song_id: str) -> dict[str, Any] | None:
    """Return a song along with its cached assets and associated jobs, or None if missing."""
    conn = connect(db_path)
    try:
        song_row = conn.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
        if song_row is None:
            return None

        asset_rows = conn.execute(
            "SELECT * FROM assets WHERE song_id = ? ORDER BY created_at ASC",
            (song_id,),
        ).fetchall()
        job_rows = conn.execute(
            "SELECT * FROM jobs WHERE song_id = ? ORDER BY created_at DESC, rowid DESC",
            (song_id,),
        ).fetchall()

        detail = _row_to_song(song_row)
        detail["assets"] = [_row_to_asset(row) for row in asset_rows]
        detail["jobs"] = [row_to_job(row) for row in job_rows]
        return detail
    finally:
        conn.close()
