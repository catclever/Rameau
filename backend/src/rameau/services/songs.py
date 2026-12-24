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
    song_id: str | None = None,
    extract_vocals: bool = False,
    lrc_text: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create a pending audio song and enqueue its analysis job in one atomic transaction."""
    resolved_song_id = song_id or str(uuid.uuid4())
    now = utc_now()
    clean_title = title.strip()
    clean_artist = artist.strip() or None if artist else None
    clean_ref = source_ref.strip()

    job_payload: dict[str, Any] = {
        "source_ref": clean_ref,
        "title": clean_title,
        "extract_vocals": bool(extract_vocals),
    }
    if lrc_text is not None and lrc_text.strip():
        job_payload["lrc_text"] = lrc_text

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
                (resolved_song_id, clean_title, clean_artist, clean_ref, now, now),
            )
            song_row = conn.execute(
                "SELECT * FROM songs WHERE id = ?", (resolved_song_id,)
            ).fetchone()
            assert song_row is not None
            job = enqueue_job(
                db_path,
                job_type=job_type,
                song_id=resolved_song_id,
                payload=job_payload,
                conn=conn,
            )
            return _row_to_song(song_row), job
    finally:
        conn.close()


def upsert_asset(
    db_path: Path,
    *,
    song_id: str,
    asset_type: str,
    rel_path: str,
    semitone_shift: int = 0,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Insert or update a cached derivative asset for a song."""
    asset_id = str(uuid.uuid4())
    now = utc_now()
    meta_json = json.dumps(meta or {})

    conn = connect(db_path)
    try:
        with transaction(conn, immediate=True):
            conn.execute(
                """
                INSERT INTO assets (
                    id, song_id, asset_type, rel_path, semitone_shift, meta_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(song_id, asset_type, semitone_shift)
                DO UPDATE SET
                    rel_path = excluded.rel_path,
                    meta_json = excluded.meta_json
                """,
                (asset_id, song_id, asset_type, rel_path, semitone_shift, meta_json, now),
            )
            row = conn.execute(
                """
                SELECT * FROM assets
                WHERE song_id = ? AND asset_type = ? AND semitone_shift = ?
                """,
                (song_id, asset_type, semitone_shift),
            ).fetchone()
            assert row is not None
            return _row_to_asset(row)
    finally:
        conn.close()


def get_asset(
    db_path: Path,
    song_id: str,
    asset_type: str,
    semitone_shift: int = 0,
) -> dict[str, Any] | None:
    """Return a single cached asset for a song, or None if not found."""
    conn = connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT * FROM assets
            WHERE song_id = ? AND asset_type = ? AND semitone_shift = ?
            """,
            (song_id, asset_type, semitone_shift),
        ).fetchone()
        return _row_to_asset(row) if row is not None else None
    finally:
        conn.close()


def update_song_status(
    db_path: Path,
    song_id: str,
    *,
    status: str,
    original_key: str | None = None,
) -> dict[str, Any] | None:
    """Update a song's status and optionally original_key, returning the updated song or None."""
    now = utc_now()
    conn = connect(db_path)
    try:
        with transaction(conn, immediate=True):
            if original_key is not None:
                cur = conn.execute(
                    """
                    UPDATE songs
                    SET status = ?, original_key = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (status, original_key, now, song_id),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE songs
                    SET status = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (status, now, song_id),
                )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
            assert row is not None
            return _row_to_song(row)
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


def delete_song(db_path: Path, song_id: str) -> bool:
    """Delete a song record (cascading assets and jobs). Return True if a row was deleted."""
    conn = connect(db_path)
    try:
        with transaction(conn, immediate=True):
            cur = conn.execute("DELETE FROM songs WHERE id = ?", (song_id,))
            return cur.rowcount > 0
    finally:
        conn.close()
