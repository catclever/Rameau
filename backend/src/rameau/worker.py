"""Standalone SQLite-backed background worker process (`rameau-worker`)."""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import signal
import socket
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from rameau.config import Settings, get_settings
from rameau.db import init_db
from rameau.engines import EngineNotInstalledError
from rameau.engines.basic_pitch_ext import BasicPitchExtractor, extract_skyline_melody
from rameau.engines.chordino import ChordinoExtractor
from rameau.engines.crepe_pitch import CrepePitchTracker, save_pitch_contour
from rameau.engines.key_align import KeyAligner
from rameau.engines.quantizer import (
    align_bar_phase_to_chords,
    estimate_tempo_and_beat_offset,
    segment_pitch_contour,
)
from rameau.engines.vocal_sep import MdxVocalSeparator
from rameau.services.audio_io import (
    AudioProcessingError,
    normalize_to_wav,
    probe_audio,
    resolve_audio_source,
)
from rameau.services.chord_sheet import estimate_lrc_vocal_offset
from rameau.services.jobs import (
    claim_next_job,
    complete_job,
    fail_job,
    recover_stale_jobs,
    update_job_progress,
)
from rameau.services.music_search import LX_SOURCES, download_lx_track
from rameau.services.songs import get_asset, get_song_detail, update_song_status, upsert_asset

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


def _parse_lx_source_ref(source_ref: str) -> tuple[str, str] | None:
    """Parse an `lx://<source>/<track_id>` reference, returning None for non-LX refs."""
    cleaned = source_ref.strip()
    if not cleaned.lower().startswith("lx://"):
        return None
    parsed = urlparse(cleaned)
    lx_source = parsed.netloc.strip().lower()
    track_id = parsed.path.lstrip("/").strip()
    if lx_source not in LX_SOURCES:
        allowed = ", ".join(sorted(LX_SOURCES))
        raise ValueError(
            f"Unsupported LX Music source '{lx_source}' in '{source_ref}'. "
            f"Expected one of: {allowed}."
        )
    if not track_id:
        raise ValueError(f"Missing track_id in LX Music reference '{source_ref}'.")
    return lx_source, track_id


def _save_lyrics_asset(
    db_path: Path,
    data_dir: Path,
    *,
    song_id: str,
    song_dir: Path,
    lrc_text: str,
    source_label: str,
) -> str:
    """Persist LRC text to `<song_dir>/lyrics.lrc` and upsert the `lyrics_lrc` asset."""
    lrc_path = song_dir / "lyrics.lrc"
    lrc_path.write_text(lrc_text, encoding="utf-8")
    lrc_rel_path = _relative_to_data_dir(
        lrc_path,
        data_dir,
        fallback=f"songs/{song_id}/lyrics.lrc",
    )
    upsert_asset(
        db_path,
        song_id=song_id,
        asset_type="lyrics_lrc",
        rel_path=lrc_rel_path,
        meta={"source": source_label, "length": len(lrc_text)},
    )
    return lrc_rel_path


def _resolve_song_audio_for_worker(cfg: Settings, song: dict[str, Any]) -> Path:
    """Locate local audio for a song, preferring stereo `source.*`, then `normalized_wav`."""
    song_id = str(song["id"])
    song_dir = cfg.songs_dir / song_id
    if song_dir.is_dir():
        for candidate in sorted(song_dir.glob("source.*")):
            if candidate.is_file() and candidate.suffix.lower() not in {".part", ".ytdl"}:
                return candidate

    wav_asset = get_asset(cfg.db_path, song_id, "normalized_wav")
    if wav_asset is not None:
        wav_path = Path(wav_asset["rel_path"])
        if not wav_path.is_absolute():
            wav_path = cfg.data_dir / wav_path
        if wav_path.is_file():
            return wav_path

    fallback_norm = song_dir / "normalized.wav"
    if fallback_norm.is_file():
        return fallback_norm

    source_ref_raw = song.get("source_ref")
    if isinstance(source_ref_raw, str):
        source_ref = source_ref_raw.strip()
        if source_ref and not source_ref.lower().startswith(("http://", "https://", "lx://")):
            ref_path = Path(source_ref)
            if ref_path.is_file():
                return ref_path
            if not ref_path.is_absolute():
                rel_candidate = cfg.data_dir / ref_path
                if rel_candidate.is_file():
                    return rel_candidate

    raise AudioProcessingError(f"Audio file is not available for song '{song_id}'.")


def _load_cached_rhythm_metadata(
    song_dir: Path,
) -> tuple[float | None, float | None, str | None]:
    """Read cached `(tempo_bpm, beat_offset_sec, time_signature)` from melody or chords JSON."""
    tempo_bpm: float | None = None
    beat_offset_sec: float | None = None
    time_signature: str | None = None

    for filename in ("melody_notes.json", "chords.json"):
        candidate = song_dir / filename
        if not candidate.is_file():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if tempo_bpm is None and payload.get("tempo_bpm") is not None:
            try:
                tempo_bpm = float(payload["tempo_bpm"])
            except (TypeError, ValueError):
                tempo_bpm = None
        if beat_offset_sec is None and payload.get("beat_offset_sec") is not None:
            try:
                beat_offset_sec = float(payload["beat_offset_sec"])
            except (TypeError, ValueError):
                beat_offset_sec = None
        if time_signature is None and payload.get("time_signature"):
            time_signature = str(payload["time_signature"])

    return tempo_bpm, beat_offset_sec, time_signature


def _load_cached_timed_chords(
    cfg: Settings,
    song_id: str,
    song_dir: Path,
) -> list[dict[str, Any]] | None:
    """Load cached timed chord segments from `chords_json` asset or `song_dir/chords.json`."""
    candidates: list[Path] = []
    chords_asset = get_asset(cfg.db_path, song_id, "chords_json")
    if chords_asset is not None:
        cand = Path(chords_asset["rel_path"])
        if not cand.is_absolute():
            cand = cfg.data_dir / cand
        candidates.append(cand)
    candidates.append(song_dir / "chords.json")

    for path in candidates:
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        raw_chords = payload.get("chords") if isinstance(payload, dict) else None
        if isinstance(raw_chords, list):
            return raw_chords
    return None


def _run_instrumental_melody_pipeline(
    context: JobContext,
    *,
    song_id: str,
    song_dir: Path,
    instrumental_path: Path,
    tempo_bpm: float | None = None,
    beat_offset_sec: float | None = None,
    time_signature: str | None = None,
    progress_start: int = 88,
    progress_quantize: int = 95,
) -> dict[str, Any]:
    """Run Basic Pitch polyphonic transcription + Skyline Jianpu extraction on instrumental stem."""
    cfg = context.settings
    song_dir.mkdir(parents=True, exist_ok=True)

    context.report_progress("transcribe_instrumental", progress_start)
    extractor = BasicPitchExtractor(
        model_path=cfg.resolved_basic_pitch_model_path,
        device=cfg.openvino_device,
        intra_op_threads=cfg.onnx_intra_threads,
    )
    try:
        poly_notes, engine_name, provider_name, duration_sec = extractor.transcribe_notes(
            instrumental_path,
        )
    finally:
        close_fn = getattr(extractor, "close", None)
        if callable(close_fn):
            close_fn()
        del extractor
        gc.collect()

    cached_tempo, cached_offset, cached_time_sig = _load_cached_rhythm_metadata(song_dir)
    resolved_tempo = tempo_bpm if tempo_bpm is not None else cached_tempo
    resolved_offset = beat_offset_sec if beat_offset_sec is not None else cached_offset
    resolved_time_sig = time_signature or cached_time_sig or "4/4"

    if resolved_tempo is None:
        beat_info: tuple[float, float] | None = None
        try:
            beat_info = estimate_tempo_and_beat_offset(instrumental_path)
        except (OSError, RuntimeError, ValueError, EngineNotInstalledError):
            beat_info = None
        if beat_info is not None:
            resolved_tempo, est_offset = beat_info
            if resolved_offset is None:
                resolved_offset = est_offset

    if resolved_tempo is None or resolved_tempo <= 0.0:
        resolved_tempo = 100.0
    if resolved_offset is None:
        resolved_offset = 0.0

    context.report_progress("quantize_instrumental", progress_quantize)
    skyline_notes = extract_skyline_melody(
        poly_notes,
        tempo_bpm=resolved_tempo,
        beat_offset_sec=resolved_offset,
        grid_subdivision=16,
    )

    inst_payload = {
        "tempo_bpm": round(float(resolved_tempo), 2),
        "beat_offset_sec": round(float(resolved_offset), 4),
        "time_signature": resolved_time_sig,
        "engine": engine_name,
        "provider": provider_name,
        "duration_sec": round(float(duration_sec), 4),
        "polyphonic_notes": [
            {
                "start_sec": round(float(note.start_sec), 4),
                "end_sec": round(float(note.end_sec), 4),
                "midi": int(note.midi),
                "amplitude": round(float(note.amplitude), 4),
            }
            for note in poly_notes
        ],
        "skyline_notes": [
            {
                "start_sec": round(float(note.start_sec), 4),
                "end_sec": round(float(note.end_sec), 4),
                "midi": int(note.midi),
                "confidence": round(float(note.confidence), 4),
                "beats": round(float(note.beats), 4) if note.beats is not None else None,
                "start_beat": (
                    round(float(note.start_beat), 4) if note.start_beat is not None else None
                ),
            }
            for note in skyline_notes
        ],
    }
    inst_notes_path = song_dir / "instrumental_notes.json"
    inst_notes_path.write_text(
        json.dumps(inst_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    inst_notes_rel = _relative_to_data_dir(
        inst_notes_path,
        cfg.data_dir,
        fallback=f"songs/{song_id}/instrumental_notes.json",
    )
    upsert_asset(
        cfg.db_path,
        song_id=song_id,
        asset_type="instrumental_notes_json",
        rel_path=inst_notes_rel,
        meta={
            "polyphonic_note_count": len(poly_notes),
            "skyline_note_count": len(skyline_notes),
            "note_count": len(skyline_notes),
            "tempo_bpm": round(float(resolved_tempo), 2),
            "beat_offset_sec": round(float(resolved_offset), 4),
            "time_signature": resolved_time_sig,
            "engine": engine_name,
            "provider": provider_name,
        },
    )

    return {
        "song_id": song_id,
        "instrumental_notes_json": inst_notes_rel,
        "polyphonic_note_count": len(poly_notes),
        "skyline_note_count": len(skyline_notes),
        "note_count": len(skyline_notes),
        "tempo_bpm": round(float(resolved_tempo), 2),
        "beat_offset_sec": round(float(resolved_offset), 4),
        "time_signature": resolved_time_sig,
        "engine": engine_name,
        "provider": provider_name,
    }


def _run_vocals_and_melody_pipeline(
    context: JobContext,
    *,
    song_id: str,
    song_dir: Path,
    audio_path: Path,
) -> dict[str, Any]:
    """Run MDX vocal separation, CREPE pitch tracking, and melody quantization."""
    cfg = context.settings
    song_dir.mkdir(parents=True, exist_ok=True)

    context.report_progress("separate_vocals", 20)
    separator = MdxVocalSeparator(
        model_path=cfg.resolved_vocal_sep_model_path,
        device=cfg.openvino_device,
        intra_op_threads=cfg.onnx_intra_threads,
    )
    try:
        sep_res = separator.separate(audio_path, song_dir, save_instrumental=True)
    finally:
        close_fn = getattr(separator, "close", None)
        if callable(close_fn):
            close_fn()
        del separator
        gc.collect()
    vocals_rel = _relative_to_data_dir(
        sep_res.vocals_path,
        cfg.data_dir,
        fallback=f"songs/{song_id}/vocals.wav",
    )
    sep_meta = {
        "duration_sec": round(float(sep_res.duration_sec), 4),
        "sample_rate": int(sep_res.sample_rate),
        "engine": sep_res.engine,
        "provider": sep_res.provider,
        "chunk_count": int(sep_res.chunk_count),
    }
    upsert_asset(
        cfg.db_path,
        song_id=song_id,
        asset_type="stem_vocals",
        rel_path=vocals_rel,
        meta=sep_meta,
    )

    inst_rel: str | None = None
    if sep_res.instrumental_path is not None:
        inst_rel = _relative_to_data_dir(
            sep_res.instrumental_path,
            cfg.data_dir,
            fallback=f"songs/{song_id}/instrumental.wav",
        )
        upsert_asset(
            cfg.db_path,
            song_id=song_id,
            asset_type="stem_instrumental",
            rel_path=inst_rel,
            meta=sep_meta,
        )

    context.report_progress("track_vocal_pitch", 60)
    tracker = CrepePitchTracker(
        model_path=cfg.resolved_crepe_model_path,
        device=cfg.openvino_device,
        intra_op_threads=cfg.onnx_intra_threads,
    )
    contour, pitch_engine, provider_name, pitch_duration_sec = tracker.extract_contour(
        sep_res.vocals_path,
        backend="auto",
    )
    pitch_npy_path = save_pitch_contour(song_dir / "vocal_pitch.npy", contour)
    pitch_rel = _relative_to_data_dir(
        pitch_npy_path,
        cfg.data_dir,
        fallback=f"songs/{song_id}/vocal_pitch.npy",
    )
    frame_count = int(contour.shape[0]) if hasattr(contour, "shape") else len(contour)
    if hasattr(contour, "shape") and frame_count > 0:
        voiced_frame_count = int((contour[:, 1] > 0.0).sum())
    else:
        voiced_frame_count = sum(1 for row in contour if float(row[1]) > 0.0)
    upsert_asset(
        cfg.db_path,
        song_id=song_id,
        asset_type="vocal_pitch_npy",
        rel_path=pitch_rel,
        meta={
            "engine": pitch_engine,
            "provider": provider_name,
            "frame_count": frame_count,
            "voiced_frame_count": voiced_frame_count,
            "duration_sec": round(float(pitch_duration_sec), 4),
        },
    )

    context.report_progress("quantize_melody", 85)
    detail_level = "clean"
    song_detail = get_song_detail(cfg.db_path, song_id)
    song_key_name = (
        str(song_detail["original_key"])
        if song_detail is not None and song_detail.get("original_key")
        else None
    )
    timed_chords = _load_cached_timed_chords(cfg, song_id, song_dir)
    quantized = segment_pitch_contour(
        contour,
        audio_path=sep_res.vocals_path,
        grid_subdivision=16,
        detail_level=detail_level,
        key_name=song_key_name,
        timed_chords=timed_chords,
    )
    time_signature = "4/4"
    melody_payload = {
        "tempo_bpm": quantized.tempo_bpm,
        "beat_offset_sec": quantized.beat_offset_sec,
        "time_signature": time_signature,
        "detail_level": detail_level,
        "pitch_engine": pitch_engine,
        "notes": [
            {
                "start_sec": round(float(note.start_sec), 4),
                "end_sec": round(float(note.end_sec), 4),
                "midi": int(note.midi),
                "raw_midi": round(float(note.raw_midi), 3),
                "confidence": round(float(note.confidence), 4),
                "beats": round(float(note.beats), 4) if note.beats is not None else None,
                "start_beat": (
                    round(float(note.start_beat), 4) if note.start_beat is not None else None
                ),
            }
            for note in quantized.notes
        ],
    }
    melody_path = song_dir / "melody_notes.json"
    melody_path.write_text(
        json.dumps(melody_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    melody_rel = _relative_to_data_dir(
        melody_path,
        cfg.data_dir,
        fallback=f"songs/{song_id}/melody_notes.json",
    )
    upsert_asset(
        cfg.db_path,
        song_id=song_id,
        asset_type="melody_notes_json",
        rel_path=melody_rel,
        meta={
            "note_count": len(quantized.notes),
            "tempo_bpm": quantized.tempo_bpm,
            "beat_offset_sec": quantized.beat_offset_sec,
            "time_signature": time_signature,
            "detail_level": detail_level,
            "pitch_engine": pitch_engine,
        },
    )

    lrc_asset = get_asset(cfg.db_path, song_id, "lyrics_lrc")
    if lrc_asset is not None:
        lrc_meta = dict(lrc_asset.get("meta") or {})
        if not lrc_meta.get("lyric_offset_manual"):
            lrc_path = Path(lrc_asset["rel_path"])
            if not lrc_path.is_absolute():
                lrc_path = cfg.data_dir / lrc_path
            if lrc_path.is_file():
                try:
                    lrc_text = lrc_path.read_text(encoding="utf-8")
                except OSError:
                    lrc_text = ""
                if lrc_text.strip():
                    estimated_offset = estimate_lrc_vocal_offset(
                        lrc_text,
                        vocals_audio_path=sep_res.vocals_path,
                        vocal_pitch_npy=pitch_npy_path,
                    )
                    lrc_meta["lyric_offset_sec"] = estimated_offset
                    lrc_meta["lyric_offset_auto"] = True
                    upsert_asset(
                        cfg.db_path,
                        song_id=song_id,
                        asset_type="lyrics_lrc",
                        rel_path=lrc_asset["rel_path"],
                        meta=lrc_meta,
                    )

    inst_summary: dict[str, Any] | None = None
    if sep_res.instrumental_path is not None and sep_res.instrumental_path.is_file():
        if cfg.resolved_basic_pitch_model_path.is_file():
            inst_summary = _run_instrumental_melody_pipeline(
                context,
                song_id=song_id,
                song_dir=song_dir,
                instrumental_path=sep_res.instrumental_path,
                tempo_bpm=quantized.tempo_bpm,
                beat_offset_sec=quantized.beat_offset_sec,
                time_signature=time_signature,
                progress_start=90,
                progress_quantize=96,
            )
        else:
            logger.warning(
                "Skipping instrumental melody extraction for song %s: Basic Pitch model not found at %s",
                song_id,
                cfg.resolved_basic_pitch_model_path,
            )

    context.report_progress("persist_assets", 100)
    summary: dict[str, Any] = {
        "song_id": song_id,
        "stem_vocals": vocals_rel,
        "stem_instrumental": inst_rel,
        "vocal_pitch_npy": pitch_rel,
        "melody_notes_json": melody_rel,
        "note_count": len(quantized.notes),
        "tempo_bpm": quantized.tempo_bpm,
        "pitch_engine": pitch_engine,
    }
    if inst_summary is not None:
        summary["instrumental_notes_json"] = inst_summary["instrumental_notes_json"]
        summary["instrumental_note_count"] = inst_summary["skyline_note_count"]
    return summary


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
    fetched_lrc: str | None = None
    lx_ref = _parse_lx_source_ref(source_ref)
    if lx_ref is not None:
        lx_source, track_id = lx_ref
        title_hint = payload.get("title")
        downloaded = download_lx_track(
            lx_source,
            track_id,
            settings=context.settings,
            filename_hint=str(title_hint) if isinstance(title_hint, str) else None,
            fetch_lyric=True,
        )
        ext = downloaded.file_path.suffix.lower() or ".mp3"
        dest_audio = song_dir / f"source{ext}"
        if downloaded.file_path.resolve() != dest_audio.resolve():
            shutil.copy2(downloaded.file_path, dest_audio)
        source_path = dest_audio
        if downloaded.lyric_path is not None and downloaded.lyric_path.is_file():
            raw_fetched = downloaded.lyric_path.read_text(encoding="utf-8")
            if raw_fetched.strip():
                fetched_lrc = raw_fetched
    else:
        source_path = resolve_audio_source(source_ref, song_dir)

    raw_payload_lrc = payload.get("lrc_text")
    payload_lrc = (
        raw_payload_lrc
        if isinstance(raw_payload_lrc, str) and raw_payload_lrc.strip()
        else None
    )
    effective_lrc = payload_lrc if payload_lrc is not None else fetched_lrc
    lrc_rel_path: str | None = None
    if effective_lrc is not None:
        lrc_rel_path = _save_lyrics_asset(
            context.settings.db_path,
            context.settings.data_dir,
            song_id=song_id,
            song_dir=song_dir,
            lrc_text=effective_lrc,
            source_label="payload" if payload_lrc is not None else "lx_lyric",
        )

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
    beat_info: tuple[float, float] | None = None
    try:
        beat_info = estimate_tempo_and_beat_offset(normalized_wav)
    except (OSError, RuntimeError, ValueError, EngineNotInstalledError):
        beat_info = None

    context.report_progress("persist_assets", 95)
    key_confidence = round(key_est.confidence, 4)
    duration_sec = round(extraction.duration_sec, 4)
    chords_payload: dict[str, Any] = {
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
    if beat_info is not None:
        tempo_bpm, raw_beat_offset_sec = beat_info
        chords_payload["tempo_bpm"] = tempo_bpm
        chords_payload["beat_offset_sec"] = align_bar_phase_to_chords(
            tempo_bpm,
            raw_beat_offset_sec,
            extraction.segments,
            beats_per_bar=4,
        )
        chords_payload["time_signature"] = "4/4"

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

    result: dict[str, Any] = {
        "song_id": song_id,
        "original_key": key_est.key,
        "key_confidence": key_confidence,
        "engine": extraction.engine,
        "chord_count": len(extraction.segments),
        "duration_sec": duration_sec,
        "chords_asset": chords_rel_path,
    }
    if lrc_rel_path is not None:
        result["lyrics_asset"] = lrc_rel_path

    if payload.get("extract_vocals"):
        vocal_summary = _run_vocals_and_melody_pipeline(
            context,
            song_id=song_id,
            song_dir=song_dir,
            audio_path=source_path,
        )
        result["vocals_and_melody"] = vocal_summary

    return result


def handle_extract_vocals_and_melody(context: JobContext) -> dict[str, Any]:
    """Run on-demand MDX vocal separation, CREPE pitch tracking, and melody quantization."""
    song_id = context.job.get("song_id")
    if not isinstance(song_id, str) or not song_id.strip():
        raise ValueError("extract_vocals_and_melody job requires a non-empty 'song_id'.")

    song = get_song_detail(context.settings.db_path, song_id)
    if song is None:
        raise ValueError(f"Song '{song_id}' not found.")

    audio_path = _resolve_song_audio_for_worker(context.settings, song)
    song_dir = context.settings.songs_dir / song_id
    return _run_vocals_and_melody_pipeline(
        context,
        song_id=song_id,
        song_dir=song_dir,
        audio_path=audio_path,
    )


def handle_extract_instrumental_melody(context: JobContext) -> dict[str, Any]:
    """Extract polyphonic + Skyline instrumental Jianpu from cached stem or full pipeline."""
    song_id = context.job.get("song_id")
    if not isinstance(song_id, str) or not song_id.strip():
        raise ValueError("extract_instrumental_melody job requires a non-empty 'song_id'.")

    cfg = context.settings
    song = get_song_detail(cfg.db_path, song_id)
    if song is None:
        raise ValueError(f"Song '{song_id}' not found.")

    song_dir = cfg.songs_dir / song_id
    inst_asset = get_asset(cfg.db_path, song_id, "stem_instrumental")
    inst_path: Path | None = None
    if inst_asset is not None:
        cand = Path(inst_asset["rel_path"])
        if not cand.is_absolute():
            cand = cfg.data_dir / cand
        if cand.is_file():
            inst_path = cand

    if inst_path is not None:
        result = _run_instrumental_melody_pipeline(
            context,
            song_id=song_id,
            song_dir=song_dir,
            instrumental_path=inst_path,
            progress_start=30,
            progress_quantize=85,
        )
        context.report_progress("persist_assets", 100)
        return result

    audio_path = _resolve_song_audio_for_worker(cfg, song)
    pipeline_result = _run_vocals_and_melody_pipeline(
        context,
        song_id=song_id,
        song_dir=song_dir,
        audio_path=audio_path,
    )
    if "instrumental_notes_json" not in pipeline_result:
        # Fallback if stem_instrumental was just created and BasicPitchExtractor is mocked
        # without an on-disk model file.
        created_inst = get_asset(cfg.db_path, song_id, "stem_instrumental")
        if created_inst is not None:
            cand = Path(created_inst["rel_path"])
            if not cand.is_absolute():
                cand = cfg.data_dir / cand
            if cand.is_file():
                inst_summary = _run_instrumental_melody_pipeline(
                    context,
                    song_id=song_id,
                    song_dir=song_dir,
                    instrumental_path=cand,
                    tempo_bpm=pipeline_result.get("tempo_bpm"),
                    progress_start=92,
                    progress_quantize=97,
                )
                context.report_progress("persist_assets", 100)
                pipeline_result["instrumental_notes_json"] = inst_summary["instrumental_notes_json"]
                pipeline_result["instrumental_note_count"] = inst_summary["skyline_note_count"]
    return pipeline_result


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
        "extract_vocals_and_melody": handle_extract_vocals_and_melody,
        "extract_instrumental_melody": handle_extract_instrumental_melody,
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
            if song_id and job_type == "analyze_audio":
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
