"""FastAPI application factory and /api/v1 routes."""

from __future__ import annotations

import json
import mimetypes
import shutil
import sqlite3
import tempfile
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from fastapi import (
    APIRouter,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse

from rameau import __version__
from rameau.config import Settings, get_settings
from rameau.db import connect, init_db
from rameau.engines import EngineNotInstalledError
from rameau.engines.basic_pitch_ext import PolyphonicNote
from rameau.engines.crepe_pitch import CrepePitchTracker, load_pitch_contour
from rameau.engines.key_align import KeyAligner, VocalAlignmentResult
from rameau.engines.quantizer import NoteEvent, segment_pitch_contour
from rameau.engines.vocal_sep import MdxVocalSeparator
from rameau.schemas import (
    AlignedChordSheetResponse,
    AlignSheetRequest,
    AssetResponse,
    AudioJobCreateRequest,
    BarlineResponse,
    CandidateKeyResponse,
    CapoRecommendationResponse,
    ChordProCreateRequest,
    ChordSegmentResponse,
    ChordVoicingResponse,
    ContourPointResponse,
    HealthResponse,
    InlineChordResponse,
    IntonationHighlightResponse,
    IntonationReportResponse,
    JianpuDetailLevel,
    JianpuExtractResponse,
    JianpuNoteResponse,
    JobCreateResponse,
    JobResponse,
    JobStatus,
    KeySignatureResponse,
    LxSource,
    LyricsOffsetUpdateRequest,
    LyricsUpdateRequest,
    MatchedSegmentResponse,
    MusicDownloadRequest,
    MusicDownloadResponse,
    MusicLyricResponse,
    NoteIntonationResponse,
    PitchBackend,
    RequantizeRequest,
    RequantizeResponse,
    ResolvedTrackUrlResponse,
    SearchSource,
    SheetFormat,
    SheetLineResponse,
    SongChordsResponse,
    SongDeleteResponse,
    SongDetailResponse,
    SongResponse,
    StemName,
    TrackCandidateResponse,
    TrackSearchResponse,
    VocalAlignmentResponse,
    VocalRangeResponse,
    VoicingInstrument,
)
from rameau.services.audio_io import (
    ALLOWED_AUDIO_EXTENSIONS,
    MAX_UPLOAD_BYTES,
    AudioProcessingError,
)
from rameau.services.chord_sheet import (
    AlignedChordSheet,
    align_chords_and_lyrics,
    estimate_lrc_vocal_offset,
    parse_chordpro_to_sheet,
    render_chordpro,
    render_html_sheet,
    render_text_sheet,
)
from rameau.services.chord_voicings import get_chord_voicings
from rameau.services.jianpu import notes_to_jianpu, render_jianpu_text
from rameau.services.jobs import (
    count_jobs_by_status,
    enqueue_job,
    find_active_song_job,
    get_job,
    list_jobs,
)
from rameau.services.music_search import (
    MusicSourceError,
    download_lx_track,
    extract_lyric_texts,
    fetch_lx_lyric,
    open_preview_stream,
    resolve_lx_track_url,
    resolve_youtube_audio_stream_url,
    search_tracks,
)
from rameau.services.music_theory import (
    get_key_signature,
    key_prefers_flats,
    normalize_chord_label,
    parse_key_name,
    transpose_chord,
    transpose_key,
)
from rameau.services.pitch_accuracy import IntonationReport, analyze_intonation_audio
from rameau.services.songs import (
    create_audio_song,
    create_chordpro_song,
    delete_song,
    get_asset,
    get_song_detail,
    list_songs,
    upsert_asset,
)

_UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_MAX_VOCAL_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB

_AUDIO_MIME_FALLBACKS: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
}


def _cleanup_uploaded_file(saved_path: Path, song_dir: Path) -> None:
    """Remove a partially written upload file and its song directory if empty."""
    saved_path.unlink(missing_ok=True)
    try:
        song_dir.rmdir()
    except OSError:
        pass


async def _save_temp_audio_upload(
    upload: UploadFile,
    target_dir: Path,
    stem: str,
    *,
    max_bytes: int = _MAX_VOCAL_UPLOAD_BYTES,
) -> Path:
    """Validate and stream an uploaded audio file into a temporary directory."""
    filename = (upload.filename or "").strip()
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        await upload.close()
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported audio file extension '{ext or '(none)'}'. "
                f"Allowed extensions: {allowed}."
            ),
        )

    saved_path = target_dir / f"{stem}{ext}"
    total_bytes = 0
    try:
        with saved_path.open("wb") as out_file:
            while True:
                chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes."
                        ),
                    )
                out_file.write(chunk)
        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded audio file must not be empty.",
            )
    finally:
        await upload.close()

    return saved_path


def _build_pitch_tracker(cfg: Settings) -> CrepePitchTracker:
    """Construct a lazy CREPE/pyin pitch tracker from runtime settings."""
    return CrepePitchTracker(
        model_path=cfg.resolved_crepe_model_path,
        device=cfg.openvino_device,
        intra_op_threads=cfg.onnx_intra_threads,
    )


def _vocal_alignment_to_response(result: VocalAlignmentResult) -> VocalAlignmentResponse:
    """Convert a VocalAlignmentResult dataclass into its Pydantic response schema."""
    key_signature: KeySignatureResponse | None = None
    if result.target_key:
        try:
            sig = get_key_signature(result.target_key)
            key_signature = KeySignatureResponse(
                count=sig.count,
                type=sig.type,
                accidentals=list(sig.accidentals),
            )
        except ValueError:
            key_signature = None

    return VocalAlignmentResponse(
        mode=result.mode,
        semitone_shift=result.semitone_shift,
        raw_semitone_diff=result.raw_semitone_diff,
        octave_offset=result.octave_offset,
        original_key=result.original_key,
        target_key=result.target_key,
        key_signature=key_signature,
        confidence=result.confidence,
        vocal_range=VocalRangeResponse(
            min_midi=result.vocal_range.min_midi,
            max_midi=result.vocal_range.max_midi,
            median_midi=result.vocal_range.median_midi,
            min_note=result.vocal_range.min_note,
            max_note=result.vocal_range.max_note,
            median_note=result.vocal_range.median_note,
            voiced_duration_sec=result.vocal_range.voiced_duration_sec,
        ),
        matched_segment=(
            MatchedSegmentResponse(
                start_sec=result.matched_segment.start_sec,
                end_sec=result.matched_segment.end_sec,
                distance=result.matched_segment.distance,
            )
            if result.matched_segment is not None
            else None
        ),
        candidate_keys=[
            CandidateKeyResponse(
                key=cand.key,
                confidence=cand.confidence,
                suggested_shift=cand.suggested_shift,
            )
            for cand in result.candidate_keys
        ],
        pitch_engine=result.pitch_engine,
    )


def _intonation_report_to_response(report: IntonationReport) -> IntonationReportResponse:
    """Convert an IntonationReport dataclass into its Pydantic response schema."""
    return IntonationReportResponse(
        mode=report.mode,
        key=report.key,
        jianpu_key_header=report.jianpu_key_header,
        overall_score=report.overall_score,
        in_tune_ratio=report.in_tune_ratio,
        scale_adherence_ratio=report.scale_adherence_ratio,
        mean_abs_cents_error=report.mean_abs_cents_error,
        median_stability_cents=report.median_stability_cents,
        tuning_offset_cents=report.tuning_offset_cents,
        tuning_compensated=report.tuning_compensated,
        pitch_tendency=report.pitch_tendency,
        vocal_range=VocalRangeResponse(
            min_midi=report.vocal_range.min_midi,
            max_midi=report.vocal_range.max_midi,
            median_midi=report.vocal_range.median_midi,
            min_note=report.vocal_range.min_note,
            max_note=report.vocal_range.max_note,
            median_note=report.vocal_range.median_note,
            voiced_duration_sec=report.vocal_range.voiced_duration_sec,
        ),
        semitone_shift=report.semitone_shift,
        octave_offset=report.octave_offset,
        matched_segment=(
            MatchedSegmentResponse(
                start_sec=report.matched_segment.start_sec,
                end_sec=report.matched_segment.end_sec,
                distance=report.matched_segment.distance,
            )
            if report.matched_segment is not None
            else None
        ),
        note_count=report.note_count,
        notes=[
            NoteIntonationResponse(
                start_sec=item.start_sec,
                end_sec=item.end_sec,
                sung_midi=item.sung_midi,
                sung_note=item.sung_note,
                expected_midi=item.expected_midi,
                expected_note=item.expected_note,
                jianpu_degree=item.jianpu_degree,
                cents_error=item.cents_error,
                raw_cents_error=item.raw_cents_error,
                stability_cents=item.stability_cents,
                in_scale=item.in_scale,
                status=item.status,
            )
            for item in report.notes
        ],
        highlights=[
            IntonationHighlightResponse(
                start_sec=hl.start_sec,
                end_sec=hl.end_sec,
                sung_note=hl.sung_note,
                expected_note=hl.expected_note,
                jianpu_degree=hl.jianpu_degree,
                cents_error=hl.cents_error,
                status=hl.status,
                message=hl.message,
            )
            for hl in report.highlights
        ],
        summary=report.summary,
        contour_points=[
            ContourPointResponse(
                time_sec=pt.time_sec,
                sung_midi=pt.sung_midi,
                expected_midi=pt.expected_midi,
                cents_error=pt.cents_error,
            )
            for pt in report.contour_points
        ],
        pitch_engine=report.pitch_engine,
    )


def _resolve_song_audio_path(cfg: Settings, song: dict[str, Any]) -> Path | None:
    """Locate a song's local audio file via source_ref, normalized_wav asset, or source.*."""
    source_ref_raw = song.get("source_ref")
    if isinstance(source_ref_raw, str):
        source_ref = source_ref_raw.strip()
        if source_ref and not source_ref.lower().startswith(("http://", "https://", "lx://")):
            try:
                ref_path = Path(source_ref)
                if ref_path.is_file():
                    return ref_path
                if not ref_path.is_absolute():
                    rel_candidate = cfg.data_dir / ref_path
                    if rel_candidate.is_file():
                        return rel_candidate
            except OSError:
                pass

    song_id = str(song["id"])
    wav_asset = get_asset(cfg.db_path, song_id, "normalized_wav")
    if wav_asset is not None:
        wav_path = Path(wav_asset["rel_path"])
        if not wav_path.is_absolute():
            wav_path = cfg.data_dir / wav_path
        if wav_path.is_file():
            return wav_path

    song_dir = cfg.songs_dir / song_id
    if song_dir.is_dir():
        for candidate in sorted(song_dir.glob("source.*")):
            if candidate.is_file():
                return candidate

    return None


def _resolve_existing_asset_path(
    cfg: Settings, song_id: str, asset_type: str
) -> Path | None:
    """Resolve an existing song asset path on disk, or return None."""
    asset = get_asset(cfg.db_path, song_id, asset_type)
    if asset is None:
        return None
    cand = Path(asset["rel_path"])
    if not cand.is_absolute():
        cand = cfg.data_dir / cand
    return cand if cand.is_file() else None


def _auto_estimate_and_persist_lrc_offset(
    cfg: Settings,
    song_id: str,
    lrc_asset: dict[str, Any],
    lrc_text: str,
    *,
    vocals_audio_path: Path | None,
    vocal_pitch_npy: Path | None,
) -> float:
    """Estimate and persist auto LRC-to-vocal offset into `lyrics_lrc` asset meta."""
    lrc_meta = dict(lrc_asset.get("meta") or {})
    if lrc_meta.get("lyric_offset_manual"):
        try:
            return float(lrc_meta.get("lyric_offset_sec") or 0.0)
        except (TypeError, ValueError):
            return 0.0
    if vocals_audio_path is None and vocal_pitch_npy is None:
        try:
            return float(lrc_meta.get("lyric_offset_sec") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    estimated = estimate_lrc_vocal_offset(
        lrc_text,
        vocals_audio_path=vocals_audio_path,
        vocal_pitch_npy=vocal_pitch_npy,
    )
    lrc_meta["lyric_offset_sec"] = estimated
    lrc_meta["lyric_offset_auto"] = True
    upsert_asset(
        cfg.db_path,
        song_id=song_id,
        asset_type="lyrics_lrc",
        rel_path=lrc_asset["rel_path"],
        meta=lrc_meta,
    )
    return estimated


def _guess_audio_media_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _AUDIO_MIME_FALLBACKS:
        return _AUDIO_MIME_FALLBACKS[ext]
    guessed, _encoding = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def _to_jianpu_note_responses(notes: Sequence[Any]) -> list[JianpuNoteResponse]:
    return [
        JianpuNoteResponse(
            start_sec=note.start_sec,
            end_sec=note.end_sec,
            midi=note.midi,
            degree=note.degree,
            octave_shift=note.octave_shift,
            beats=note.beats,
            text_token=note.text_token,
            source=getattr(note, "source", None),
            cents_offset=getattr(note, "cents_offset", None),
            style_tag=getattr(note, "style_tag", None),
            target_degree=getattr(note, "target_degree", None),
            hint=getattr(note, "hint", None),
        )
        for note in notes
    ]


def _parse_polyphonic_notes(raw_notes: Any) -> list[PolyphonicNote]:
    parsed: list[PolyphonicNote] = []
    for item in raw_notes or []:
        parsed.append(
            PolyphonicNote(
                start_sec=float(item["start_sec"]),
                end_sec=float(item["end_sec"]),
                midi=int(item["midi"]),
                amplitude=float(item.get("amplitude", 0.8)),
            )
        )
    return parsed


def _parse_note_events(raw_notes: Any) -> list[NoteEvent]:
    parsed: list[NoteEvent] = []
    for item in raw_notes or []:
        midi_val = int(item["midi"])
        parsed.append(
            NoteEvent(
                start_sec=float(item["start_sec"]),
                end_sec=float(item["end_sec"]),
                midi=midi_val,
                raw_midi=float(item.get("raw_midi", midi_val)),
                confidence=float(item.get("confidence", 1.0)),
                beats=float(item["beats"]) if item.get("beats") is not None else None,
                start_beat=(
                    float(item["start_beat"])
                    if item.get("start_beat") is not None
                    else None
                ),
            )
        )
    return parsed


def _sheet_to_response(sheet: AlignedChordSheet) -> AlignedChordSheetResponse:
    """Convert an AlignedChordSheet dataclass into its Pydantic response model."""
    key_sig = (
        KeySignatureResponse(
            count=sheet.key_signature.count,
            type=sheet.key_signature.type,
            accidentals=list(sheet.key_signature.accidentals),
        )
        if sheet.key_signature is not None
        else None
    )
    return AlignedChordSheetResponse(
        title=sheet.title,
        artist=sheet.artist,
        original_key=sheet.original_key,
        target_key=sheet.target_key,
        semitone_shift=sheet.semitone_shift,
        capo=sheet.capo,
        play_key=sheet.play_key,
        key_signature=key_sig,
        capo_recommendations=[
            CapoRecommendationResponse(
                capo=rec.capo,
                play_key=rec.play_key,
                open_chord_ratio=rec.open_chord_ratio,
                barre_count=rec.barre_count,
                score=rec.score,
            )
            for rec in sheet.capo_recommendations
        ],
        credits=list(sheet.credits),
        lines=[
            SheetLineResponse(
                kind=line.kind,
                label=line.label,
                start_sec=line.start_sec,
                end_sec=line.end_sec,
                text=line.text,
                chords=[
                    InlineChordResponse(
                        char_index=ic.char_index,
                        chord=ic.chord,
                        original_chord=ic.original_chord,
                        timestamp_sec=ic.timestamp_sec,
                        texture=ic.texture,
                        texture_label=ic.texture_label,
                        texture_detail=ic.texture_detail,
                    )
                    for ic in line.chords
                ],
                jianpu_text=line.jianpu_text,
                jianpu_notes=_to_jianpu_note_responses(line.jianpu_notes),
                instrumental_jianpu_text=line.instrumental_jianpu_text,
                instrumental_jianpu_notes=_to_jianpu_note_responses(
                    line.instrumental_jianpu_notes
                ),
                lead_jianpu_notes=_to_jianpu_note_responses(line.lead_jianpu_notes),
                fill_jianpu_notes=_to_jianpu_note_responses(line.fill_jianpu_notes),
                bass_jianpu_notes=_to_jianpu_note_responses(line.bass_jianpu_notes),
                barlines=[
                    BarlineResponse(
                        time_sec=bar.time_sec,
                        bar_number=bar.bar_number,
                    )
                    for bar in line.barlines
                ],
            )
            for line in sheet.lines
        ],
        has_lyrics=sheet.has_lyrics,
        jianpu_key_header=sheet.jianpu_key_header,
        has_jianpu=sheet.has_jianpu,
        has_instrumental_jianpu=sheet.has_instrumental_jianpu,
        has_bass_jianpu=sheet.has_bass_jianpu,
        has_fill_jianpu=sheet.has_fill_jianpu,
        has_chord_textures=sheet.has_chord_textures,
        instrumental_note_count=sheet.instrumental_note_count,
        tempo_bpm=sheet.tempo_bpm,
        time_signature=sheet.time_signature,
        beat_offset_sec=sheet.beat_offset_sec,
        jianpu_detail_level=(
            sheet.jianpu_detail_level
            if sheet.jianpu_detail_level in {"clean", "detailed"}
            else None
        ),
        lyric_offset_sec=sheet.lyric_offset_sec,
    )


def _render_sheet_response(
    sheet: AlignedChordSheet,
    sheet_format: SheetFormat,
    *,
    audio_src: str | None = None,
) -> AlignedChordSheetResponse | PlainTextResponse | HTMLResponse:
    if sheet_format == "chordpro":
        return PlainTextResponse(
            render_chordpro(sheet),
            media_type="text/plain; charset=utf-8",
        )
    if sheet_format == "text":
        return PlainTextResponse(
            render_text_sheet(sheet),
            media_type="text/plain; charset=utf-8",
        )
    if sheet_format == "html":
        return HTMLResponse(
            render_html_sheet(sheet, audio_src=audio_src),
            media_type="text/html; charset=utf-8",
        )
    return _sheet_to_response(sheet)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI app bound to the given or environment settings."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_dirs()
        init_db(cfg.db_path)
        app.state.settings = cfg
        yield

    app = FastAPI(
        title="Rameau API",
        version=__version__,
        description="Automated audio reverse-engineering, key alignment, and practice backend.",
        lifespan=lifespan,
    )
    app.state.settings = cfg

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    api = APIRouter(prefix="/api/v1")

    @api.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        db_ok = False
        queued_jobs = 0
        try:
            conn = connect(cfg.db_path)
            try:
                conn.execute("SELECT 1").fetchone()
            finally:
                conn.close()
            queued_jobs = count_jobs_by_status(cfg.db_path, "queued")
            db_ok = True
        except sqlite3.Error:
            db_ok = False
        return HealthResponse(
            status="ok" if db_ok else "degraded",
            version=__version__,
            db_ok=db_ok,
            queued_jobs=queued_jobs,
        )

    @api.get("/chords/voicing", response_model=ChordVoicingResponse, tags=["chords"])
    def get_chord_voicing(
        chord: str = Query(..., min_length=1),
        instrument: VoicingInstrument = Query(default="all"),
        include_svg: bool = Query(default=True),
    ) -> ChordVoicingResponse:
        try:
            payload = get_chord_voicings(
                chord,
                instrument=instrument,
                include_svg=include_svg,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        return ChordVoicingResponse(**payload)

    @api.post("/align/vocal", response_model=VocalAlignmentResponse, tags=["alignment"])
    async def align_vocal_standalone(
        vocal_file: UploadFile = File(...),
        reference_file: UploadFile | None = File(default=None),
        original_key: str | None = Form(default=None),
        pitch_backend: PitchBackend = Form(default="auto"),
    ) -> VocalAlignmentResponse:
        try:
            with tempfile.TemporaryDirectory(prefix="rameau_vocal_align_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                vocal_path = await _save_temp_audio_upload(vocal_file, tmp_root, "user_vocal")
                ref_path: Path | None = None
                if reference_file is not None:
                    ref_path = await _save_temp_audio_upload(
                        reference_file,
                        tmp_root,
                        "reference_audio",
                    )

                tracker = _build_pitch_tracker(cfg)
                aligner = KeyAligner()
                try:
                    result = aligner.align_vocal_audio(
                        vocal_path,
                        tracker=tracker,
                        orig_audio_path=ref_path,
                        original_key=original_key,
                        backend=pitch_backend,
                    )
                except (ValueError, AudioProcessingError) as exc:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=str(exc),
                    ) from exc
                except EngineNotInstalledError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=str(exc),
                    ) from exc
                return _vocal_alignment_to_response(result)
        finally:
            await vocal_file.close()
            if reference_file is not None:
                await reference_file.close()

    @api.post(
        "/songs/{song_id}/align-vocal",
        response_model=VocalAlignmentResponse,
        tags=["alignment"],
    )
    async def align_song_vocal(
        song_id: str,
        vocal_file: UploadFile = File(...),
        original_key: str | None = Form(default=None),
        use_song_audio: bool = Form(default=True),
        pitch_backend: PitchBackend = Form(default="auto"),
    ) -> VocalAlignmentResponse:
        try:
            song = get_song_detail(cfg.db_path, song_id)
            if song is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Song '{song_id}' not found.",
                )

            cleaned_req_key = (
                original_key.strip() if original_key and original_key.strip() else None
            )
            song_key_raw = song.get("original_key")
            song_key = str(song_key_raw).strip() if song_key_raw else None
            effective_key = cleaned_req_key or song_key

            orig_pitch_npy: Path | None = None
            pitch_asset = get_asset(cfg.db_path, song_id, "vocal_pitch_npy")
            if pitch_asset is not None:
                candidate_npy = Path(pitch_asset["rel_path"])
                if not candidate_npy.is_absolute():
                    candidate_npy = cfg.data_dir / candidate_npy
                if candidate_npy.is_file():
                    orig_pitch_npy = candidate_npy

            orig_audio_path: Path | None = None
            if orig_pitch_npy is None and use_song_audio:
                orig_audio_path = _resolve_song_audio_path(cfg, song)

            with tempfile.TemporaryDirectory(prefix="rameau_song_align_") as tmp_dir:
                vocal_path = await _save_temp_audio_upload(
                    vocal_file,
                    Path(tmp_dir),
                    "user_vocal",
                )
                tracker = _build_pitch_tracker(cfg)
                aligner = KeyAligner()
                try:
                    result = aligner.align_vocal_audio(
                        vocal_path,
                        tracker=tracker,
                        orig_pitch_npy=orig_pitch_npy,
                        orig_audio_path=orig_audio_path,
                        original_key=effective_key,
                        backend=pitch_backend,
                    )
                except (ValueError, AudioProcessingError) as exc:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=str(exc),
                    ) from exc
                except EngineNotInstalledError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=str(exc),
                    ) from exc
                return _vocal_alignment_to_response(result)
        finally:
            await vocal_file.close()

    @api.post(
        "/analyze/intonation",
        response_model=IntonationReportResponse,
        tags=["alignment"],
    )
    async def analyze_intonation_standalone(
        vocal_file: UploadFile = File(...),
        reference_file: UploadFile | None = File(default=None),
        key: str | None = Form(default=None),
        original_key: str | None = Form(default=None),
        compensate_tuning: bool | None = Form(default=None),
        include_contour: bool = Form(default=True),
        pitch_backend: PitchBackend = Form(default="auto"),
    ) -> IntonationReportResponse:
        try:
            with tempfile.TemporaryDirectory(prefix="rameau_intonation_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                vocal_path = await _save_temp_audio_upload(vocal_file, tmp_root, "user_vocal")
                ref_path: Path | None = None
                if reference_file is not None:
                    ref_path = await _save_temp_audio_upload(
                        reference_file,
                        tmp_root,
                        "reference_audio",
                    )

                tracker = _build_pitch_tracker(cfg)
                try:
                    report = analyze_intonation_audio(
                        vocal_path,
                        tracker=tracker,
                        key=key,
                        orig_audio_path=ref_path,
                        original_key=original_key,
                        compensate_tuning=compensate_tuning,
                        include_contour=include_contour,
                        backend=pitch_backend,
                    )
                except (ValueError, AudioProcessingError) as exc:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        detail=str(exc),
                    ) from exc
                except EngineNotInstalledError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=str(exc),
                    ) from exc
                return _intonation_report_to_response(report)
        finally:
            await vocal_file.close()
            if reference_file is not None:
                await reference_file.close()

    @api.post(
        "/songs/{song_id}/analyze-intonation",
        response_model=IntonationReportResponse,
        tags=["alignment"],
    )
    async def analyze_song_intonation(
        song_id: str,
        vocal_file: UploadFile = File(...),
        key: str | None = Form(default=None),
        original_key: str | None = Form(default=None),
        compensate_tuning: bool | None = Form(default=None),
        include_contour: bool = Form(default=True),
        use_song_audio: bool = Form(default=True),
        pitch_backend: PitchBackend = Form(default="auto"),
    ) -> IntonationReportResponse:
        try:
            song = get_song_detail(cfg.db_path, song_id)
            if song is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Song '{song_id}' not found.",
                )

            cleaned_req_key = (
                original_key.strip() if original_key and original_key.strip() else None
            )
            song_key_raw = song.get("original_key")
            song_key = str(song_key_raw).strip() if song_key_raw else None
            effective_orig_key = cleaned_req_key or song_key

            orig_pitch_npy: Path | None = None
            pitch_asset = get_asset(cfg.db_path, song_id, "vocal_pitch_npy")
            if pitch_asset is not None:
                candidate_npy = Path(pitch_asset["rel_path"])
                if not candidate_npy.is_absolute():
                    candidate_npy = cfg.data_dir / candidate_npy
                if candidate_npy.is_file():
                    orig_pitch_npy = candidate_npy

            orig_audio_path: Path | None = None
            if orig_pitch_npy is None and use_song_audio:
                orig_audio_path = _resolve_song_audio_path(cfg, song)

            with tempfile.TemporaryDirectory(prefix="rameau_song_intonation_") as tmp_dir:
                vocal_path = await _save_temp_audio_upload(
                    vocal_file,
                    Path(tmp_dir),
                    "user_vocal",
                )
                tracker = _build_pitch_tracker(cfg)
                try:
                    report = analyze_intonation_audio(
                        vocal_path,
                        tracker=tracker,
                        key=key,
                        orig_pitch_npy=orig_pitch_npy,
                        orig_audio_path=orig_audio_path,
                        original_key=effective_orig_key,
                        compensate_tuning=compensate_tuning,
                        include_contour=include_contour,
                        backend=pitch_backend,
                    )
                except (ValueError, AudioProcessingError) as exc:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        detail=str(exc),
                    ) from exc
                except EngineNotInstalledError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=str(exc),
                    ) from exc
                return _intonation_report_to_response(report)
        finally:
            await vocal_file.close()

    @api.post("/melody/jianpu", response_model=JianpuExtractResponse, tags=["melody"])
    async def extract_melody_jianpu(
        audio_file: UploadFile = File(...),
        key: str | None = Form(default=None),
        separate_vocals: bool = Form(default=False),
        grid_subdivision: int = Form(default=8, ge=4, le=16),
        pitch_backend: PitchBackend = Form(default="auto"),
    ) -> JianpuExtractResponse:
        try:
            cleaned_key = key.strip() if key and key.strip() else None
            if cleaned_key is not None:
                try:
                    parse_key_name(cleaned_key)
                except ValueError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=str(exc),
                    ) from exc

            with tempfile.TemporaryDirectory(prefix="rameau_melody_jianpu_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                src_path = await _save_temp_audio_upload(
                    audio_file,
                    tmp_root,
                    "melody_input",
                    max_bytes=MAX_UPLOAD_BYTES,
                )

                try:
                    if separate_vocals:
                        separator = MdxVocalSeparator(
                            model_path=cfg.resolved_vocal_sep_model_path,
                            device=cfg.openvino_device,
                            intra_op_threads=cfg.onnx_intra_threads,
                        )
                        try:
                            sep_res = separator.separate(
                                src_path,
                                tmp_root,
                                save_instrumental=False,
                            )
                        finally:
                            close_fn = getattr(separator, "close", None)
                            if callable(close_fn):
                                close_fn()
                        target_audio = sep_res.vocals_path
                    else:
                        target_audio = src_path

                    tracker = _build_pitch_tracker(cfg)
                    contour, engine_name, _provider, _dur = tracker.extract_contour(
                        target_audio,
                        backend=pitch_backend,
                    )
                    quantized = segment_pitch_contour(
                        contour,
                        audio_path=target_audio,
                        grid_subdivision=grid_subdivision,
                        key_name=cleaned_key,
                    )
                    if not quantized.notes:
                        raise ValueError(
                            "No voiced melody notes detected in the uploaded audio."
                        )

                    if cleaned_key is not None:
                        resolved_key = cleaned_key
                    else:
                        try:
                            align_res = KeyAligner().align_user_vocal(contour)
                            resolved_key = align_res.target_key or "C Major"
                        except ValueError:
                            resolved_key = "C Major"

                    score = notes_to_jianpu(
                        quantized.notes,
                        key=resolved_key,
                        tempo_bpm=quantized.tempo_bpm,
                    )
                    rendered_text = render_jianpu_text(score)
                except (ValueError, AudioProcessingError) as exc:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=str(exc),
                    ) from exc
                except EngineNotInstalledError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=str(exc),
                    ) from exc

                return JianpuExtractResponse(
                    key=score.key,
                    jianpu_key_header=score.jianpu_key_header,
                    tempo_bpm=score.tempo_bpm,
                    time_signature=score.time_signature,
                    note_count=len(score.notes),
                    jianpu_text=rendered_text,
                    notes=_to_jianpu_note_responses(score.notes),
                    vocal_separated=separate_vocals,
                    pitch_engine=engine_name,
                )
        finally:
            await audio_file.close()

    @api.get("/songs", response_model=list[SongResponse], tags=["songs"])
    def get_songs(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> list[SongResponse]:
        return [SongResponse(**row) for row in list_songs(cfg.db_path, limit=limit, offset=offset)]

    @api.get("/songs/{song_id}", response_model=SongDetailResponse, tags=["songs"])
    def get_song(song_id: str) -> SongDetailResponse:
        detail = get_song_detail(cfg.db_path, song_id)
        if detail is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Song '{song_id}' not found.",
            )
        return SongDetailResponse(**detail)

    @api.get("/songs/{song_id}/audio", tags=["songs"])
    def get_song_audio(song_id: str) -> FileResponse:
        song = get_song_detail(cfg.db_path, song_id)
        if song is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Song '{song_id}' not found.",
            )

        audio_path = _resolve_song_audio_path(cfg, song)
        if audio_path is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Audio file is not available for song '{song_id}'.",
            )

        return FileResponse(
            audio_path,
            media_type=_guess_audio_media_type(audio_path),
            filename=audio_path.name,
        )

    @api.post(
        "/songs/{song_id}/extract-vocals",
        response_model=JobResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["songs"],
    )
    def trigger_extract_vocals(song_id: str) -> JobResponse:
        song = get_song_detail(cfg.db_path, song_id)
        if song is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Song '{song_id}' not found.",
            )

        audio_path = _resolve_song_audio_path(cfg, song)
        if audio_path is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Local audio is not available for song '{song_id}'.",
            )

        existing = find_active_song_job(cfg.db_path, song_id, "extract_vocals_and_melody")
        if existing is not None:
            return JobResponse(**existing)

        job = enqueue_job(
            cfg.db_path,
            job_type="extract_vocals_and_melody",
            song_id=song_id,
            payload={"audio_path": str(audio_path)},
        )
        return JobResponse(**job)

    @api.post(
        "/songs/{song_id}/extract-instrumental",
        response_model=JobResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["songs"],
    )
    def trigger_extract_instrumental(song_id: str) -> JobResponse:
        song = get_song_detail(cfg.db_path, song_id)
        if song is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Song '{song_id}' not found.",
            )

        if song.get("source_type") != "audio":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Instrumental extraction is only supported for audio songs (got '{song.get('source_type')}').",
            )

        inst_stem_path = _resolve_existing_asset_path(cfg, song_id, "stem_instrumental")
        audio_path = _resolve_song_audio_path(cfg, song)
        if inst_stem_path is None and audio_path is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Local audio is not available for song '{song_id}'.",
            )

        if not cfg.resolved_basic_pitch_model_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    f"Basic Pitch ONNX model not found at "
                    f"'{cfg.resolved_basic_pitch_model_path}'."
                ),
            )

        existing_inst = find_active_song_job(
            cfg.db_path, song_id, "extract_instrumental_melody"
        )
        if existing_inst is not None:
            return JobResponse(**existing_inst)

        existing_vocals = find_active_song_job(
            cfg.db_path, song_id, "extract_vocals_and_melody"
        )
        if existing_vocals is not None:
            return JobResponse(**existing_vocals)

        job_payload: dict[str, Any] = {}
        if audio_path is not None:
            job_payload["audio_path"] = str(audio_path)
        job = enqueue_job(
            cfg.db_path,
            job_type="extract_instrumental_melody",
            song_id=song_id,
            payload=job_payload,
        )
        return JobResponse(**job)

    @api.post(
        "/songs/{song_id}/requantize",
        response_model=RequantizeResponse,
        tags=["songs"],
    )
    def requantize_song_melody(
        song_id: str,
        detail_level: JianpuDetailLevel | None = Query(default=None),
        payload: RequantizeRequest | None = None,
    ) -> RequantizeResponse:
        song = get_song_detail(cfg.db_path, song_id)
        if song is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Song '{song_id}' not found.",
            )

        pitch_asset = get_asset(cfg.db_path, song_id, "vocal_pitch_npy")
        if pitch_asset is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Vocal pitch contour is not available for song '{song_id}'.",
            )
        pitch_path = Path(pitch_asset["rel_path"])
        if not pitch_path.is_absolute():
            pitch_path = cfg.data_dir / pitch_path
        if not pitch_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Vocal pitch contour file is missing on disk for song '{song_id}'.",
            )

        resolved_detail: JianpuDetailLevel = (
            detail_level
            if detail_level is not None
            else (payload.detail_level if payload is not None else "clean")
        )

        # Locate stem_vocals (preferred) or normalized_wav / song audio for RMS & beat cues.
        audio_path: Path | None = None
        for asset_type in ("stem_vocals", "normalized_wav"):
            asset = get_asset(cfg.db_path, song_id, asset_type)
            if asset is not None:
                cand = Path(asset["rel_path"])
                if not cand.is_absolute():
                    cand = cfg.data_dir / cand
                if cand.is_file():
                    audio_path = cand
                    break
        if audio_path is None:
            audio_path = _resolve_song_audio_path(cfg, song)

        song_dir = cfg.songs_dir / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        melody_path = song_dir / "melody_notes.json"

        pitch_engine = str((pitch_asset.get("meta") or {}).get("engine") or "crepe_onnx")
        time_signature = "4/4"
        cached_tempo_bpm: float | None = None
        cached_beat_offset: float | None = None
        if melody_path.is_file():
            try:
                existing_melody = json.loads(melody_path.read_text(encoding="utf-8"))
                if existing_melody.get("pitch_engine"):
                    pitch_engine = str(existing_melody["pitch_engine"])
                if existing_melody.get("time_signature"):
                    time_signature = str(existing_melody["time_signature"])
                if existing_melody.get("tempo_bpm") is not None:
                    cached_tempo_bpm = float(existing_melody["tempo_bpm"])
                if existing_melody.get("beat_offset_sec") is not None:
                    cached_beat_offset = float(existing_melody["beat_offset_sec"])
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass

        song_key_name = str(song["original_key"]) if song.get("original_key") else None
        timed_chords: list[dict[str, Any]] | None = None
        chords_candidates: list[Path] = []
        chords_asset = get_asset(cfg.db_path, song_id, "chords_json")
        if chords_asset is not None:
            ch_cand = Path(chords_asset["rel_path"])
            if not ch_cand.is_absolute():
                ch_cand = cfg.data_dir / ch_cand
            chords_candidates.append(ch_cand)
        chords_candidates.append(song_dir / "chords.json")
        for chords_cand in chords_candidates:
            if not chords_cand.is_file():
                continue
            try:
                chords_payload = json.loads(chords_cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            raw_chords = (
                chords_payload.get("chords") if isinstance(chords_payload, dict) else None
            )
            if isinstance(raw_chords, list):
                timed_chords = raw_chords
                break

        try:
            contour = load_pitch_contour(pitch_path)
            quantized = segment_pitch_contour(
                contour,
                audio_path=audio_path,
                tempo_bpm=cached_tempo_bpm,
                grid_subdivision=16,
                detail_level=resolved_detail,
                key_name=song_key_name,
                timed_chords=timed_chords,
            )
        except EngineNotInstalledError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

        resolved_beat_offset = (
            cached_beat_offset
            if (cached_tempo_bpm is not None and cached_beat_offset is not None)
            else quantized.beat_offset_sec
        )

        melody_payload = {
            "tempo_bpm": quantized.tempo_bpm,
            "beat_offset_sec": resolved_beat_offset,
            "time_signature": time_signature,
            "detail_level": resolved_detail,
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
        melody_path.write_text(
            json.dumps(melody_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        try:
            melody_rel = melody_path.resolve().relative_to(cfg.data_dir.resolve()).as_posix()
        except ValueError:
            melody_rel = f"songs/{song_id}/melody_notes.json"

        upsert_asset(
            cfg.db_path,
            song_id=song_id,
            asset_type="melody_notes_json",
            rel_path=melody_rel,
            meta={
                "note_count": len(quantized.notes),
                "tempo_bpm": quantized.tempo_bpm,
                "beat_offset_sec": resolved_beat_offset,
                "time_signature": time_signature,
                "detail_level": resolved_detail,
                "pitch_engine": pitch_engine,
            },
        )

        lrc_asset = get_asset(cfg.db_path, song_id, "lyrics_lrc")
        if lrc_asset is not None and not (lrc_asset.get("meta") or {}).get(
            "lyric_offset_manual"
        ):
            lrc_path = Path(lrc_asset["rel_path"])
            if not lrc_path.is_absolute():
                lrc_path = cfg.data_dir / lrc_path
            if lrc_path.is_file():
                try:
                    lrc_text = lrc_path.read_text(encoding="utf-8")
                except OSError:
                    lrc_text = ""
                if lrc_text.strip():
                    stem_vocals_path = _resolve_existing_asset_path(
                        cfg, song_id, "stem_vocals"
                    )
                    _auto_estimate_and_persist_lrc_offset(
                        cfg,
                        song_id,
                        lrc_asset,
                        lrc_text,
                        vocals_audio_path=stem_vocals_path,
                        vocal_pitch_npy=pitch_path,
                    )

        return RequantizeResponse(
            song_id=song_id,
            detail_level=resolved_detail,
            note_count=len(quantized.notes),
            tempo_bpm=quantized.tempo_bpm,
            beat_offset_sec=quantized.beat_offset_sec,
            time_signature=time_signature,
        )

    @api.get("/songs/{song_id}/stems/{stem}", tags=["songs"])
    def get_song_stem(song_id: str, stem: StemName) -> FileResponse:
        song = get_song_detail(cfg.db_path, song_id)
        if song is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Song '{song_id}' not found.",
            )

        stem_path: Path | None = None
        if stem == "mix":
            stem_path = _resolve_song_audio_path(cfg, song)
        else:
            asset_type = "stem_vocals" if stem == "vocals" else "stem_instrumental"
            asset = get_asset(cfg.db_path, song_id, asset_type)
            if asset is not None:
                candidate = Path(asset["rel_path"])
                if not candidate.is_absolute():
                    candidate = cfg.data_dir / candidate
                if candidate.is_file():
                    stem_path = candidate

        if stem_path is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Stem '{stem}' is not available for song '{song_id}'.",
            )

        return FileResponse(
            stem_path,
            media_type=_guess_audio_media_type(stem_path),
            filename=stem_path.name,
        )

    @api.put("/songs/{song_id}/lyrics", response_model=AssetResponse, tags=["songs"])
    def update_song_lyrics(song_id: str, payload: LyricsUpdateRequest) -> AssetResponse:
        song = get_song_detail(cfg.db_path, song_id)
        if song is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Song '{song_id}' not found.",
            )

        song_dir = cfg.songs_dir / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        lrc_path = song_dir / "lyrics.lrc"
        lrc_path.write_text(payload.lrc_text, encoding="utf-8")
        try:
            rel_path = lrc_path.resolve().relative_to(cfg.data_dir.resolve()).as_posix()
        except ValueError:
            rel_path = f"songs/{song_id}/lyrics.lrc"

        lrc_meta: dict[str, Any] = {
            "source": "manual_edit",
            "length": len(payload.lrc_text),
        }
        if payload.lyric_offset_sec is not None:
            lrc_meta["lyric_offset_sec"] = round(float(payload.lyric_offset_sec), 3)
            lrc_meta["lyric_offset_manual"] = True
        elif payload.lrc_text.strip():
            stem_vocals_path = _resolve_existing_asset_path(
                cfg, song_id, "stem_vocals"
            )
            pitch_path = _resolve_existing_asset_path(
                cfg, song_id, "vocal_pitch_npy"
            )
            if stem_vocals_path is not None or pitch_path is not None:
                lrc_meta["lyric_offset_sec"] = estimate_lrc_vocal_offset(
                    payload.lrc_text,
                    vocals_audio_path=stem_vocals_path,
                    vocal_pitch_npy=pitch_path,
                )
                lrc_meta["lyric_offset_auto"] = True

        asset = upsert_asset(
            cfg.db_path,
            song_id=song_id,
            asset_type="lyrics_lrc",
            rel_path=rel_path,
            meta=lrc_meta,
        )
        return AssetResponse(**asset)

    @api.patch("/songs/{song_id}/lyrics-offset", response_model=AssetResponse, tags=["songs"])
    def update_song_lyrics_offset(
        song_id: str,
        payload: LyricsOffsetUpdateRequest,
    ) -> AssetResponse:
        song = get_song_detail(cfg.db_path, song_id)
        if song is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Song '{song_id}' not found.",
            )

        lrc_asset = get_asset(cfg.db_path, song_id, "lyrics_lrc")
        if lrc_asset is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Lyrics are not available for song '{song_id}'.",
            )

        meta = dict(lrc_asset.get("meta") or {})
        meta["lyric_offset_sec"] = round(float(payload.lyric_offset_sec), 3)
        meta["lyric_offset_manual"] = bool(payload.manual)
        asset = upsert_asset(
            cfg.db_path,
            song_id=song_id,
            asset_type="lyrics_lrc",
            rel_path=lrc_asset["rel_path"],
            meta=meta,
        )
        return AssetResponse(**asset)

    @api.delete("/songs/{song_id}", response_model=SongDeleteResponse, tags=["songs"])
    def remove_song(song_id: str) -> SongDeleteResponse:
        deleted = delete_song(cfg.db_path, song_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Song '{song_id}' not found.",
            )

        song_dir = (cfg.songs_dir / song_id).resolve()
        songs_root = cfg.songs_dir.resolve()
        if song_dir.parent == songs_root and song_dir.exists():
            shutil.rmtree(song_dir, ignore_errors=True)

        return SongDeleteResponse(deleted=song_id)

    @api.get("/songs/{song_id}/chords", response_model=SongChordsResponse, tags=["songs"])
    def get_song_chords(
        song_id: str,
        semitone_shift: int = Query(default=0, ge=-12, le=12),
    ) -> SongChordsResponse:
        song = get_song_detail(cfg.db_path, song_id)
        if song is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Song '{song_id}' not found.",
            )

        asset = get_asset(cfg.db_path, song_id, "chords_json")
        if asset is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Chord analysis is not available for song '{song_id}' "
                    f"(current status: '{song['status']}')."
                ),
            )

        chords_path = Path(asset["rel_path"])
        if not chords_path.is_absolute():
            chords_path = cfg.data_dir / chords_path
        if not chords_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Chord analysis artifact is missing on disk for song '{song_id}' "
                    f"(current status: '{song['status']}')."
                ),
            )

        try:
            payload = json.loads(chords_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to read chords artifact for song '{song_id}': {exc}",
            ) from exc

        original_key_raw = payload.get("original_key") or song.get("original_key")
        original_key = str(original_key_raw).strip() if original_key_raw else None

        target_key: str | None = None
        key_signature: KeySignatureResponse | None = None
        prefer_flats = False
        if original_key:
            try:
                target_key = transpose_key(original_key, semitone_shift)
                sig = get_key_signature(target_key)
                key_signature = KeySignatureResponse(
                    count=sig.count,
                    type=sig.type,
                    accidentals=sig.accidentals,
                )
                prefer_flats = key_prefers_flats(target_key)
            except ValueError:
                target_key = original_key

        chords: list[ChordSegmentResponse] = []
        for item in payload.get("chords") or []:
            original_chord = normalize_chord_label(str(item["chord"]))
            transposed_chord = transpose_chord(
                original_chord,
                semitone_shift,
                prefer_flats=prefer_flats,
            )
            raw_conf = item.get("confidence")
            chords.append(
                ChordSegmentResponse(
                    start_sec=float(item["start_sec"]),
                    end_sec=float(item["end_sec"]),
                    chord=transposed_chord,
                    original_chord=original_chord,
                    confidence=float(raw_conf) if raw_conf is not None else None,
                )
            )

        raw_duration = payload.get("duration_sec")
        engine_raw = payload.get("engine")
        return SongChordsResponse(
            song_id=song_id,
            title=song["title"],
            original_key=original_key,
            target_key=target_key,
            semitone_shift=semitone_shift,
            key_signature=key_signature,
            duration_sec=float(raw_duration) if raw_duration is not None else None,
            engine=str(engine_raw) if engine_raw is not None else None,
            chords=chords,
        )

    @api.post("/sheets/align", response_model=None, tags=["sheets"])
    def align_sheet(
        payload: AlignSheetRequest,
    ) -> AlignedChordSheetResponse | PlainTextResponse | HTMLResponse:
        try:
            sheet = align_chords_and_lyrics(
                [item.model_dump() for item in payload.chords],
                payload.lrc_text,
                title=payload.title,
                artist=payload.artist,
                original_key=payload.original_key,
                semitone_shift=payload.semitone_shift,
                capo=payload.capo,
                duration_sec=payload.duration_sec,
                line_start_snap_sec=payload.line_start_snap_sec,
                lyric_offset_sec=payload.lyric_offset_sec,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        return _render_sheet_response(
            sheet,
            payload.format,
            audio_src=payload.audio_src if payload.format == "html" else None,
        )

    @api.get("/songs/{song_id}/sheet", response_model=None, tags=["sheets"])
    def get_song_sheet(
        song_id: str,
        semitone_shift: int = Query(default=0, ge=-12, le=12),
        capo: int = Query(default=0, ge=0, le=7),
        line_start_snap_sec: float = Query(default=0.12, ge=0.0, le=0.5),
        lyric_offset_sec: float | None = Query(default=None, ge=-15.0, le=15.0),
        sheet_format: SheetFormat = Query(default="json", alias="format"),
    ) -> AlignedChordSheetResponse | PlainTextResponse | HTMLResponse:
        song = get_song_detail(cfg.db_path, song_id)
        if song is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Song '{song_id}' not found.",
            )

        if song["source_type"] == "chordpro":
            sheet = parse_chordpro_to_sheet(
                song.get("chordpro_text") or "",
                title=song["title"],
                artist=song.get("artist"),
                original_key=song.get("original_key"),
                semitone_shift=semitone_shift,
                capo=capo,
            )
            return _render_sheet_response(sheet, sheet_format, audio_src=None)

        chords_asset = get_asset(cfg.db_path, song_id, "chords_json")
        if chords_asset is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Chord analysis is not available for song '{song_id}' "
                    f"(current status: '{song['status']}')."
                ),
            )

        chords_path = Path(chords_asset["rel_path"])
        if not chords_path.is_absolute():
            chords_path = cfg.data_dir / chords_path
        if not chords_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Chord analysis artifact is missing on disk for song '{song_id}' "
                    f"(current status: '{song['status']}')."
                ),
            )

        try:
            payload = json.loads(chords_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to read chords artifact for song '{song_id}': {exc}",
            ) from exc

        lrc_text: str | None = None
        lrc_asset = get_asset(cfg.db_path, song_id, "lyrics_lrc")
        if lrc_asset is not None:
            lrc_path = Path(lrc_asset["rel_path"])
            if not lrc_path.is_absolute():
                lrc_path = cfg.data_dir / lrc_path
            if lrc_path.is_file():
                try:
                    lrc_text = lrc_path.read_text(encoding="utf-8")
                except OSError:
                    lrc_text = None

        melody_notes: list[NoteEvent] | None = None
        tempo_bpm: float | None = None
        beat_offset_sec: float | None = None
        time_signature: str | None = None
        jianpu_detail_level: str | None = None

        raw_chord_tempo = payload.get("tempo_bpm")
        if raw_chord_tempo is not None:
            try:
                tempo_bpm = float(raw_chord_tempo)
            except (TypeError, ValueError):
                tempo_bpm = None
        raw_chord_offset = payload.get("beat_offset_sec")
        if raw_chord_offset is not None:
            try:
                beat_offset_sec = float(raw_chord_offset)
            except (TypeError, ValueError):
                beat_offset_sec = None
        if payload.get("time_signature"):
            time_signature = str(payload["time_signature"])

        melody_asset = get_asset(cfg.db_path, song_id, "melody_notes_json")
        if melody_asset is not None:
            melody_path = Path(melody_asset["rel_path"])
            if not melody_path.is_absolute():
                melody_path = cfg.data_dir / melody_path
            if melody_path.is_file():
                try:
                    melody_payload = json.loads(melody_path.read_text(encoding="utf-8"))
                    raw_tempo = melody_payload.get("tempo_bpm")
                    if raw_tempo is not None:
                        tempo_bpm = float(raw_tempo)
                    raw_offset = melody_payload.get("beat_offset_sec")
                    if raw_offset is not None:
                        beat_offset_sec = float(raw_offset)
                    if melody_payload.get("time_signature"):
                        time_signature = str(melody_payload["time_signature"])
                    if melody_payload.get("detail_level") in {"clean", "detailed"}:
                        jianpu_detail_level = str(melody_payload["detail_level"])
                    parsed_notes = _parse_note_events(melody_payload.get("notes"))
                    if parsed_notes:
                        melody_notes = parsed_notes
                        if jianpu_detail_level is None:
                            jianpu_detail_level = "clean"
                except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                    melody_notes = None

        instrumental_melody_notes: list[NoteEvent] | None = None
        polyphonic_notes: list[PolyphonicNote] | None = None
        inst_notes_path = _resolve_existing_asset_path(
            cfg, song_id, "instrumental_notes_json"
        )
        if inst_notes_path is not None:
            try:
                inst_payload = json.loads(inst_notes_path.read_text(encoding="utf-8"))
                if tempo_bpm is None and inst_payload.get("tempo_bpm") is not None:
                    tempo_bpm = float(inst_payload["tempo_bpm"])
                if beat_offset_sec is None and inst_payload.get("beat_offset_sec") is not None:
                    beat_offset_sec = float(inst_payload["beat_offset_sec"])
                if time_signature is None and inst_payload.get("time_signature"):
                    time_signature = str(inst_payload["time_signature"])
                parsed_inst = _parse_note_events(inst_payload.get("skyline_notes"))
                if parsed_inst:
                    instrumental_melody_notes = parsed_inst
                parsed_poly = _parse_polyphonic_notes(inst_payload.get("polyphonic_notes"))
                if parsed_poly:
                    polyphonic_notes = parsed_poly
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                instrumental_melody_notes = None
                polyphonic_notes = None

        effective_lyric_offset = 0.0
        if lyric_offset_sec is not None:
            effective_lyric_offset = float(lyric_offset_sec)
        elif lrc_asset is not None and lrc_text:
            lrc_meta = dict(lrc_asset.get("meta") or {})
            raw_lrc_offset = lrc_meta.get("lyric_offset_sec")
            if raw_lrc_offset is not None:
                try:
                    effective_lyric_offset = float(raw_lrc_offset)
                except (TypeError, ValueError):
                    effective_lyric_offset = 0.0
            elif not lrc_meta.get("lyric_offset_manual") and not lrc_meta.get(
                "lyric_offset_auto"
            ):
                stem_vocals_path = _resolve_existing_asset_path(
                    cfg, song_id, "stem_vocals"
                )
                pitch_path = _resolve_existing_asset_path(
                    cfg, song_id, "vocal_pitch_npy"
                )
                if stem_vocals_path is not None or pitch_path is not None:
                    effective_lyric_offset = _auto_estimate_and_persist_lrc_offset(
                        cfg,
                        song_id,
                        lrc_asset,
                        lrc_text,
                        vocals_audio_path=stem_vocals_path,
                        vocal_pitch_npy=pitch_path,
                    )

        original_key_raw = payload.get("original_key") or song.get("original_key")
        original_key = str(original_key_raw).strip() if original_key_raw else None
        raw_duration = payload.get("duration_sec")

        sheet = align_chords_and_lyrics(
            payload.get("chords") or [],
            lrc_text,
            title=song["title"],
            artist=song.get("artist"),
            original_key=original_key,
            semitone_shift=semitone_shift,
            capo=capo,
            duration_sec=float(raw_duration) if raw_duration is not None else None,
            line_start_snap_sec=line_start_snap_sec,
            melody_notes=melody_notes,
            instrumental_melody_notes=instrumental_melody_notes,
            polyphonic_notes=polyphonic_notes,
            tempo_bpm=tempo_bpm,
            beat_offset_sec=beat_offset_sec,
            time_signature=time_signature or "4/4",
            jianpu_detail_level=jianpu_detail_level,
            lyric_offset_sec=effective_lyric_offset,
        )

        audio_src: str | None = None
        if sheet_format == "html" and _resolve_song_audio_path(cfg, song) is not None:
            audio_src = f"/api/v1/songs/{song_id}/audio"

        return _render_sheet_response(sheet, sheet_format, audio_src=audio_src)

    @api.post(
        "/songs/from-chordpro",
        response_model=SongResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["songs"],
    )
    def create_song_from_chordpro(payload: ChordProCreateRequest) -> SongResponse:
        try:
            song = create_chordpro_song(
                cfg.db_path,
                title=payload.title,
                artist=payload.artist,
                original_key=payload.original_key,
                chordpro_text=payload.chordpro_text,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        return SongResponse(**song)

    @api.post(
        "/songs/from-audio",
        response_model=JobCreateResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["songs"],
    )
    def create_song_from_audio(payload: AudioJobCreateRequest) -> JobCreateResponse:
        song, job = create_audio_song(
            cfg.db_path,
            title=payload.title,
            artist=payload.artist,
            source_ref=payload.source_ref,
            job_type=payload.job_type,
            extract_vocals=payload.extract_vocals,
            lrc_text=payload.lrc_text,
        )
        return JobCreateResponse(song=SongResponse(**song), job=JobResponse(**job))

    @api.post(
        "/songs/upload",
        response_model=JobCreateResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["songs"],
    )
    async def upload_audio_song(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
        artist: str | None = Form(default=None),
        extract_vocals: bool = Form(default=False),
        lrc_text: str | None = Form(default=None),
    ) -> JobCreateResponse:
        filename = (file.filename or "").strip()
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_AUDIO_EXTENSIONS:
            await file.close()
            allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Unsupported audio file extension '{ext or '(none)'}'. "
                    f"Allowed extensions: {allowed}."
                ),
            )

        song_id = str(uuid.uuid4())
        song_dir = cfg.songs_dir / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        saved_path = song_dir / f"source{ext}"

        total_bytes = 0
        try:
            with saved_path.open("wb") as out_file:
                while True:
                    chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            detail=(
                                f"Uploaded file exceeds maximum allowed size "
                                f"of {MAX_UPLOAD_BYTES} bytes."
                            ),
                        )
                    out_file.write(chunk)
            if total_bytes == 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Uploaded audio file must not be empty.",
                )
        except Exception:
            _cleanup_uploaded_file(saved_path, song_dir)
            raise
        finally:
            await file.close()

        resolved_title = (
            (title or "").strip() or Path(file.filename or "untitled").stem or "untitled"
        )
        resolved_artist = (artist or "").strip() or None

        try:
            song, job = create_audio_song(
                cfg.db_path,
                title=resolved_title,
                artist=resolved_artist,
                source_ref=str(saved_path),
                song_id=song_id,
                extract_vocals=extract_vocals,
                lrc_text=lrc_text,
            )
        except Exception:
            _cleanup_uploaded_file(saved_path, song_dir)
            raise

        return JobCreateResponse(song=SongResponse(**song), job=JobResponse(**job))

    @api.get("/search/songs", response_model=TrackSearchResponse, tags=["music"])
    def search_songs(
        q: str = Query(..., min_length=1),
        source: SearchSource = Query(default="qq"),
        limit: int = Query(default=5, ge=1, le=20),
    ) -> TrackSearchResponse:
        cleaned_query = q.strip()
        if not cleaned_query:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Query parameter 'q' must not be blank.",
            )
        try:
            candidates = search_tracks(
                cleaned_query,
                settings=cfg,
                source=source,
                limit=limit,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except MusicSourceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        items = [TrackCandidateResponse(**asdict(candidate)) for candidate in candidates]
        return TrackSearchResponse(
            query=cleaned_query,
            source=source,
            count=len(items),
            items=items,
        )

    @api.get("/music/preview", tags=["music"])
    def preview_music_stream(
        request: Request,
        source: Literal["tx", "wy", "kw", "kg", "mg", "youtube"] = Query(...),
        song_id: str | None = Query(default=None),
        url: str | None = Query(default=None),
        quality: str = Query(default="128k"),
    ) -> StreamingResponse:
        """Stream a live audio preview directly to the browser without caching or disk writes."""
        try:
            if source == "youtube":
                if not url or not url.strip():
                    raise ValueError("Query parameter 'url' is required for source='youtube'.")
                stream_url = resolve_youtube_audio_stream_url(
                    url.strip(),
                    timeout=cfg.music_http_timeout,
                )
            else:
                if not song_id or not song_id.strip():
                    raise ValueError("Query parameter 'song_id' is required for LX sources.")
                resolved = resolve_lx_track_url(
                    source,
                    song_id.strip(),
                    settings=cfg,
                    quality=quality.strip() or "128k",
                )
                stream_url = resolved.url

            upstream, status_code, headers = open_preview_stream(
                stream_url,
                range_header=request.headers.get("range"),
                timeout=cfg.music_http_timeout,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except MusicSourceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        media_type = headers.pop("Content-Type", "audio/mpeg")

        def _iter_audio() -> Any:
            try:
                while True:
                    chunk = upstream.read(64 * 1024)
                    if not chunk:
                        break
                    yield chunk
            finally:
                upstream.close()

        return StreamingResponse(
            _iter_audio(),
            status_code=status_code,
            media_type=media_type,
            headers=headers,
        )

    @api.get("/music/resolve", response_model=ResolvedTrackUrlResponse, tags=["music"])
    def resolve_music_url(
        source: LxSource = Query(...),
        song_id: str = Query(..., min_length=1),
        quality: str | None = Query(default=None),
    ) -> ResolvedTrackUrlResponse:
        try:
            resolved = resolve_lx_track_url(
                source,
                song_id,
                settings=cfg,
                quality=quality,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except MusicSourceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        return ResolvedTrackUrlResponse(**asdict(resolved))

    @api.post(
        "/music/download",
        response_model=MusicDownloadResponse,
        status_code=status.HTTP_200_OK,
        tags=["music"],
    )
    def download_music(payload: MusicDownloadRequest) -> MusicDownloadResponse:
        try:
            downloaded = download_lx_track(
                payload.source,
                payload.song_id,
                settings=cfg,
                quality=payload.quality,
                filename_hint=payload.filename_hint,
                fetch_lyric=payload.fetch_lyric,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except MusicSourceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        return MusicDownloadResponse(
            source=downloaded.source,
            song_id=downloaded.song_id,
            quality=downloaded.quality,
            actual_quality=downloaded.actual_quality,
            file_path=str(downloaded.file_path),
            rel_path=downloaded.rel_path,
            size_bytes=downloaded.size_bytes,
            lyric_path=str(downloaded.lyric_path) if downloaded.lyric_path is not None else None,
            lyric_rel_path=downloaded.lyric_rel_path,
        )

    @api.get("/music/lyric", response_model=MusicLyricResponse, tags=["music"])
    def get_music_lyric(
        source: LxSource = Query(...),
        song_id: str = Query(..., min_length=1),
    ) -> MusicLyricResponse:
        try:
            raw = fetch_lx_lyric(source, song_id, settings=cfg)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except MusicSourceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        lyric, tlyric = extract_lyric_texts(raw)
        return MusicLyricResponse(
            source=source,
            song_id=song_id.strip(),
            lyric=lyric,
            tlyric=tlyric,
            raw=raw,
        )

    @api.get("/jobs", response_model=list[JobResponse], tags=["jobs"])
    def get_jobs(
        job_status: JobStatus | None = Query(default=None, alias="status"),
        song_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> list[JobResponse]:
        rows = list_jobs(cfg.db_path, status=job_status, song_id=song_id, limit=limit)
        return [JobResponse(**row) for row in rows]

    @api.get("/jobs/{job_id}", response_model=JobResponse, tags=["jobs"])
    def get_job_detail(job_id: str) -> JobResponse:
        job = get_job(cfg.db_path, job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job '{job_id}' not found.",
            )
        return JobResponse(**job)

    app.include_router(api)

    dist_dir = cfg.frontend_dist_dir.resolve()
    index_html = dist_dir / "index.html"
    if index_html.is_file():

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            cleaned = full_path.lstrip("/")
            if cleaned == "api" or cleaned.startswith("api/") or "\x00" in cleaned:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Not Found",
                )
            if cleaned:
                candidate = (dist_dir / cleaned).resolve()
                if not candidate.is_relative_to(dist_dir):
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Not Found",
                    )
                if candidate != dist_dir and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(index_html, media_type="text/html; charset=utf-8")

    return app


app = create_app()
