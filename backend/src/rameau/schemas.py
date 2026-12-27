"""Pydantic v2 API request and response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SongSourceType = Literal["audio", "chordpro"]
JobStatus = Literal["queued", "running", "completed", "failed"]
SearchSource = Literal["qq", "netease", "youtube", "all"]
LxSource = Literal["tx", "wy", "kw", "kg", "mg"]
StemName = Literal["mix", "vocals", "instrumental"]
SheetFormat = Literal["json", "chordpro", "text", "html"]
VoicingInstrument = Literal["guitar", "ukulele", "piano", "all"]
PitchBackend = Literal["auto", "crepe_onnx", "pyin"]
JianpuDetailLevel = Literal["clean", "detailed"]
VocalAlignmentMode = Literal["dtw", "chroma_fallback"]
IntonationMode = Literal["reference_dtw", "key_scale"]
NoteIntonationStatus = Literal[
    "in_tune",
    "slightly_sharp",
    "slightly_flat",
    "sharp",
    "flat",
    "wrong_note",
]
PitchTendency = Literal["balanced", "tends_sharp", "tends_flat"]


class HealthResponse(BaseModel):
    """Response payload for GET /api/v1/health."""

    status: Literal["ok", "degraded"]
    version: str
    db_ok: bool
    queued_jobs: int


class ChordProCreateRequest(BaseModel):
    """Request payload for creating a lightweight ChordPro song entry."""

    title: str | None = Field(default=None, description="Song title; falls back to {title:...}.")
    artist: str | None = Field(default=None, description="Artist name; falls back to {artist:...}.")
    original_key: str | None = Field(
        default=None, description="Original key; falls back to {key:...}."
    )
    chordpro_text: str = Field(..., min_length=1, description="Raw ChordPro document text.")


class AudioJobCreateRequest(BaseModel):
    """Request payload for ingesting an audio track/URL and enqueueing analysis."""

    title: str = Field(..., min_length=1)
    artist: str | None = None
    source_ref: str = Field(
        ...,
        min_length=1,
        description="Local audio file path/reference, lx:// URI, or online URL.",
    )
    job_type: str = Field(default="analyze_audio", min_length=1)
    extract_vocals: bool = False
    lrc_text: str | None = None


class LyricsUpdateRequest(BaseModel):
    """Request payload for PUT /api/v1/songs/{song_id}/lyrics."""

    lrc_text: str
    lyric_offset_sec: float | None = Field(default=None, ge=-15.0, le=15.0)


class LyricsOffsetUpdateRequest(BaseModel):
    """Request payload for PATCH /api/v1/songs/{song_id}/lyrics-offset."""

    lyric_offset_sec: float = Field(..., ge=-15.0, le=15.0)
    manual: bool = True


class RequantizeRequest(BaseModel):
    """Optional request payload for POST /api/v1/songs/{song_id}/requantize."""

    detail_level: JianpuDetailLevel = "clean"


class RequantizeResponse(BaseModel):
    """Response payload for POST /api/v1/songs/{song_id}/requantize."""

    song_id: str
    detail_level: JianpuDetailLevel
    note_count: int
    tempo_bpm: float
    beat_offset_sec: float
    time_signature: str


class SongDeleteResponse(BaseModel):
    """Response payload for DELETE /api/v1/songs/{song_id}."""

    deleted: str


class AssetResponse(BaseModel):
    """Persisted derivative asset linked to a song."""

    id: str
    song_id: str
    asset_type: str
    rel_path: str
    semitone_shift: int = 0
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class JobResponse(BaseModel):
    """Asynchronous background job record."""

    id: str
    song_id: str | None = None
    job_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    status: JobStatus
    stage: str
    progress: int = Field(ge=0, le=100)
    attempts: int
    max_attempts: int
    worker_id: str | None = None
    locked_at: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    created_at: str
    updated_at: str


class SongResponse(BaseModel):
    """Summary representation of a song."""

    id: str
    title: str
    artist: str | None = None
    source_type: SongSourceType
    source_ref: str | None = None
    original_key: str | None = None
    chordpro_text: str | None = None
    status: str
    created_at: str
    updated_at: str


class SongDetailResponse(SongResponse):
    """Full song record including cached assets and associated jobs."""

    assets: list[AssetResponse] = Field(default_factory=list)
    jobs: list[JobResponse] = Field(default_factory=list)


class JobCreateResponse(BaseModel):
    """Response payload returned when audio ingestion creates a song and enqueues a job."""

    song: SongResponse
    job: JobResponse


class KeySignatureResponse(BaseModel):
    """Key signature accidentals metadata for a target musical key."""

    count: int
    type: Literal["sharp", "flat", "none"]
    accidentals: list[str]


class VocalRangeResponse(BaseModel):
    """Outlier-resistant vocal pitch range summary across voiced frames."""

    min_midi: float
    max_midi: float
    median_midi: float
    min_note: str
    max_note: str
    median_note: str
    voiced_duration_sec: float


class CandidateKeyResponse(BaseModel):
    """Candidate target key suggestion with confidence and optional shift."""

    key: str
    confidence: float
    suggested_shift: int | None = None


class MatchedSegmentResponse(BaseModel):
    """Matched subsequence span in the reference vocal contour."""

    start_sec: float
    end_sec: float
    distance: float


class VocalAlignmentResponse(BaseModel):
    """Response payload for sing-a-phrase vocal key alignment endpoints."""

    mode: VocalAlignmentMode
    semitone_shift: int | None = None
    raw_semitone_diff: float | None = None
    octave_offset: int = 0
    original_key: str | None = None
    target_key: str | None = None
    key_signature: KeySignatureResponse | None = None
    confidence: float
    vocal_range: VocalRangeResponse
    matched_segment: MatchedSegmentResponse | None = None
    candidate_keys: list[CandidateKeyResponse] = Field(default_factory=list)
    pitch_engine: str | None = None


class NoteIntonationResponse(BaseModel):
    """Per-note intonation measurement and classification."""

    start_sec: float
    end_sec: float
    sung_midi: float
    sung_note: str
    expected_midi: int
    expected_note: str
    jianpu_degree: str
    cents_error: float
    raw_cents_error: float
    stability_cents: float
    in_scale: bool
    status: NoteIntonationStatus


class IntonationHighlightResponse(BaseModel):
    """Coaching highlight for one of the largest non-in-tune note deviations."""

    start_sec: float
    end_sec: float
    sung_note: str
    expected_note: str
    jianpu_degree: str
    cents_error: float
    status: NoteIntonationStatus
    message: str


class ContourPointResponse(BaseModel):
    """Downsampled voiced contour point for frontend pitch-curve plotting."""

    time_sec: float
    sung_midi: float
    expected_midi: float | None = None
    cents_error: float | None = None


class IntonationReportResponse(BaseModel):
    """Response payload for vocal intonation analysis endpoints."""

    mode: IntonationMode
    key: str
    jianpu_key_header: str
    overall_score: float
    in_tune_ratio: float
    scale_adherence_ratio: float
    mean_abs_cents_error: float
    median_stability_cents: float
    tuning_offset_cents: float
    tuning_compensated: bool
    pitch_tendency: PitchTendency
    vocal_range: VocalRangeResponse
    semitone_shift: int | None = None
    octave_offset: int = 0
    matched_segment: MatchedSegmentResponse | None = None
    note_count: int
    notes: list[NoteIntonationResponse] = Field(default_factory=list)
    highlights: list[IntonationHighlightResponse] = Field(default_factory=list)
    summary: str
    contour_points: list[ContourPointResponse] = Field(default_factory=list)
    pitch_engine: str | None = None


class ChordSegmentResponse(BaseModel):
    """A timestamped chord segment with optional real-time transposition applied."""

    start_sec: float
    end_sec: float
    chord: str
    original_chord: str
    confidence: float | None = None


class SongChordsResponse(BaseModel):
    """Response payload for GET /api/v1/songs/{song_id}/chords."""

    song_id: str
    title: str
    original_key: str | None = None
    target_key: str | None = None
    semitone_shift: int = 0
    key_signature: KeySignatureResponse | None = None
    duration_sec: float | None = None
    engine: str | None = None
    chords: list[ChordSegmentResponse] = Field(default_factory=list)


class ChordInputItem(BaseModel):
    """Input timestamped chord segment for standalone sheet alignment."""

    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    chord: str = Field(..., min_length=1)
    confidence: float | None = None


class AlignSheetRequest(BaseModel):
    """Request payload for POST /api/v1/sheets/align."""

    title: str = Field(default="Untitled")
    artist: str | None = None
    original_key: str | None = None
    chords: list[ChordInputItem] = Field(default_factory=list)
    lrc_text: str | None = None
    semitone_shift: int = Field(default=0, ge=-12, le=12)
    capo: int = Field(default=0, ge=0, le=7)
    duration_sec: float | None = Field(default=None, ge=0.0)
    line_start_snap_sec: float = Field(default=0.12, ge=0.0, le=0.5)
    lyric_offset_sec: float = Field(default=0.0, ge=-15.0, le=15.0)
    audio_src: str | None = None
    format: SheetFormat = "json"


class CapoRecommendationResponse(BaseModel):
    """Guitar capo playability recommendation entry."""

    capo: int
    play_key: str | None = None
    open_chord_ratio: float
    barre_count: int
    score: float


class InlineChordResponse(BaseModel):
    """Chord anchored at a character offset within a lyric or instrumental line."""

    char_index: int
    chord: str
    original_chord: str
    timestamp_sec: float
    texture: str | None = None
    texture_label: str | None = None
    texture_detail: str | None = None


class JianpuNoteResponse(BaseModel):
    """Single quantized melody note in Movable-Do Jianpu notation."""

    start_sec: float
    end_sec: float
    midi: int
    degree: str
    octave_shift: int
    beats: float
    text_token: str
    source: Literal["vocal", "instrumental", "fill", "bass"] | None = None
    cents_offset: int | None = None
    style_tag: Literal["scoop", "passing", "flat_onset", "sharp_onset"] | None = None
    target_degree: str | None = None
    hint: str | None = None


class BarlineResponse(BaseModel):
    """Standard musical barline timestamp and 1-based measure number within a sheet line."""

    time_sec: float
    bar_number: int


class SheetLineResponse(BaseModel):
    """Single row of an aligned chord sheet."""

    kind: Literal["lyric", "instrumental"]
    label: str | None = None
    start_sec: float
    end_sec: float
    text: str
    chords: list[InlineChordResponse] = Field(default_factory=list)
    jianpu_text: str | None = None
    jianpu_notes: list[JianpuNoteResponse] = Field(default_factory=list)
    instrumental_jianpu_text: str | None = None
    instrumental_jianpu_notes: list[JianpuNoteResponse] = Field(default_factory=list)
    lead_jianpu_notes: list[JianpuNoteResponse] = Field(default_factory=list)
    fill_jianpu_notes: list[JianpuNoteResponse] = Field(default_factory=list)
    bass_jianpu_notes: list[JianpuNoteResponse] = Field(default_factory=list)
    barlines: list[BarlineResponse] = Field(default_factory=list)


class AlignedChordSheetResponse(BaseModel):
    """Structured JSON payload for an aligned chord-and-lyric sheet."""

    title: str
    artist: str | None = None
    original_key: str | None = None
    target_key: str | None = None
    semitone_shift: int = 0
    capo: int = 0
    play_key: str | None = None
    key_signature: KeySignatureResponse | None = None
    capo_recommendations: list[CapoRecommendationResponse] = Field(default_factory=list)
    credits: list[str] = Field(default_factory=list)
    lines: list[SheetLineResponse] = Field(default_factory=list)
    has_lyrics: bool = False
    jianpu_key_header: str | None = None
    has_jianpu: bool = False
    has_instrumental_jianpu: bool = False
    has_bass_jianpu: bool = False
    has_fill_jianpu: bool = False
    has_chord_textures: bool = False
    instrumental_note_count: int = 0
    tempo_bpm: float | None = None
    time_signature: str | None = None
    beat_offset_sec: float | None = None
    jianpu_detail_level: JianpuDetailLevel | None = None
    lyric_offset_sec: float = 0.0


class JianpuExtractResponse(BaseModel):
    """Response payload for POST /api/v1/melody/jianpu."""

    key: str
    jianpu_key_header: str
    tempo_bpm: float
    time_signature: str
    note_count: int
    jianpu_text: str
    notes: list[JianpuNoteResponse] = Field(default_factory=list)
    vocal_separated: bool = False
    pitch_engine: str


class FretboardVoicingResponse(BaseModel):
    """Guitar or ukulele fretboard voicing diagram payload."""

    instrument: Literal["guitar", "ukulele"]
    chord: str
    tuning: list[str]
    frets: list[int | None]
    fingers: list[int | None]
    base_fret: int
    barre: tuple[int, int, int] | None = None
    notes: list[str]
    svg: str | None = None


class PianoVoicingResponse(BaseModel):
    """Piano keyboard voicing payload with MIDI notes and optional SVG."""

    instrument: Literal["piano"]
    chord: str
    midi_notes: list[int]
    note_names: list[str]
    root_midi: int
    svg: str | None = None


class ChordVoicingResponse(BaseModel):
    """Response payload for GET /api/v1/chords/voicing."""

    chord: str
    guitar: FretboardVoicingResponse | None = None
    ukulele: FretboardVoicingResponse | None = None
    piano: PianoVoicingResponse | None = None


class TrackCandidateResponse(BaseModel):
    """Normalized track candidate returned by a music search provider."""

    source: Literal["qq", "netease", "youtube"]
    lx_source: Literal["tx", "wy"] | None = None
    track_id: str
    title: str
    artist: str | None = None
    album: str | None = None
    duration_sec: float | None = None
    url: str | None = None


class TrackSearchResponse(BaseModel):
    """Response payload for GET /api/v1/search/songs."""

    query: str
    source: SearchSource
    count: int
    items: list[TrackCandidateResponse] = Field(default_factory=list)


class ResolvedTrackUrlResponse(BaseModel):
    """Response payload for GET /api/v1/music/resolve."""

    source: str
    song_id: str
    quality: str
    url: str
    actual_quality: str | None = None
    expire_at: str | None = None


class MusicDownloadRequest(BaseModel):
    """Request payload for POST /api/v1/music/download."""

    source: LxSource
    song_id: str = Field(..., min_length=1)
    quality: str | None = None
    filename_hint: str | None = None
    fetch_lyric: bool = False


class MusicDownloadResponse(BaseModel):
    """Response payload for POST /api/v1/music/download."""

    source: str
    song_id: str
    quality: str
    actual_quality: str | None = None
    file_path: str
    rel_path: str
    size_bytes: int
    lyric_path: str | None = None
    lyric_rel_path: str | None = None


class MusicLyricResponse(BaseModel):
    """Response payload for GET /api/v1/music/lyric."""

    source: str
    song_id: str
    lyric: str | None = None
    tlyric: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)
