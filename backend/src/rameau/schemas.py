"""Pydantic v2 API request and response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SongSourceType = Literal["audio", "chordpro"]
JobStatus = Literal["queued", "running", "completed", "failed"]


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
        description="Local audio file path/reference or online URL (YouTube, Bilibili, etc.).",
    )
    job_type: str = Field(default="analyze_audio", min_length=1)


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
