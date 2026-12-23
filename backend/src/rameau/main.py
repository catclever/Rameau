"""FastAPI application factory and /api/v1 routes."""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware

from rameau import __version__
from rameau.config import Settings, get_settings
from rameau.db import connect, init_db
from rameau.schemas import (
    AudioJobCreateRequest,
    ChordProCreateRequest,
    HealthResponse,
    JobCreateResponse,
    JobResponse,
    JobStatus,
    SongDetailResponse,
    SongResponse,
)
from rameau.services.jobs import count_jobs_by_status, get_job, list_jobs
from rameau.services.songs import (
    create_audio_song,
    create_chordpro_song,
    get_song_detail,
    list_songs,
)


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
        )
        return JobCreateResponse(song=SongResponse(**song), job=JobResponse(**job))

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
    return app


app = create_app()
