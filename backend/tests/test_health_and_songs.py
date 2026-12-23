"""Tests for /api/v1/health, song dual-track ingestion, and 404 handling."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rameau import __version__
from rameau.config import Settings
from rameau.main import create_app


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        data_dir=data_dir,
        db_path=data_dir / "rameau.db",
        cors_origins=["http://localhost:5173"],
    )


def test_health_endpoint(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body == {
            "status": "ok",
            "version": __version__,
            "db_ok": True,
            "queued_jobs": 0,
        }


def test_chordpro_ingestion_parses_headers_and_returns_detail(tmp_path: Path) -> None:
    chordpro = (
        "{title: Autumn Leaves}\n"
        "{artist: Joseph Kosma}\n"
        "{key: Gm}\n"
        "[Cm7]The falling [F7]leaves [Bbmaj7]drift by my window\n"
    )
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        create_resp = client.post(
            "/api/v1/songs/from-chordpro",
            json={"chordpro_text": chordpro},
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        assert created["title"] == "Autumn Leaves"
        assert created["artist"] == "Joseph Kosma"
        assert created["original_key"] == "Gm"
        assert created["source_type"] == "chordpro"
        assert created["status"] == "ready"

        list_resp = client.get("/api/v1/songs")
        assert list_resp.status_code == 200
        songs = list_resp.json()
        assert len(songs) == 1
        assert songs[0]["id"] == created["id"]

        detail_resp = client.get(f"/api/v1/songs/{created['id']}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["chordpro_text"] == chordpro
        assert detail["assets"] == []
        assert detail["jobs"] == []


def test_audio_ingestion_enqueues_job(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/songs/from-audio",
            json={
                "title": "Blackbird",
                "artist": "The Beatles",
                "source_ref": "https://example.com/blackbird",
            },
        )
        assert resp.status_code == 202
        body = resp.json()
        song = body["song"]
        job = body["job"]

        assert song["source_type"] == "audio"
        assert song["status"] == "pending"
        assert job["song_id"] == song["id"]
        assert job["job_type"] == "analyze_audio"
        assert job["status"] == "queued"
        assert job["progress"] == 0

        health = client.get("/api/v1/health").json()
        assert health["queued_jobs"] == 1

        jobs_resp = client.get("/api/v1/jobs", params={"status": "queued"})
        assert jobs_resp.status_code == 200
        assert [j["id"] for j in jobs_resp.json()] == [job["id"]]

        job_resp = client.get(f"/api/v1/jobs/{job['id']}")
        assert job_resp.status_code == 200
        assert job_resp.json()["payload"]["source_ref"] == "https://example.com/blackbird"

        detail_resp = client.get(f"/api/v1/songs/{song['id']}")
        assert detail_resp.status_code == 200
        assert len(detail_resp.json()["jobs"]) == 1


def test_chordpro_missing_title_returns_422(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/songs/from-chordpro",
            json={"chordpro_text": "[C]No title directive here"},
        )
        assert resp.status_code == 422


def test_not_found_endpoints(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        assert client.get("/api/v1/songs/does-not-exist").status_code == 404
        assert client.get("/api/v1/jobs/does-not-exist").status_code == 404
