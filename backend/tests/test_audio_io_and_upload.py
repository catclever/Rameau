"""Tests for audio I/O helpers, asset/status persistence, and POST /api/v1/songs/upload."""

from __future__ import annotations

import io
import math
import struct
import subprocess
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rameau import main as main_module
from rameau.config import Settings
from rameau.db import init_db
from rameau.main import create_app
from rameau.services import audio_io
from rameau.services.audio_io import AudioProcessingError, is_url, probe_audio, resolve_audio_source
from rameau.services.songs import create_audio_song, get_asset, update_song_status, upsert_asset


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        data_dir=data_dir,
        db_path=data_dir / "rameau.db",
        cors_origins=["http://localhost:5173"],
    )


def _make_wav_bytes(
    *,
    sample_rate: int = 44100,
    duration_sec: float = 0.5,
    channels: int = 1,
    freq_hz: float = 440.0,
) -> bytes:
    """Synthesize a valid 16-bit PCM WAV byte payload using stdlib wave."""
    frame_count = int(sample_rate * duration_sec)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        frames = bytearray()
        for i in range(frame_count):
            sample = int(16000 * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
            packed = struct.pack("<h", sample)
            frames.extend(packed * channels)
        wav_file.writeframes(bytes(frames))
    return buf.getvalue()


def test_is_url_classification() -> None:
    assert is_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ") is True
    assert is_url("http://example.com/audio.mp3") is True
    assert is_url("  HTTPS://Example.org/track  ") is True

    assert is_url("/tmp/song.wav") is False
    assert is_url("relative/source.mp3") is False
    assert is_url("ftp://example.com/song.mp3") is False
    assert is_url("http://") is False
    assert is_url("") is False
    assert is_url("   ") is False


def test_probe_audio_on_synthetic_wav(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone.wav"
    wav_path.write_bytes(_make_wav_bytes(sample_rate=44100, duration_sec=0.5, channels=1))

    probe = probe_audio(wav_path)
    assert probe.sample_rate == 44100
    assert probe.channels == 1
    assert probe.duration_sec == pytest.approx(0.5, abs=0.01)


def test_probe_audio_wav_fallback_when_ffprobe_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav_path = tmp_path / "fallback.wav"
    wav_path.write_bytes(_make_wav_bytes(sample_rate=22050, duration_sec=0.25, channels=2))

    def _missing_ffprobe(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr(audio_io.subprocess, "run", _missing_ffprobe)

    probe = probe_audio(wav_path)
    assert probe.sample_rate == 22050
    assert probe.channels == 2
    assert probe.duration_sec == pytest.approx(0.25, abs=0.01)


def test_probe_audio_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(AudioProcessingError):
        probe_audio(tmp_path / "nonexistent.wav")


def test_resolve_audio_source_local_missing_and_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    song_dir = tmp_path / "song"
    song_dir.mkdir()

    local_file = tmp_path / "track.wav"
    local_file.write_bytes(_make_wav_bytes(duration_sec=0.1))
    assert resolve_audio_source(str(local_file), song_dir) == local_file.resolve()

    rel_file = song_dir / "source.wav"
    rel_file.write_bytes(_make_wav_bytes(duration_sec=0.1))
    assert resolve_audio_source("source.wav", song_dir) == rel_file.resolve()

    with pytest.raises(AudioProcessingError):
        resolve_audio_source(str(tmp_path / "missing.wav"), song_dir)

    downloaded = song_dir / "source.webm"
    downloaded.write_bytes(b"fake-audio-bytes")
    called: list[tuple[str, Path]] = []

    def _fake_download(url: str, output_dir: Path, *, filename_stem: str = "source") -> Path:
        called.append((url, output_dir))
        assert filename_stem == "source"
        return downloaded.resolve()

    monkeypatch.setattr(audio_io, "download_audio_url", _fake_download)

    url = "https://example.com/watch?v=123"
    resolved = resolve_audio_source(url, song_dir)
    assert resolved == downloaded.resolve()
    assert called == [(url, song_dir)]


def test_asset_upsert_get_and_song_status_updates(tmp_path: Path) -> None:
    db_path = tmp_path / "rameau.db"
    init_db(db_path)

    song, _job = create_audio_song(
        db_path,
        title="Fly Me to the Moon",
        artist="Bart Howard",
        source_ref="/tmp/fly.wav",
    )
    song_id = song["id"]

    assert get_asset(db_path, song_id, "chords_json") is None

    created_asset = upsert_asset(
        db_path,
        song_id=song_id,
        asset_type="chords_json",
        rel_path=f"songs/{song_id}/chords.json",
        semitone_shift=0,
        meta={"count": 12},
    )
    assert created_asset["song_id"] == song_id
    assert created_asset["asset_type"] == "chords_json"
    assert created_asset["rel_path"] == f"songs/{song_id}/chords.json"
    assert created_asset["semitone_shift"] == 0
    assert created_asset["meta"] == {"count": 12}

    fetched = get_asset(db_path, song_id, "chords_json", 0)
    assert fetched == created_asset

    updated_asset = upsert_asset(
        db_path,
        song_id=song_id,
        asset_type="chords_json",
        rel_path=f"songs/{song_id}/chords_v2.json",
        semitone_shift=0,
        meta={"count": 24, "version": 2},
    )
    assert updated_asset["id"] == created_asset["id"]
    assert updated_asset["rel_path"] == f"songs/{song_id}/chords_v2.json"
    assert updated_asset["meta"] == {"count": 24, "version": 2}

    transposed_asset = upsert_asset(
        db_path,
        song_id=song_id,
        asset_type="chords_json",
        rel_path=f"songs/{song_id}/chords_minus2.json",
        semitone_shift=-2,
        meta={"shift": -2},
    )
    assert transposed_asset["id"] != created_asset["id"]
    assert get_asset(db_path, song_id, "chords_json", -2) == transposed_asset

    ready_song = update_song_status(db_path, song_id, status="ready", original_key="Am")
    assert ready_song is not None
    assert ready_song["status"] == "ready"
    assert ready_song["original_key"] == "Am"

    preserved_key_song = update_song_status(db_path, song_id, status="failed")
    assert preserved_key_song is not None
    assert preserved_key_song["status"] == "failed"
    assert preserved_key_song["original_key"] == "Am"

    assert update_song_status(db_path, "missing-song-id", status="ready") is None


def test_upload_audio_song_success_uses_filename_stem_and_persists_file(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    wav_bytes = _make_wav_bytes(sample_rate=44100, duration_sec=0.2, channels=1)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/songs/upload",
            files={"file": ("Autumn_Leaves.WAV", wav_bytes, "audio/wav")},
            data={"artist": "Joseph Kosma"},
        )
        assert resp.status_code == 202
        body = resp.json()
        song = body["song"]
        job = body["job"]

        expected_path = settings.songs_dir / song["id"] / "source.wav"
        assert expected_path.is_file()
        assert expected_path.read_bytes() == wav_bytes

        assert song["title"] == "Autumn_Leaves"
        assert song["artist"] == "Joseph Kosma"
        assert song["source_type"] == "audio"
        assert song["source_ref"] == str(expected_path)
        assert song["status"] == "pending"

        assert job["song_id"] == song["id"]
        assert job["job_type"] == "analyze_audio"
        assert job["status"] == "queued"
        assert job["payload"]["source_ref"] == str(expected_path)


def test_upload_audio_song_rejects_invalid_extension_and_empty_file(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)

    with TestClient(app) as client:
        bad_ext_resp = client.post(
            "/api/v1/songs/upload",
            files={"file": ("notes.txt", b"not audio", "text/plain")},
        )
        assert bad_ext_resp.status_code == 400

        empty_resp = client.post(
            "/api/v1/songs/upload",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert empty_resp.status_code == 400

        assert list(settings.songs_dir.iterdir()) == []
        assert client.get("/api/v1/songs").json() == []


def test_upload_audio_song_rejects_oversized_file_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    monkeypatch.setattr(main_module, "MAX_UPLOAD_BYTES", 16)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/songs/upload",
            files={"file": ("too_big.wav", b"0" * 32, "audio/wav")},
        )
        assert resp.status_code == 413
        assert list(settings.songs_dir.iterdir()) == []
        assert client.get("/api/v1/songs").json() == []
