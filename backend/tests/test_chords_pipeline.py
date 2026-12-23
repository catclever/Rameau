"""Tests for music theory, Chordino/KeyAligner pipeline, and GET /api/v1/songs/{id}/chords."""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rameau.config import Settings
from rameau.db import init_db
from rameau.engines.chordino import ChordSegment
from rameau.engines.key_align import KeyAligner
from rameau.main import create_app
from rameau.services.music_theory import (
    KeySignature,
    chord_pitch_class_weights,
    estimate_key_from_chords,
    format_key_name,
    get_key_signature,
    key_prefers_flats,
    normalize_chord_label,
    parse_key_name,
    transpose_chord,
    transpose_key,
)
from rameau.services.songs import (
    create_audio_song,
    get_song_detail,
    update_song_status,
    upsert_asset,
)
from rameau.worker import Worker


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        data_dir=data_dir,
        db_path=data_dir / "rameau.db",
        cors_origins=["http://localhost:5173"],
    )


def _has_chordino_and_ffmpeg() -> bool:
    return (
        importlib.util.find_spec("chord_extractor") is not None
        and importlib.util.find_spec("numpy") is not None
        and shutil.which("ffmpeg") is not None
    )


def _synthesize_progression_wav_bytes(sample_rate: int = 22050) -> bytes:
    """Synthesize an 8-second WAV playing C -> Am -> F -> G (2.0s each) with rich harmonics."""
    import numpy as np

    chord_voicings: list[tuple[str, tuple[float, ...]]] = [
        ("C", (130.81, 196.00, 261.63, 329.63, 392.00)),
        ("Am", (110.00, 164.81, 220.00, 261.63, 329.63)),
        ("F", (87.31, 130.81, 174.61, 220.00, 261.63)),
        ("G", (98.00, 146.83, 196.00, 246.94, 293.66)),
    ]

    seg_samples = int(sample_rate * 2.0)
    fade_samples = int(sample_rate * 0.025)
    t = np.arange(seg_samples, dtype=np.float64) / float(sample_rate)

    envelope = np.ones(seg_samples, dtype=np.float64)
    envelope[:fade_samples] = np.linspace(0.0, 1.0, fade_samples)
    envelope[-fade_samples:] = np.linspace(1.0, 0.0, fade_samples)

    chunks: list[np.ndarray] = []
    for _name, freqs in chord_voicings:
        signal = np.zeros(seg_samples, dtype=np.float64)
        for freq in freqs:
            signal += np.sin(2.0 * np.pi * freq * t)
            signal += 0.50 * np.sin(2.0 * np.pi * (2.0 * freq) * t)
            signal += 0.25 * np.sin(2.0 * np.pi * (3.0 * freq) * t)
        peak = float(np.max(np.abs(signal))) or 1.0
        chunks.append((signal / peak) * 0.85 * envelope)

    waveform = np.concatenate(chunks)
    pcm = np.clip(waveform * 32767.0, -32768.0, 32767.0).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buf.getvalue()


def _is_subsequence(expected: list[str], actual: list[str]) -> bool:
    it = iter(actual)
    return all(item in it for item in expected)


def test_normalize_chord_label_handles_shorthand_and_harte() -> None:
    assert normalize_chord_label("N") == "N"
    assert normalize_chord_label("") == "N"
    assert normalize_chord_label("X") == "N"
    assert normalize_chord_label("no_chord") == "N"

    # Chordino shorthand
    assert normalize_chord_label("C") == "C"
    assert normalize_chord_label("Am") == "Am"
    assert normalize_chord_label("G7") == "G7"
    assert normalize_chord_label("Cmaj7") == "Cmaj7"
    assert normalize_chord_label("Dm7") == "Dm7"
    assert normalize_chord_label("Gsus4") == "Gsus4"
    assert normalize_chord_label("C/G") == "C/G"
    assert normalize_chord_label("Bm7b5") == "Bm7b5"
    assert normalize_chord_label("F#m") == "F#m"

    # Harte colon notation
    assert normalize_chord_label("C:maj") == "C"
    assert normalize_chord_label("A:min") == "Am"
    assert normalize_chord_label("G:7") == "G7"
    assert normalize_chord_label("C:maj7") == "Cmaj7"
    assert normalize_chord_label("D:min7") == "Dm7"
    assert normalize_chord_label("G:sus4") == "Gsus4"
    assert normalize_chord_label("B:dim") == "Bdim"
    assert normalize_chord_label("C:aug") == "Caug"
    assert normalize_chord_label("B:hdim7") == "Bm7b5"
    assert normalize_chord_label("C:maj/5") == "C/G"


def test_transpose_chord_handles_roots_slash_bass_flats_and_no_chord() -> None:
    assert transpose_chord("N", 5) == "N"
    assert transpose_chord("C/G", 2) == "D/A"
    assert transpose_chord("C/F#", 2, prefer_flats=False) == "D/G#"
    assert transpose_chord("C/G", 3, prefer_flats=True) == "Eb/Bb"
    assert transpose_chord("Am", 3, prefer_flats=True) == "Cm"
    assert transpose_chord("F", 3, prefer_flats=True) == "Ab"
    assert transpose_chord("G", 3, prefer_flats=True) == "Bb"
    assert transpose_chord("D", -2) == "C"
    assert transpose_chord("C", -1) == "B"


def test_key_parsing_transposition_and_signatures() -> None:
    assert parse_key_name("C Major") == (0, "major")
    assert parse_key_name("A Minor") == (9, "minor")
    assert format_key_name(2, "major") == "D Major"
    assert format_key_name(3, "major") == "Eb Major"

    c_sig = get_key_signature("C Major")
    assert c_sig == KeySignature(count=0, type="none", accidentals=[])
    assert get_key_signature("A Minor") == KeySignature(count=0, type="none", accidentals=[])
    assert key_prefers_flats("C Major") is False

    d_major = transpose_key("C Major", 2)
    assert d_major == "D Major"
    assert get_key_signature(d_major) == KeySignature(
        count=2, type="sharp", accidentals=["F#", "C#"]
    )
    assert key_prefers_flats(d_major) is False

    eb_major = transpose_key("C Major", 3)
    assert eb_major == "Eb Major"
    assert get_key_signature(eb_major) == KeySignature(
        count=3, type="flat", accidentals=["Bb", "Eb", "Ab"]
    )
    assert key_prefers_flats(eb_major) is True


def test_chord_weights_and_estimate_key_from_chords() -> None:
    assert chord_pitch_class_weights("N") == {}
    assert chord_pitch_class_weights("C/G") == {0: 1.5, 4: 1.0, 7: 1.2}

    c_prog = [
        (0.0, 2.0, "C"),
        (2.0, 4.0, "Am"),
        (4.0, 6.0, "F"),
        (6.0, 8.0, "G"),
    ]
    key_c, conf_c = estimate_key_from_chords(c_prog)
    assert key_c == "C Major"
    assert 0.8 <= conf_c <= 1.0

    am_prog = [
        (0.0, 2.0, "Am"),
        (2.0, 4.0, "F"),
        (4.0, 6.0, "C"),
        (6.0, 8.0, "G"),
    ]
    key_am, conf_am = estimate_key_from_chords(am_prog)
    assert key_am == "A Minor"
    assert 0.8 <= conf_am <= 1.0

    assert estimate_key_from_chords([]) == ("C Major", 0.0)
    assert estimate_key_from_chords([(0.0, 4.0, "N")]) == ("C Major", 0.0)


def test_key_aligner_chords_only_and_validation() -> None:
    aligner = KeyAligner()
    with pytest.raises(ValueError):
        aligner.estimate_key()

    segments = [
        ChordSegment(0.0, 2.0, "C"),
        ChordSegment(2.0, 4.0, "Am"),
        ChordSegment(4.0, 6.0, "F"),
        ChordSegment(6.0, 8.0, "G"),
    ]
    est = aligner.estimate_key(chords=segments)
    assert est.key == "C Major"
    assert est.confidence >= 0.8


def test_get_song_chords_api_statuses_and_transposition(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)

    with TestClient(app) as client:
        # 404 for unknown song
        assert client.get("/api/v1/songs/does-not-exist/chords").status_code == 404

        # Create pending audio song without chords_json -> 409 Conflict
        song, _job = create_audio_song(
            settings.db_path,
            title="Let It Be",
            artist="The Beatles",
            source_ref="/tmp/let_it_be.wav",
        )
        song_id = song["id"]

        conflict_resp = client.get(f"/api/v1/songs/{song_id}/chords")
        assert conflict_resp.status_code == 409
        assert "pending" in conflict_resp.json()["detail"]

        # Persist chords.json asset and mark song ready
        song_dir = settings.songs_dir / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        chords_file = song_dir / "chords.json"
        chords_file.write_text(
            json.dumps(
                {
                    "original_key": "C Major",
                    "key_confidence": 0.96,
                    "duration_sec": 10.0,
                    "engine": "chordino",
                    "chords": [
                        {"start_sec": 0.0, "end_sec": 2.0, "chord": "C", "confidence": None},
                        {"start_sec": 2.0, "end_sec": 4.0, "chord": "Am", "confidence": None},
                        {"start_sec": 4.0, "end_sec": 6.0, "chord": "F", "confidence": None},
                        {"start_sec": 6.0, "end_sec": 8.0, "chord": "C/G", "confidence": None},
                        {"start_sec": 8.0, "end_sec": 10.0, "chord": "N", "confidence": None},
                    ],
                }
            ),
            encoding="utf-8",
        )
        upsert_asset(
            settings.db_path,
            song_id=song_id,
            asset_type="chords_json",
            rel_path=f"songs/{song_id}/chords.json",
        )
        update_song_status(settings.db_path, song_id, status="ready", original_key="C Major")

        # 200 without shift
        resp_0 = client.get(f"/api/v1/songs/{song_id}/chords")
        assert resp_0.status_code == 200
        body_0 = resp_0.json()
        assert body_0["song_id"] == song_id
        assert body_0["title"] == "Let It Be"
        assert body_0["original_key"] == "C Major"
        assert body_0["target_key"] == "C Major"
        assert body_0["semitone_shift"] == 0
        assert body_0["key_signature"] == {"count": 0, "type": "none", "accidentals": []}
        assert body_0["duration_sec"] == 10.0
        assert body_0["engine"] == "chordino"
        assert [c["chord"] for c in body_0["chords"]] == ["C", "Am", "F", "C/G", "N"]
        assert [c["original_chord"] for c in body_0["chords"]] == ["C", "Am", "F", "C/G", "N"]

        # 200 with +2 semitones -> D Major (2 sharps)
        resp_2 = client.get(f"/api/v1/songs/{song_id}/chords", params={"semitone_shift": 2})
        assert resp_2.status_code == 200
        body_2 = resp_2.json()
        assert body_2["original_key"] == "C Major"
        assert body_2["target_key"] == "D Major"
        assert body_2["semitone_shift"] == 2
        assert body_2["key_signature"] == {
            "count": 2,
            "type": "sharp",
            "accidentals": ["F#", "C#"],
        }
        assert [c["chord"] for c in body_2["chords"]] == ["D", "Bm", "G", "D/A", "N"]
        assert [c["original_chord"] for c in body_2["chords"]] == ["C", "Am", "F", "C/G", "N"]

        # 200 with +3 semitones -> Eb Major (3 flats)
        resp_3 = client.get(f"/api/v1/songs/{song_id}/chords", params={"semitone_shift": 3})
        assert resp_3.status_code == 200
        body_3 = resp_3.json()
        assert body_3["target_key"] == "Eb Major"
        assert body_3["key_signature"] == {
            "count": 3,
            "type": "flat",
            "accidentals": ["Bb", "Eb", "Ab"],
        }
        assert [c["chord"] for c in body_3["chords"]] == ["Eb", "Cm", "Ab", "Eb/Bb", "N"]
        assert [c["original_chord"] for c in body_3["chords"]] == ["C", "Am", "F", "C/G", "N"]

        # Out-of-range semitone_shift rejected
        assert (
            client.get(f"/api/v1/songs/{song_id}/chords", params={"semitone_shift": 13}).status_code
            == 422
        )


def test_worker_marks_song_failed_when_analyze_audio_raises(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    settings.ensure_dirs()
    init_db(settings.db_path)

    song, _job = create_audio_song(
        settings.db_path,
        title="Missing Track",
        artist=None,
        source_ref=str(tmp_path / "does_not_exist.wav"),
    )
    worker = Worker(settings, worker_id="test-worker")
    failed_job = worker.run_once()
    assert failed_job is not None
    assert failed_job["status"] == "failed"

    song_after = get_song_detail(settings.db_path, song["id"])
    assert song_after is not None
    assert song_after["status"] == "failed"


@pytest.mark.skipif(
    not _has_chordino_and_ffmpeg(),
    reason="Requires chord_extractor, numpy, and ffmpeg installed on host.",
)
def test_end_to_end_upload_worker_chordino_and_chords_api(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    wav_bytes = _synthesize_progression_wav_bytes()

    with TestClient(app) as client:
        upload_resp = client.post(
            "/api/v1/songs/upload",
            files={"file": ("progression_c_am_f_g.wav", wav_bytes, "audio/wav")},
            data={"title": "C-Am-F-G Progression"},
        )
        assert upload_resp.status_code == 202
        song_id = upload_resp.json()["song"]["id"]

        worker = Worker(settings, worker_id="e2e-worker")
        finished_job = worker.run_once()
        assert finished_job is not None
        assert finished_job["status"] == "completed", finished_job.get("error")

        song_detail = client.get(f"/api/v1/songs/{song_id}").json()
        assert song_detail["status"] == "ready"
        assert song_detail["original_key"] == "C Major"

        chords_resp = client.get(f"/api/v1/songs/{song_id}/chords")
        assert chords_resp.status_code == 200
        body = chords_resp.json()
        assert body["original_key"] == "C Major"
        assert body["target_key"] == "C Major"
        assert body["engine"] == "chordino"

        detected = [seg["chord"] for seg in body["chords"] if seg["chord"] != "N"]
        assert _is_subsequence(["C", "Am", "F", "G"], detected), f"Got chords: {detected}"

        shifted_resp = client.get(
            f"/api/v1/songs/{song_id}/chords",
            params={"semitone_shift": 2},
        )
        assert shifted_resp.status_code == 200
        shifted = shifted_resp.json()
        assert shifted["target_key"] == "D Major"
        assert shifted["key_signature"] == {
            "count": 2,
            "type": "sharp",
            "accidentals": ["F#", "C#"],
        }
        shifted_chords = [seg["chord"] for seg in shifted["chords"] if seg["chord"] != "N"]
        assert _is_subsequence(
            ["D", "Bm", "G", "A"], shifted_chords
        ), f"Got shifted chords: {shifted_chords}"
