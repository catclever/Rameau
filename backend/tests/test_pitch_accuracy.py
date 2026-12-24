"""Tests for vocal pitch-accuracy & intonation analysis service and FastAPI routes."""

from __future__ import annotations

import importlib.util
import io
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rameau.config import Settings
from rameau.engines.crepe_pitch import save_pitch_contour
from rameau.main import create_app
from rameau.services.pitch_accuracy import (
    _estimate_tuning_offset_cents,
    analyze_intonation_from_contour,
    classify_cents_error,
    get_scale_pitch_classes,
    nearest_scale_midi,
)
from rameau.services.songs import upsert_asset


def _has_numpy() -> bool:
    return importlib.util.find_spec("numpy") is not None


def _has_dtw_stack() -> bool:
    return (
        importlib.util.find_spec("numpy") is not None
        and importlib.util.find_spec("librosa") is not None
    )


def _has_pyin_stack() -> bool:
    return (
        importlib.util.find_spec("numpy") is not None
        and importlib.util.find_spec("librosa") is not None
        and importlib.util.find_spec("soundfile") is not None
    )


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        _env_file=None,
        data_dir=data_dir,
        db_path=data_dir / "rameau.db",
        models_dir=tmp_path / "models",
        cors_origins=["http://localhost:5173"],
    )


def _build_step_contour(
    midi_notes: Sequence[float],
    *,
    note_dur_sec: float = 0.45,
    hop_sec: float = 0.01,
) -> Any:
    """Build a synthetic `(N, 3)` float32 contour `[time_sec, f0_hz, confidence]`."""
    import numpy as np

    frames_per_note = round(note_dur_sec / hop_sec)
    midi_seq = np.repeat(np.asarray(midi_notes, dtype=np.float64), frames_per_note)
    n_frames = int(midi_seq.size)
    times = np.arange(n_frames, dtype=np.float64) * hop_sec
    f0_hz = 440.0 * np.power(2.0, (midi_seq - 69.0) / 12.0)
    conf = np.full(n_frames, 0.95, dtype=np.float64)
    return np.column_stack((times, f0_hz, conf)).astype(np.float32)


def _make_melody_wav_bytes(
    midi_notes: Sequence[float],
    *,
    note_dur_sec: float = 0.35,
    sample_rate: int = 16000,
) -> bytes:
    """Synthesize a harmonic vocal-like mono 16-bit PCM WAV from MIDI note numbers."""
    import numpy as np

    note_samples = round(sample_rate * note_dur_sec)
    fade_samples = min(note_samples // 4, round(sample_rate * 0.015))
    t = np.arange(note_samples, dtype=np.float64) / float(sample_rate)
    envelope = np.ones(note_samples, dtype=np.float64)
    if fade_samples > 0:
        envelope[:fade_samples] = np.linspace(0.0, 1.0, fade_samples)
        envelope[-fade_samples:] = np.linspace(1.0, 0.0, fade_samples)

    chunks: list[np.ndarray] = []
    for midi_val in midi_notes:
        freq_hz = 440.0 * (2.0 ** ((float(midi_val) - 69.0) / 12.0))
        sig = (
            np.sin(2.0 * np.pi * freq_hz * t)
            + 0.4 * np.sin(2.0 * np.pi * (2.0 * freq_hz) * t)
            + 0.2 * np.sin(2.0 * np.pi * (3.0 * freq_hz) * t)
        )
        peak = float(np.max(np.abs(sig))) or 1.0
        chunks.append((sig / peak) * 0.75 * envelope)

    mono = np.concatenate(chunks)
    pcm = np.clip(mono * 32767.0, -32768.0, 32767.0).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_silent_wav_bytes(*, duration_sec: float = 1.0, sample_rate: int = 16000) -> bytes:
    """Create a silent mono 16-bit PCM WAV payload using stdlib wave."""
    frame_count = round(sample_rate * duration_sec)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frame_count)
    return buf.getvalue()


def test_classify_cents_error_thresholds() -> None:
    assert classify_cents_error(0.0) == "in_tune"
    assert classify_cents_error(25.0) == "in_tune"
    assert classify_cents_error(-25.0) == "in_tune"
    assert classify_cents_error(25.1) == "slightly_sharp"
    assert classify_cents_error(50.0) == "slightly_sharp"
    assert classify_cents_error(-25.1) == "slightly_flat"
    assert classify_cents_error(-50.0) == "slightly_flat"
    assert classify_cents_error(50.1) == "sharp"
    assert classify_cents_error(149.9) == "sharp"
    assert classify_cents_error(-50.1) == "flat"
    assert classify_cents_error(-149.9) == "flat"
    assert classify_cents_error(150.0) == "wrong_note"
    assert classify_cents_error(-150.0) == "wrong_note"
    assert classify_cents_error(-200.0) == "wrong_note"
    assert classify_cents_error(320.0) == "wrong_note"

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            classify_cents_error(bad_val)


def test_scale_helpers_and_tuning_offset_pure_python() -> None:
    c_major_pcs = get_scale_pitch_classes("C Major")
    assert c_major_pcs == frozenset({0, 2, 4, 5, 7, 9, 11})
    assert get_scale_pitch_classes("A Minor") == c_major_pcs

    assert nearest_scale_midi(64.45, c_major_pcs) == 64
    assert nearest_scale_midi(66.20, c_major_pcs) == 67
    assert nearest_scale_midi(60.0, c_major_pcs) == 60

    assert _estimate_tuning_offset_cents([60.3, 62.3, 64.3, 65.3, 67.3]) == pytest.approx(
        30.0,
        abs=0.1,
    )
    assert _estimate_tuning_offset_cents([60.0, 62.0, 64.45, 65.0, 66.2, 69.0, 71.0, 72.0]) == 0.0
    # Wrap-safe near +50/-50 cents boundary.
    wrapped = _estimate_tuning_offset_cents([60.46, 62.47, 64.48, 65.51, 67.52])
    assert 45.0 <= wrapped <= 50.0


@pytest.mark.skipif(not _has_numpy(), reason="numpy not installed")
def test_in_tune_c_major_melody() -> None:
    contour = _build_step_contour(
        (60, 62, 64, 65, 67, 69, 71, 72),
        note_dur_sec=0.45,
        hop_sec=0.01,
    )
    report = analyze_intonation_from_contour(contour, key="C Major")
    assert report.mode == "key_scale"
    assert report.tuning_compensated is False
    assert report.key == "C Major"
    assert report.jianpu_key_header == "1=C"
    assert report.overall_score >= 90.0
    assert report.in_tune_ratio >= 0.9
    assert report.scale_adherence_ratio >= 0.9
    assert report.pitch_tendency == "balanced"
    assert report.note_count == 8
    assert report.highlights == []
    assert len(report.contour_points) > 0


@pytest.mark.skipif(not _has_numpy(), reason="numpy not installed")
def test_a_cappella_global_tuning_offset() -> None:
    base_notes = (60, 62, 64, 65, 67, 69, 71, 72)
    shifted_notes = tuple(note + 0.30 for note in base_notes)
    contour = _build_step_contour(shifted_notes, note_dur_sec=0.45, hop_sec=0.01)

    compensated = analyze_intonation_from_contour(
        contour,
        key="C Major",
        compensate_tuning=True,
    )
    assert 20.0 <= compensated.tuning_offset_cents <= 40.0
    assert compensated.tuning_compensated is True
    assert compensated.overall_score >= 90.0
    assert compensated.in_tune_ratio >= 0.9
    assert compensated.pitch_tendency == "balanced"

    uncompensated = analyze_intonation_from_contour(
        contour,
        key="C Major",
        compensate_tuning=False,
    )
    assert 20.0 <= uncompensated.tuning_offset_cents <= 40.0
    assert uncompensated.tuning_compensated is False
    assert uncompensated.pitch_tendency == "tends_sharp"
    assert uncompensated.mean_abs_cents_error >= 25.0


@pytest.mark.skipif(not _has_numpy(), reason="numpy not installed")
def test_deliberate_sharp_and_flat_notes_flagged() -> None:
    # Bug fix (vocal_intonation_analysis_013):
    # (1) Problem: Previously `E4 + 45c` (64.45) immediately followed by `F4` (65.0)
    #     with no unvoiced gap had a pitch delta of only 0.55 semitones (< quantizer's
    #     0.75-semitone split threshold), merging the two notes into median 64.725
    #     (`F4 - 27.5c` -> `slightly_flat`).
    # (2) Solution: Use whole-step sharp `D4 + 45c` (62.45 -> E4=64.0, delta 1.55)
    #     paired with `G4 - 80c` (66.20), and also verify `E4 + 35c` (64.35 -> G4=67.0)
    #     classifies cleanly as `slightly_sharp`.
    # (3) Caveats: In gapless synthetic contours, adjacent steps must differ by >= 0.75
    #     semitones to segment as distinct notes in `segment_pitch_contour`.
    melody = (60.0, 62.45, 64.0, 65.0, 66.20, 69.0, 71.0, 72.0)
    contour = _build_step_contour(melody, note_dur_sec=0.45, hop_sec=0.01)

    report = analyze_intonation_from_contour(contour, key="C Major")
    assert report.mode == "key_scale"
    assert report.tuning_compensated is False
    highlight_statuses = {item.status for item in report.highlights}
    assert "slightly_sharp" in highlight_statuses
    assert "flat" in highlight_statuses
    assert len(report.highlights) >= 2
    assert abs(report.highlights[0].cents_error) >= abs(report.highlights[1].cents_error)

    # Also confirm `E4 + 35c` (64.35) followed by a non-semitone leap (`G4`) is `slightly_sharp`.
    e_sharp_melody = (60.0, 62.0, 64.35, 67.0, 69.0, 67.0, 64.0, 60.0)
    e_sharp_report = analyze_intonation_from_contour(
        _build_step_contour(e_sharp_melody, note_dur_sec=0.45, hop_sec=0.01),
        key="C Major",
    )
    assert any(
        hl.status == "slightly_sharp" and hl.expected_note == "E4"
        for hl in e_sharp_report.highlights
    )


@pytest.mark.skipif(not _has_dtw_stack(), reason="numpy/librosa not installed")
def test_reference_dtw_wrong_note_detection() -> None:
    ref_notes = (60, 62, 64, 67, 69, 67, 64, 60)  # C4 D4 E4 G4 A4 G4 E4 C4
    user_notes = (60, 62, 64, 67, 67, 67, 64, 60)  # Note 5 is G4 instead of A4 (-200c)
    ref_contour = _build_step_contour(ref_notes, note_dur_sec=0.50, hop_sec=0.01)
    user_contour = _build_step_contour(user_notes, note_dur_sec=0.50, hop_sec=0.01)

    report = analyze_intonation_from_contour(
        user_contour,
        orig_contour=ref_contour,
        original_key="C Major",
    )
    assert report.mode == "reference_dtw"
    assert report.key == "C Major"
    assert report.matched_segment is not None
    wrong_notes = [n for n in report.notes if n.status == "wrong_note"]
    assert wrong_notes, f"Expected wrong_note in {report.notes}"
    assert any(
        n.expected_note == "A4" and n.sung_note == "G4" and n.cents_error <= -150.0
        for n in wrong_notes
    )
    assert any(h.status == "wrong_note" and h.expected_note == "A4" for h in report.highlights)

    # Also verify subsequence DTW (longer 12-note reference) catches the same wrong note.
    long_ref_notes = (60, 64, 67, 72, *ref_notes)
    long_ref_contour = _build_step_contour(long_ref_notes, note_dur_sec=0.50, hop_sec=0.01)
    subseq_report = analyze_intonation_from_contour(
        user_contour,
        orig_contour=long_ref_contour,
        original_key="C Major",
    )
    assert subseq_report.mode == "reference_dtw"
    assert subseq_report.key == "C Major"
    assert any(
        n.status == "wrong_note" and n.expected_note == "A4" and n.sung_note == "G4"
        for n in subseq_report.notes
    )


def test_intonation_api_validation_and_404(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        bad_ext = client.post(
            "/api/v1/analyze/intonation",
            files={"vocal_file": ("voice.txt", b"not-audio", "text/plain")},
        )
        assert bad_ext.status_code == 400

        empty_wav = client.post(
            "/api/v1/analyze/intonation",
            files={"vocal_file": ("empty.wav", b"", "audio/wav")},
        )
        assert empty_wav.status_code == 400

        missing_song = client.post(
            "/api/v1/songs/nonexistent-song-id/analyze-intonation",
            files={"vocal_file": ("voice.wav", _make_silent_wav_bytes(duration_sec=0.2))},
        )
        assert missing_song.status_code == 404


@pytest.mark.skipif(
    not _has_pyin_stack(),
    reason="numpy/librosa/soundfile not installed",
)
def test_intonation_api_end_to_end(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    melody_notes = (60, 62, 64, 67, 69, 67, 64, 60)
    melody_wav = _make_melody_wav_bytes(melody_notes, note_dur_sec=0.35)
    silent_wav = _make_silent_wav_bytes(duration_sec=1.0)

    with TestClient(app) as client:
        # 1. Standalone analysis with contour_points included.
        with_contour = client.post(
            "/api/v1/analyze/intonation",
            files={"vocal_file": ("c_major.wav", melody_wav, "audio/wav")},
            data={
                "key": "C Major",
                "include_contour": "true",
                "pitch_backend": "pyin",
            },
        )
        assert with_contour.status_code == 200, with_contour.text
        body = with_contour.json()
        assert body["mode"] == "key_scale"
        assert body["key"] == "C Major"
        assert body["jianpu_key_header"] == "1=C"
        assert body["overall_score"] >= 80.0
        assert body["note_count"] >= 5
        assert len(body["contour_points"]) > 0
        assert body["pitch_engine"] == "pyin"

        # 2. Standalone analysis without contour_points.
        without_contour = client.post(
            "/api/v1/analyze/intonation",
            files={"vocal_file": ("c_major.wav", melody_wav, "audio/wav")},
            data={
                "key": "C Major",
                "include_contour": "false",
                "pitch_backend": "pyin",
            },
        )
        assert without_contour.status_code == 200, without_contour.text
        assert without_contour.json()["contour_points"] == []

        # 3. Silent audio -> HTTP 422.
        silent_resp = client.post(
            "/api/v1/analyze/intonation",
            files={"vocal_file": ("silent.wav", silent_wav, "audio/wav")},
            data={"pitch_backend": "pyin"},
        )
        assert silent_resp.status_code == 422

        # 4. Song-bound intonation analysis (key_scale fallback -> reference_dtw upgrade).
        create_song = client.post(
            "/api/v1/songs/from-chordpro",
            json={
                "title": "Intonation Demo",
                "original_key": "C Major",
                "chordpro_text": "{title: Intonation Demo}\n[C]Do [Dm]re [Em]mi [G]sol",
            },
        )
        assert create_song.status_code == 201
        song_id = create_song.json()["id"]

        song_scale_resp = client.post(
            f"/api/v1/songs/{song_id}/analyze-intonation",
            files={"vocal_file": ("c_major.wav", melody_wav, "audio/wav")},
            data={"key": "C Major", "pitch_backend": "pyin"},
        )
        assert song_scale_resp.status_code == 200, song_scale_resp.text
        assert song_scale_resp.json()["mode"] == "key_scale"

        ref_contour = _build_step_contour(melody_notes, note_dur_sec=0.35, hop_sec=0.01)
        rel_npy = f"songs/{song_id}/vocal_pitch.npy"
        save_pitch_contour(cfg.data_dir / rel_npy, ref_contour)
        upsert_asset(
            cfg.db_path,
            song_id=song_id,
            asset_type="vocal_pitch_npy",
            rel_path=rel_npy,
        )

        song_dtw_resp = client.post(
            f"/api/v1/songs/{song_id}/analyze-intonation",
            files={"vocal_file": ("c_major.wav", melody_wav, "audio/wav")},
            data={"pitch_backend": "pyin"},
        )
        assert song_dtw_resp.status_code == 200, song_dtw_resp.text
        song_dtw_body = song_dtw_resp.json()
        assert song_dtw_body["mode"] == "reference_dtw"
        assert song_dtw_body["key"] == "C Major"
        assert song_dtw_body["matched_segment"] is not None
