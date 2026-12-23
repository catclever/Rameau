"""Tests for sing-a-phrase vocal key alignment (Subsequence DTW, chroma fallback, and APIs)."""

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
from rameau.engines.key_align import KeyAligner
from rameau.main import create_app
from rameau.services.music_theory import (
    estimate_key_from_profile,
    fold_semitone_shift,
    rank_keys_from_profile,
)
from rameau.services.songs import upsert_asset

# 16-note diatonic C Major melody (0.75s/note = 12.0s total).
_REF_MELODY_MIDI: tuple[int, ...] = (
    60,  # C4
    62,  # D4
    64,  # E4
    67,  # G4
    69,  # A4
    67,  # G4
    64,  # E4
    65,  # F4
    67,  # G4
    69,  # A4
    72,  # C5
    71,  # B4
    69,  # A4
    67,  # G4
    64,  # E4
    60,  # C4
)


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
    note_dur_sec: float = 0.75,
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


def _slice_transformed_subsequence(
    ref_contour: Any,
    *,
    start_sec: float,
    end_sec: float,
    shift_semitones: float,
    wobble_cents: float = 20.0,
    tempo_scale: float = 1.08,
    hop_sec: float = 0.01,
) -> Any:
    """Slice a reference contour window, tempo-stretch, transpose, and add ±wobble."""
    import numpy as np

    mask = (ref_contour[:, 0] >= start_sec) & (ref_contour[:, 0] < end_sec)
    seg = ref_contour[mask]
    n_src = int(seg.shape[0])
    n_out = max(2, round(n_src * tempo_scale))

    src_indices = np.clip(
        np.floor(np.arange(n_out, dtype=np.float64) / tempo_scale).astype(np.int64),
        0,
        n_src - 1,
    )
    src_f0 = seg[src_indices, 1].astype(np.float64)
    times = np.arange(n_out, dtype=np.float64) * hop_sec

    midi_base = 69.0 + 12.0 * np.log2(src_f0 / 440.0)
    wobble_semitones = (wobble_cents / 100.0) * np.sin(2.0 * np.pi * 5.2 * times)
    midi_out = midi_base + shift_semitones + wobble_semitones
    f0_out = 440.0 * np.power(2.0, (midi_out - 69.0) / 12.0)
    conf_out = np.full(n_out, 0.92, dtype=np.float64)
    return np.column_stack((times, f0_out, conf_out)).astype(np.float32)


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


def test_fold_semitone_shift() -> None:
    assert fold_semitone_shift(3.0) == (3, 0)
    assert fold_semitone_shift(-5.0) == (-5, 0)
    assert fold_semitone_shift(-14.0) == (-2, -1)
    assert fold_semitone_shift(15.0) == (3, 1)
    assert fold_semitone_shift(6.0) == (6, 0)
    assert fold_semitone_shift(-6.0) == (-6, 0)
    assert fold_semitone_shift(0.0) == (0, 0)
    assert fold_semitone_shift(12.0) == (0, 1)
    assert fold_semitone_shift(-12.0) == (0, -1)
    assert fold_semitone_shift(18.0) == (6, 1)
    assert fold_semitone_shift(-18.0) == (-6, -1)
    assert fold_semitone_shift(2.85) == (3, 0)
    assert fold_semitone_shift(-13.8) == (-2, -1)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            fold_semitone_shift(bad_val)


def test_rank_keys_from_profile() -> None:
    # Emphasize C Major scale & tonic triad pitch classes (C, D, E, F, G, A, B).
    c_major_profile = [5.0, 0.0, 2.0, 0.0, 3.5, 2.0, 0.0, 4.0, 0.0, 2.0, 0.0, 1.5]
    ranked = rank_keys_from_profile(c_major_profile, top_k=3)
    assert len(ranked) == 3
    assert ranked[0][0] == "C Major"
    assert ranked[0][1] >= ranked[1][1] >= ranked[2][1]
    assert all(0.0 <= score <= 1.0 for _k, score in ranked)
    assert ranked[0] == estimate_key_from_profile(c_major_profile)

    # Rotate by +2 semitones for D Major (D, F#, A).
    d_major_profile = c_major_profile[-2:] + c_major_profile[:-2]
    d_ranked = rank_keys_from_profile(d_major_profile, top_k=3)
    assert d_ranked[0][0] == "D Major"
    assert d_ranked[0] == estimate_key_from_profile(d_major_profile)

    assert rank_keys_from_profile([0.0] * 12, top_k=3) == []
    assert estimate_key_from_profile([0.0] * 12) == ("C Major", 0.0)

    with pytest.raises(ValueError):
        rank_keys_from_profile([1.0] * 11, top_k=3)
    with pytest.raises(ValueError):
        rank_keys_from_profile(c_major_profile, top_k=0)


@pytest.mark.skipif(not _has_dtw_stack(), reason="numpy/librosa not installed")
def test_align_user_vocal_subsequence_dtw_shifts() -> None:
    aligner = KeyAligner()
    ref_contour = _build_step_contour(_REF_MELODY_MIDI, note_dur_sec=0.75, hop_sec=0.01)

    # +3 semitones with ±20 cents wobble and 1.08x tempo stretch from middle [4s..8s].
    user_plus_3 = _slice_transformed_subsequence(
        ref_contour,
        start_sec=4.0,
        end_sec=8.0,
        shift_semitones=3.0,
        wobble_cents=20.0,
        tempo_scale=1.08,
    )
    res_plus_3 = aligner.align_user_vocal(
        user_plus_3,
        ref_contour,
        original_key="C Major",
        pitch_engine="synthetic",
    )
    assert res_plus_3.mode == "dtw"
    assert res_plus_3.semitone_shift == 3
    assert res_plus_3.octave_offset == 0
    assert res_plus_3.target_key == "Eb Major"
    assert res_plus_3.confidence > 0.5
    assert res_plus_3.matched_segment is not None
    assert res_plus_3.matched_segment.start_sec < 9.0
    assert res_plus_3.matched_segment.end_sec > 3.0
    assert res_plus_3.matched_segment.start_sec >= 2.5
    assert res_plus_3.matched_segment.end_sec <= 9.5
    assert res_plus_3.candidate_keys[0].key == "Eb Major"
    assert res_plus_3.candidate_keys[0].suggested_shift == 3
    assert res_plus_3.pitch_engine == "synthetic"

    # -5 semitones -> G Major.
    user_minus_5 = _slice_transformed_subsequence(
        ref_contour,
        start_sec=4.0,
        end_sec=8.0,
        shift_semitones=-5.0,
        wobble_cents=20.0,
        tempo_scale=1.08,
    )
    res_minus_5 = aligner.align_user_vocal(
        user_minus_5,
        ref_contour,
        original_key="C Major",
    )
    assert res_minus_5.mode == "dtw"
    assert res_minus_5.semitone_shift == -5
    assert res_minus_5.octave_offset == 0
    assert res_minus_5.target_key == "G Major"
    assert res_minus_5.confidence > 0.5

    # -14 semitones (1 octave + 2 semitones down) -> folded -2, octave -1, Bb Major.
    user_minus_14 = _slice_transformed_subsequence(
        ref_contour,
        start_sec=4.0,
        end_sec=8.0,
        shift_semitones=-14.0,
        wobble_cents=20.0,
        tempo_scale=1.08,
    )
    res_minus_14 = aligner.align_user_vocal(
        user_minus_14,
        ref_contour,
        original_key="C Major",
    )
    assert res_minus_14.mode == "dtw"
    assert res_minus_14.semitone_shift == -2
    assert res_minus_14.octave_offset == -1
    assert res_minus_14.target_key == "Bb Major"
    assert res_minus_14.raw_semitone_diff is not None
    assert res_minus_14.raw_semitone_diff == pytest.approx(-14.0, abs=0.35)
    assert res_minus_14.confidence > 0.5


@pytest.mark.skipif(not _has_numpy(), reason="numpy not installed")
def test_align_user_vocal_chroma_fallback_and_validation() -> None:
    import numpy as np

    aligner = KeyAligner()
    # D Major melody: D4, F#4, A4, D5, B4, A4, G4, F#4, E4, D4
    d_major_notes = (62, 66, 69, 74, 71, 69, 67, 66, 64, 62)
    contour = _build_step_contour(d_major_notes, note_dur_sec=0.3, hop_sec=0.01)

    result = aligner.align_user_vocal(contour, orig_pitch=None)
    assert result.mode == "chroma_fallback"
    assert result.matched_segment is None
    assert result.raw_semitone_diff is None
    assert result.octave_offset == 0
    assert result.semitone_shift is None
    top2 = [cand.key for cand in result.candidate_keys[:2]]
    assert "D Major" in top2
    assert result.vocal_range.min_midi == pytest.approx(62.0, abs=0.5)
    assert result.vocal_range.max_midi == pytest.approx(74.0, abs=0.5)
    assert result.vocal_range.min_note == "D4"
    assert result.vocal_range.max_note == "D5"
    assert result.vocal_range.voiced_duration_sec == pytest.approx(3.0, abs=0.05)

    # Silent contour raises ValueError.
    silent = np.zeros((100, 3), dtype=np.float32)
    silent[:, 0] = np.arange(100, dtype=np.float32) * 0.01
    with pytest.raises(ValueError, match="Insufficient voiced singing"):
        aligner.align_user_vocal(silent)

    # Unvoiced reference falls back cleanly to chroma_fallback.
    fallback_with_empty_ref = aligner.align_user_vocal(
        contour,
        silent,
        original_key="C Major",
    )
    assert fallback_with_empty_ref.mode == "chroma_fallback"
    assert fallback_with_empty_ref.matched_segment is None
    assert fallback_with_empty_ref.semitone_shift is not None


def test_align_vocal_api_validation_and_404(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        bad_ext = client.post(
            "/api/v1/align/vocal",
            files={"vocal_file": ("voice.txt", b"not-audio", "text/plain")},
        )
        assert bad_ext.status_code == 400

        empty_wav = client.post(
            "/api/v1/align/vocal",
            files={"vocal_file": ("empty.wav", b"", "audio/wav")},
        )
        assert empty_wav.status_code == 400

        missing_song = client.post(
            "/api/v1/songs/nonexistent-song-id/align-vocal",
            files={"vocal_file": ("voice.wav", _make_silent_wav_bytes(duration_sec=0.2))},
        )
        assert missing_song.status_code == 404


@pytest.mark.skipif(
    not _has_pyin_stack(),
    reason="numpy/librosa/soundfile not installed",
)
def test_align_vocal_api_end_to_end_dtw_chroma_and_songs(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    d_major_wav = _make_melody_wav_bytes(
        (62, 66, 69, 74, 71, 69, 67, 66, 64, 62),
        note_dur_sec=0.25,
    )
    ref_c_major_wav = _make_melody_wav_bytes(
        (60, 62, 64, 67, 69, 67, 64, 60),
        note_dur_sec=0.35,
    )
    # Middle 5 notes (E4 G4 A4 G4 E4) shifted +3 semitones -> G4 Bb4 C5 Bb4 G4.
    user_shifted_plus3_wav = _make_melody_wav_bytes(
        (67, 70, 72, 70, 67),
        note_dur_sec=0.38,
    )
    silent_wav = _make_silent_wav_bytes(duration_sec=1.0)

    with TestClient(app) as client:
        # 1. Pure vocal chroma_fallback via standalone endpoint.
        chroma_resp = client.post(
            "/api/v1/align/vocal",
            files={"vocal_file": ("d_major.wav", d_major_wav, "audio/wav")},
            data={"pitch_backend": "auto"},
        )
        assert chroma_resp.status_code == 200, chroma_resp.text
        chroma_body = chroma_resp.json()
        assert chroma_body["mode"] == "chroma_fallback"
        assert chroma_body["matched_segment"] is None
        top2 = [item["key"] for item in chroma_body["candidate_keys"][:2]]
        assert "D Major" in top2
        assert chroma_body["key_signature"] is not None
        assert chroma_body["vocal_range"]["voiced_duration_sec"] > 1.0
        assert chroma_body["pitch_engine"] in {"pyin", "crepe_onnx"}

        # 2. Vocal + reference DTW alignment (+3 semitones -> Eb Major).
        dtw_resp = client.post(
            "/api/v1/align/vocal",
            files={
                "vocal_file": ("user_plus3.wav", user_shifted_plus3_wav, "audio/wav"),
                "reference_file": ("ref_c_major.wav", ref_c_major_wav, "audio/wav"),
            },
            data={"original_key": "C Major", "pitch_backend": "pyin"},
        )
        assert dtw_resp.status_code == 200, dtw_resp.text
        dtw_body = dtw_resp.json()
        assert dtw_body["mode"] == "dtw"
        assert dtw_body["semitone_shift"] == 3
        assert dtw_body["octave_offset"] == 0
        assert dtw_body["original_key"] == "C Major"
        assert dtw_body["target_key"] == "Eb Major"
        assert dtw_body["key_signature"] == {
            "count": 3,
            "type": "flat",
            "accidentals": ["Bb", "Eb", "Ab"],
        }
        assert dtw_body["matched_segment"] is not None
        assert dtw_body["confidence"] > 0.5
        assert dtw_body["pitch_engine"] == "pyin"

        # 3. Silent WAV -> HTTP 422.
        silent_resp = client.post(
            "/api/v1/align/vocal",
            files={"vocal_file": ("silent.wav", silent_wav, "audio/wav")},
            data={"pitch_backend": "pyin"},
        )
        assert silent_resp.status_code == 422

        # 4. Invalid original_key -> HTTP 422.
        bad_key_resp = client.post(
            "/api/v1/align/vocal",
            files={"vocal_file": ("d_major.wav", d_major_wav, "audio/wav")},
            data={"original_key": "NotAKey", "pitch_backend": "pyin"},
        )
        assert bad_key_resp.status_code == 422

        # 5. Song-bound alignment against a ChordPro song (chroma_fallback with original_key).
        create_song = client.post(
            "/api/v1/songs/from-chordpro",
            json={
                "title": "Demo ChordPro",
                "original_key": "C Major",
                "chordpro_text": "{title: Demo ChordPro}\n[C]Hello [G]world [Am]again [F]now",
            },
        )
        assert create_song.status_code == 201
        song_id = create_song.json()["id"]

        song_chroma_resp = client.post(
            f"/api/v1/songs/{song_id}/align-vocal",
            files={"vocal_file": ("d_major.wav", d_major_wav, "audio/wav")},
            data={"pitch_backend": "pyin"},
        )
        assert song_chroma_resp.status_code == 200, song_chroma_resp.text
        song_chroma_body = song_chroma_resp.json()
        assert song_chroma_body["mode"] == "chroma_fallback"
        assert song_chroma_body["original_key"] == "C Major"
        assert song_chroma_body["semitone_shift"] is not None
        assert song_chroma_body["key_signature"] is not None

        # 6. Song-bound alignment automatically upgrades to DTW when vocal_pitch_npy exists.
        ref_contour = _build_step_contour(
            (60, 62, 64, 67, 69, 67, 64, 60),
            note_dur_sec=0.35,
            hop_sec=0.01,
        )
        rel_npy = f"songs/{song_id}/vocal_pitch.npy"
        save_pitch_contour(cfg.data_dir / rel_npy, ref_contour)
        upsert_asset(
            cfg.db_path,
            song_id=song_id,
            asset_type="vocal_pitch_npy",
            rel_path=rel_npy,
        )

        song_dtw_resp = client.post(
            f"/api/v1/songs/{song_id}/align-vocal",
            files={"vocal_file": ("user_plus3.wav", user_shifted_plus3_wav, "audio/wav")},
            data={"pitch_backend": "pyin"},
        )
        assert song_dtw_resp.status_code == 200, song_dtw_resp.text
        song_dtw_body = song_dtw_resp.json()
        assert song_dtw_body["mode"] == "dtw"
        assert song_dtw_body["semitone_shift"] == 3
        assert song_dtw_body["target_key"] == "Eb Major"
