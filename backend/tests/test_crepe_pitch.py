"""Tests for CREPE ONNX pitch tracker, pyin fallback, and pitch conversion helpers."""

from __future__ import annotations

import importlib.util
import math
import wave
from pathlib import Path
from typing import Any

import pytest

from rameau.config import Settings
from rameau.engines.crepe_pitch import (
    CrepePitchTracker,
    hz_to_midi,
    load_pitch_contour,
    midi_to_hz,
    midi_to_note_name,
    save_pitch_contour,
)


def _has_numpy() -> bool:
    return importlib.util.find_spec("numpy") is not None


def _has_pyin_stack() -> bool:
    return (
        importlib.util.find_spec("numpy") is not None
        and importlib.util.find_spec("librosa") is not None
        and importlib.util.find_spec("soundfile") is not None
    )


def _find_crepe_onnx_model() -> Path | None:
    candidates = [
        Path("/root/Projects/Rameau/models/crepe-tiny.onnx"),
        Path(__file__).resolve().parents[2] / "models" / "crepe-tiny.onnx",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _has_crepe_onnx_stack() -> bool:
    return (
        importlib.util.find_spec("numpy") is not None
        and importlib.util.find_spec("soundfile") is not None
        and importlib.util.find_spec("onnxruntime") is not None
        and _find_crepe_onnx_model() is not None
    )


def _write_melody_wav(
    wav_path: Path,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
) -> tuple[list[tuple[str, float, float, float]], list[tuple[float, float]]]:
    """Synthesize a clean multi-note harmonic melody (C4, E4, G4, A4) with silences."""
    import numpy as np

    notes: list[tuple[str, float]] = [
        ("C4", 261.63),
        ("E4", 329.63),
        ("G4", 392.00),
        ("A4", 440.00),
    ]
    note_dur = 0.6
    silence_dur = 0.3
    note_samples = round(sample_rate * note_dur)
    silence_samples = round(sample_rate * silence_dur)
    fade_samples = round(sample_rate * 0.015)

    t = np.arange(note_samples, dtype=np.float64) / float(sample_rate)
    envelope = np.ones(note_samples, dtype=np.float64)
    envelope[:fade_samples] = np.linspace(0.0, 1.0, fade_samples)
    envelope[-fade_samples:] = np.linspace(1.0, 0.0, fade_samples)

    chunks: list[np.ndarray] = []
    note_intervals: list[tuple[str, float, float, float]] = []
    silent_intervals: list[tuple[float, float]] = []
    cursor_sec = 0.0

    for idx, (name, freq_hz) in enumerate(notes):
        sig = (
            np.sin(2.0 * np.pi * freq_hz * t)
            + 0.4 * np.sin(2.0 * np.pi * (2.0 * freq_hz) * t)
            + 0.2 * np.sin(2.0 * np.pi * (3.0 * freq_hz) * t)
        )
        peak = float(np.max(np.abs(sig))) or 1.0
        chunks.append((sig / peak) * 0.8 * envelope)
        note_intervals.append((name, freq_hz, cursor_sec, cursor_sec + note_dur))
        cursor_sec += note_dur

        if idx < len(notes) - 1:
            chunks.append(np.zeros(silence_samples, dtype=np.float64))
            silent_intervals.append((cursor_sec, cursor_sec + silence_dur))
            cursor_sec += silence_dur

    mono = np.concatenate(chunks)
    if channels > 1:
        interleaved = np.repeat(mono[:, None], channels, axis=1).reshape(-1)
    else:
        interleaved = mono

    pcm = np.clip(interleaved * 32767.0, -32768.0, 32767.0).astype("<i2")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())

    return note_intervals, silent_intervals


def _assert_contour_matches_melody(
    contour: Any,
    note_intervals: list[tuple[str, float, float, float]],
    silent_intervals: list[tuple[float, float]],
    *,
    max_cents_error: float = 20.0,
) -> None:
    import numpy as np

    assert contour.ndim == 2
    assert contour.shape[1] == 3
    assert contour.dtype == np.float32

    times = contour[:, 0]
    freqs = contour[:, 1]

    for sil_start, sil_end in silent_intervals:
        mask = (times >= sil_start + 0.08) & (times <= sil_end - 0.08)
        assert int(np.sum(mask)) >= 5
        assert np.all(freqs[mask] == 0.0), f"Non-zero f0 in silence [{sil_start}, {sil_end}]"

    for name, expected_hz, start_sec, end_sec in note_intervals:
        mask = (times >= start_sec + 0.10) & (times <= end_sec - 0.10)
        seg_freqs = freqs[mask]
        voiced = seg_freqs[seg_freqs > 0.0]
        assert voiced.size >= 10, f"Too few voiced frames for note {name}: {voiced.size}"
        median_hz = float(np.median(voiced))
        cents_error = abs(1200.0 * math.log2(median_hz / expected_hz))
        assert cents_error < max_cents_error, (
            f"Note {name}: expected {expected_hz:.2f} Hz, got median {median_hz:.2f} Hz "
            f"({cents_error:.2f} cents error >= {max_cents_error})"
        )


def test_hz_to_midi_and_midi_to_hz_roundtrip() -> None:
    assert hz_to_midi(440.0) == pytest.approx(69.0, abs=1e-9)
    assert hz_to_midi(220.0) == pytest.approx(57.0, abs=1e-9)
    assert hz_to_midi(880.0) == pytest.approx(81.0, abs=1e-9)
    assert hz_to_midi(261.6255653005986) == pytest.approx(60.0, abs=1e-6)

    assert midi_to_hz(69.0) == pytest.approx(440.0, abs=1e-9)
    assert midi_to_hz(57.0) == pytest.approx(220.0, abs=1e-9)
    assert midi_to_hz(60.0) == pytest.approx(261.6255653005986, abs=1e-6)

    for freq in (65.41, 130.81, 261.63, 329.63, 392.00, 440.00, 1046.50):
        assert midi_to_hz(hz_to_midi(freq)) == pytest.approx(freq, rel=1e-9)

    for bad_freq in (0.0, -1.0, -440.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            hz_to_midi(bad_freq)

    for bad_midi in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            midi_to_hz(bad_midi)


def test_midi_to_note_name_formatting() -> None:
    assert midi_to_note_name(60) == "C4"
    assert midi_to_note_name(61) == "C#4"
    assert midi_to_note_name(69) == "A4"
    assert midi_to_note_name(48) == "C3"
    assert midi_to_note_name(72) == "C5"
    assert midi_to_note_name(0) == "C-1"
    assert midi_to_note_name(60.35) == "C4"
    assert midi_to_note_name(60.65) == "C#4"

    with pytest.raises(ValueError):
        midi_to_note_name(float("nan"))


def test_crepe_pitch_tracker_defaults_and_validation(tmp_path: Path) -> None:
    tracker = CrepePitchTracker()
    assert tracker.model_path is None
    assert tracker.device == "CPU"
    assert tracker.hop_ms == 10.0
    assert tracker.confidence_threshold == 0.5
    assert tracker.silence_rms_threshold == 1e-4
    assert tracker.batch_size == 256
    assert tracker.intra_op_threads == 4

    custom_model = tmp_path / "models" / "crepe-tiny.onnx"
    custom = CrepePitchTracker(
        model_path=custom_model,
        device="GPU",
        hop_ms=20.0,
        confidence_threshold=0.65,
        silence_rms_threshold=1e-3,
        batch_size=128,
        intra_op_threads=2,
    )
    assert custom.model_path == custom_model
    assert custom.device == "GPU"
    assert custom.hop_ms == 20.0
    assert custom.confidence_threshold == 0.65
    assert custom.silence_rms_threshold == 1e-3
    assert custom.batch_size == 128
    assert custom.intra_op_threads == 2

    with pytest.raises(ValueError):
        CrepePitchTracker(hop_ms=0.0)
    with pytest.raises(ValueError):
        CrepePitchTracker(confidence_threshold=1.5)
    with pytest.raises(ValueError):
        CrepePitchTracker(silence_rms_threshold=-0.1)
    with pytest.raises(ValueError):
        CrepePitchTracker(batch_size=0)
    with pytest.raises(ValueError):
        CrepePitchTracker(intra_op_threads=0)

    with pytest.raises(FileNotFoundError):
        tracker.extract_contour(tmp_path / "missing.wav")

    dummy_file = tmp_path / "dummy.wav"
    dummy_file.write_bytes(b"")
    with pytest.raises(ValueError):
        tracker.extract_contour(dummy_file, backend="invalid")  # type: ignore[arg-type]


def test_settings_resolved_crepe_model_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAMEAU_CREPE_MODEL_PATH", raising=False)
    monkeypatch.delenv("RAMEAU_ONNX_INTRA_THREADS", raising=False)
    default_settings = Settings(_env_file=None, models_dir=tmp_path / "models")
    assert default_settings.onnx_intra_threads == 4
    assert default_settings.resolved_crepe_model_path == tmp_path / "models" / "crepe-tiny.onnx"

    explicit_path = tmp_path / "custom" / "crepe-small.onnx"
    override_settings = Settings(
        _env_file=None,
        models_dir=tmp_path / "models",
        crepe_model_path=explicit_path,
        onnx_intra_threads=2,
    )
    assert override_settings.onnx_intra_threads == 2
    assert override_settings.resolved_crepe_model_path == explicit_path


@pytest.mark.skipif(not _has_numpy(), reason="numpy not installed")
def test_save_and_load_pitch_contour_roundtrip(tmp_path: Path) -> None:
    import numpy as np

    contour = np.array(
        [
            [0.00, 0.0, 0.0],
            [0.01, 261.63, 0.92],
            [0.02, 440.00, 0.98],
        ],
        dtype=np.float32,
    )
    npy_path = tmp_path / "nested" / "pitch.npy"
    saved = save_pitch_contour(npy_path, contour)
    assert saved == npy_path
    assert npy_path.is_file()

    loaded = load_pitch_contour(npy_path)
    assert loaded.dtype == np.float32
    assert loaded.shape == (3, 3)
    assert np.allclose(loaded, contour)

    with pytest.raises(ValueError):
        save_pitch_contour(tmp_path / "bad.npy", np.zeros((5, 2), dtype=np.float32))

    corrupt_path = tmp_path / "corrupt.npy"
    np.save(corrupt_path, np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        load_pitch_contour(corrupt_path)

    with pytest.raises(FileNotFoundError):
        load_pitch_contour(tmp_path / "does_not_exist.npy")


@pytest.mark.skipif(
    not _has_pyin_stack(),
    reason="numpy/librosa/soundfile not installed",
)
def test_pyin_backend_tracks_melody_and_gates_silence(tmp_path: Path) -> None:
    wav_path = tmp_path / "melody.wav"
    npy_path = tmp_path / "contours" / "pyin_pitch.npy"
    note_intervals, silent_intervals = _write_melody_wav(wav_path, sample_rate=16000)

    tracker = CrepePitchTracker(model_path=None, hop_ms=10.0)
    result = tracker.track(wav_path, npy_path, backend="pyin")

    assert result.npy_path == npy_path
    assert npy_path.is_file()
    assert result.engine == "pyin"
    assert result.hop_ms == 10.0
    assert result.frame_count > 0
    assert result.voiced_frame_count > 0
    assert result.duration_sec == pytest.approx(3.3, abs=0.05)

    loaded = load_pitch_contour(npy_path)
    assert loaded.shape == (result.frame_count, 3)
    _assert_contour_matches_melody(
        loaded,
        note_intervals,
        silent_intervals,
        max_cents_error=20.0,
    )

    # Auto mode without model_path falls back cleanly to pyin.
    auto_contour, auto_engine, _provider, _dur = tracker.extract_contour(
        wav_path,
        backend="auto",
    )
    assert auto_engine == "pyin"
    assert auto_contour.shape == loaded.shape


@pytest.mark.skipif(
    not _has_crepe_onnx_stack(),
    reason="onnxruntime/soundfile/numpy or models/crepe-tiny.onnx not available",
)
def test_crepe_onnx_backend_tracks_melody_and_gates_silence(tmp_path: Path) -> None:
    model_path = _find_crepe_onnx_model()
    assert model_path is not None

    wav_path = tmp_path / "melody_crepe.wav"
    npy_path = tmp_path / "contours" / "crepe_pitch.npy"
    note_intervals, silent_intervals = _write_melody_wav(wav_path, sample_rate=16000)

    tracker = CrepePitchTracker(
        model_path=model_path,
        device="CPU",
        hop_ms=10.0,
        intra_op_threads=4,
    )
    result = tracker.track(wav_path, npy_path, backend="crepe_onnx")

    assert result.npy_path == npy_path
    assert npy_path.is_file()
    assert result.engine == "crepe_onnx"
    assert result.provider == "CPUExecutionProvider"
    assert result.hop_ms == 10.0
    assert result.frame_count > 0
    assert result.voiced_frame_count > 0
    assert result.duration_sec == pytest.approx(3.3, abs=0.05)

    loaded = load_pitch_contour(npy_path)
    assert loaded.shape == (result.frame_count, 3)
    _assert_contour_matches_melody(
        loaded,
        note_intervals,
        silent_intervals,
        max_cents_error=20.0,
    )
