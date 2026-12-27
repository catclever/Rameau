"""Tests for Basic Pitch ONNX instrumental transcription, Skyline extraction, and dual-track sheets."""

from __future__ import annotations

import io
import itertools
import json
import math
import sys
import types
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rameau import worker as worker_module
from rameau.config import Settings
from rameau.db import connect, init_db
from rameau.engines.basic_pitch_ext import (
    ANNOT_N_FRAMES,
    AUDIO_N_SAMPLES,
    BASIC_PITCH_SAMPLE_RATE,
    CONTOUR_OUTPUT_NAME,
    FRAME_DURATION_SEC,
    INPUT_NAME,
    MIDI_OFFSET,
    NOTE_OUTPUT_NAME,
    ONSET_OUTPUT_NAME,
    BasicPitchExtractor,
    PolyphonicNote,
    decode_polyphonic_notes,
    extract_skyline_melody,
)
from rameau.engines.chordino import ChordExtractionResult, ChordSegment
from rameau.engines.key_align import KeyEstimate
from rameau.engines.quantizer import MelodyQuantizationResult, NoteEvent
from rameau.engines.vocal_sep import VocalSeparationResult
from rameau.main import create_app
from rameau.services.jobs import enqueue_job, find_active_song_job
from rameau.services.songs import (
    create_audio_song,
    create_chordpro_song,
    get_asset,
    get_song_detail,
    update_song_status,
    upsert_asset,
)
from rameau.worker import Worker, default_handlers


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        _env_file=None,
        data_dir=data_dir,
        db_path=data_dir / "rameau.db",
        models_dir=tmp_path / "models",
        frontend_dist_dir=tmp_path / "frontend_dist",
        cors_origins=["http://localhost:5173"],
    )


def _make_wav_bytes(
    *,
    sample_rate: int = BASIC_PITCH_SAMPLE_RATE,
    duration_sec: float = 1.8,
    freq_hz: float = 440.0,
) -> bytes:
    frame_count = int(sample_rate * duration_sec)
    t = np.arange(frame_count, dtype=np.float32) / float(sample_rate)
    samples = (0.4 * np.sin(2.0 * math.pi * freq_hz * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())
    return buf.getvalue()


def test_settings_resolved_basic_pitch_model_path(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, models_dir=tmp_path / "models")
    assert cfg.resolved_basic_pitch_model_path == tmp_path / "models" / "basic_pitch_nmp.onnx"

    custom = tmp_path / "custom_bp.onnx"
    cfg_custom = Settings(
        _env_file=None,
        models_dir=tmp_path / "models",
        basic_pitch_model_path=custom,
    )
    assert cfg_custom.resolved_basic_pitch_model_path == custom


def test_basic_pitch_extractor_named_outputs_and_ort_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "basic_pitch_nmp.onnx"
    model_path.write_bytes(b"fake-onnx")
    wav_path = tmp_path / "inst.wav"
    wav_path.write_bytes(_make_wav_bytes(duration_sec=1.4))

    captured: dict[str, Any] = {}

    class _FakeNode:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.enable_cpu_mem_arena = True
            self.enable_mem_pattern = True

    class _FakeInferenceSession:
        def __init__(
            self,
            path: str,
            *,
            sess_options: _FakeSessionOptions,
            providers: list[str],
        ) -> None:
            captured["model_path"] = path
            captured["sess_options"] = sess_options
            captured["providers"] = providers

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        # Intentionally reversed positional order (:2, :1, :0) vs (:0, :1, :2)
        def get_outputs(self) -> list[_FakeNode]:
            return [
                _FakeNode(CONTOUR_OUTPUT_NAME),
                _FakeNode(NOTE_OUTPUT_NAME),
                _FakeNode(ONSET_OUTPUT_NAME),
            ]

        def run(
            self,
            output_names: list[str],
            feed: dict[str, Any],
        ) -> list[np.ndarray]:
            captured["requested_output_names"] = list(output_names)
            x = feed[INPUT_NAME]
            captured["input_shape"] = x.shape
            captured["input_dtype"] = str(x.dtype)
            batch = x.shape[0]

            onset = np.zeros((batch, ANNOT_N_FRAMES, 88), dtype=np.float32)
            note = np.zeros((batch, ANNOT_N_FRAMES, 88), dtype=np.float32)
            contour = np.zeros((batch, ANNOT_N_FRAMES, 264), dtype=np.float32)

            a4_bin = 69 - MIDI_OFFSET
            # Note 1: onset at frame 20 (trimmed frame 5), sustained 20..50 with 1-frame dip at 35
            onset[0, 20, a4_bin] = 0.82
            note[0, 19:50, a4_bin] = 0.74
            note[0, 35, a4_bin] = 0.15  # 1-frame dip tolerance

            # Note 2: repeated same-pitch onset at frame 55, sustained 55..85
            onset[0, 55, a4_bin] = 0.79
            note[0, 55:85, a4_bin] = 0.71

            # Short micro-blip (< 0.10s) at C5: 3 frames ~ 0.035s -> discarded
            c5_bin = 72 - MIDI_OFFSET
            onset[0, 95, c5_bin] = 0.85
            note[0, 95:98, c5_bin] = 0.80

            by_name = {
                ONSET_OUTPUT_NAME: onset,
                NOTE_OUTPUT_NAME: note,
                CONTOUR_OUTPUT_NAME: contour,
            }
            return [by_name[name] for name in output_names]

    fake_ort = types.SimpleNamespace(
        SessionOptions=_FakeSessionOptions,
        InferenceSession=_FakeInferenceSession,
        get_available_providers=lambda: ["CPUExecutionProvider"],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    extractor = BasicPitchExtractor(model_path, device="CPU", intra_op_threads=4)
    notes, engine_name, provider_name, duration_sec = extractor.transcribe_notes(wav_path)

    assert engine_name == "basic_pitch_onnx"
    assert provider_name == "CPUExecutionProvider"
    assert duration_sec == pytest.approx(1.4, abs=0.02)
    assert captured["requested_output_names"] == [
        ONSET_OUTPUT_NAME,
        NOTE_OUTPUT_NAME,
        CONTOUR_OUTPUT_NAME,
    ]
    assert captured["input_shape"][1:] == (AUDIO_N_SAMPLES, 1)
    assert captured["input_dtype"] == "float32"

    opts = captured["sess_options"]
    assert opts.intra_op_num_threads == 4
    assert opts.inter_op_num_threads == 1
    assert opts.enable_cpu_mem_arena is False
    assert opts.enable_mem_pattern is False

    # Two separated A4 notes (micro-blip at C5 discarded; 1-frame dip tolerated)
    assert len(notes) == 2
    assert all(n.midi == 69 for n in notes)
    assert notes[0].end_sec <= notes[1].start_sec + 1e-4
    assert notes[0].end_sec - notes[0].start_sec >= 0.30
    assert notes[1].end_sec - notes[1].start_sec >= 0.30

    assert extractor._session is not None
    extractor.close()
    assert extractor._session is None


def test_decode_polyphonic_notes_splits_repeated_same_pitch_and_filters_short() -> None:
    note_probs = np.zeros((100, 88), dtype=np.float32)
    onset_probs = np.zeros((100, 88), dtype=np.float32)
    g4_bin = 67 - MIDI_OFFSET

    # Continuous note_probs across two onset peaks at frames 10 and 40 -> must split into 2 notes
    note_probs[10:70, g4_bin] = 0.75
    onset_probs[10, g4_bin] = 0.85
    onset_probs[40, g4_bin] = 0.80

    notes = decode_polyphonic_notes(
        note_probs,
        onset_probs,
        onset_threshold=0.5,
        frame_threshold=0.3,
        min_note_len_sec=0.10,
    )
    assert len(notes) == 2
    assert notes[0].start_sec == pytest.approx(10 * FRAME_DURATION_SEC, abs=1e-3)
    assert notes[0].end_sec == pytest.approx(40 * FRAME_DURATION_SEC, abs=1e-3)
    assert notes[1].start_sec == pytest.approx(40 * FRAME_DURATION_SEC, abs=1e-3)
    assert notes[1].end_sec == pytest.approx(70 * FRAME_DURATION_SEC, abs=1e-3)


def test_extract_skyline_melody_polyphonic_collapse_and_16th_quantization() -> None:
    # At 120 BPM with beat_offset_sec=0.25:
    # 1 beat = 0.50s, 16th step = 0.125s, dotted-eighth (0.75 beat) = 0.375s, dotted-quarter (1.5 beat) = 0.75s
    poly_notes = [
        # Bass/chord pad below melodic register (MIDI 36) + simultaneous chord C4/E4/G4
        PolyphonicNote(0.25, 0.625, 36, 0.90),
        PolyphonicNote(0.25, 0.625, 60, 0.80),
        PolyphonicNote(0.25, 0.625, 64, 0.78),
        PolyphonicNote(0.25, 0.625, 67, 0.76),  # top voice G4, 0.375s = dotted-eighth (0.75 beat)
        # Weak harmonic ghost above G4 -> suppressed (< 0.35 * 0.80)
        PolyphonicNote(0.25, 0.625, 79, 0.12),
        # Next note: A4 dotted-quarter (0.75s = 1.5 beats) + tiny micro-blip (< 0.09s)
        PolyphonicNote(0.625, 1.375, 69, 0.85),
        PolyphonicNote(1.40, 1.45, 72, 0.70),  # 0.05s micro-blip -> dropped
        # Decaying high chord tail vs freshly attacked lead note
        PolyphonicNote(1.50, 3.00, 76, 0.36),  # starts at 1.50, decays by 2.25
        PolyphonicNote(2.25, 2.75, 72, 0.90),  # freshly attacked C5 at 2.25..2.75
    ]

    skyline = extract_skyline_melody(
        poly_notes,
        tempo_bpm=120.0,
        beat_offset_sec=0.25,
        grid_subdivision=16,
    )
    assert len(skyline) >= 4
    # Strictly non-overlapping
    for prev, cur in itertools.pairwise(skyline):
        assert prev.end_sec <= cur.start_sec + 1e-6
        assert (prev.start_beat or 0.0) + (prev.beats or 0.0) <= (cur.start_beat or 0.0) + 1e-6

    assert skyline[0].midi == 67
    assert skyline[0].start_beat == pytest.approx(0.0, abs=1e-4)
    assert skyline[0].beats == pytest.approx(0.75, abs=1e-4)

    assert skyline[1].midi == 69
    assert skyline[1].start_beat == pytest.approx(0.75, abs=1e-4)
    assert skyline[1].beats == pytest.approx(1.5, abs=1e-4)

    # Decaying E5 wins initially at 1.50..2.25, then freshly attacked louder C5 wins at 2.25..2.75
    assert any(n.midi == 76 and n.start_sec == pytest.approx(1.50, abs=0.05) for n in skyline)
    assert any(n.midi == 72 and n.start_sec == pytest.approx(2.25, abs=0.05) for n in skyline)

    # Fallback when all notes lie outside MIDI 48-96
    bass_only = [PolyphonicNote(0.0, 0.5, 40, 0.8), PolyphonicNote(0.5, 1.0, 43, 0.8)]
    bass_skyline = extract_skyline_melody(bass_only, tempo_bpm=120.0)
    assert [n.midi for n in bass_skyline] == [40, 43]


def test_real_basic_pitch_onnx_smoke_on_440hz_sine(tmp_path: Path) -> None:
    real_model = Path(__file__).resolve().parents[2] / "models" / "basic_pitch_nmp.onnx"
    if not real_model.is_file():
        pytest.skip("Real basic_pitch_nmp.onnx model not present")

    wav_path = tmp_path / "a4_440.wav"
    wav_path.write_bytes(_make_wav_bytes(duration_sec=1.5, freq_hz=440.0))

    extractor = BasicPitchExtractor(real_model, device="CPU", intra_op_threads=2)
    try:
        notes, engine_name, provider_name, duration_sec = extractor.transcribe_notes(wav_path)
    finally:
        extractor.close()

    assert engine_name == "basic_pitch_onnx"
    assert provider_name == "CPUExecutionProvider"
    assert duration_sec == pytest.approx(1.5, abs=0.02)
    assert any(n.midi == 69 for n in notes)


def _install_fake_pipeline_with_basic_pitch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    calls: dict[str, Any] | None = None,
) -> dict[str, Any]:
    recorded = calls if calls is not None else {}
    recorded.setdefault("bp_init", [])
    recorded.setdefault("bp_closed", 0)
    recorded.setdefault("mdx_calls", 0)

    def _fake_normalize(
        input_path: Path,
        output_wav_path: Path,
        *,
        sample_rate: int = 44100,
        channels: int = 1,
    ) -> Path:
        del input_path, sample_rate, channels
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        output_wav_path.write_bytes(_make_wav_bytes(sample_rate=44100, duration_sec=16.0))
        return output_wav_path

    class _FakeChordino:
        def extract_chords(self, audio_path: Path, *, duration_sec: float | None = None) -> ChordExtractionResult:
            del audio_path
            return ChordExtractionResult(
                segments=[
                    ChordSegment(0.0, 2.0, "C", 0.9),
                    ChordSegment(2.0, 6.0, "Am", 0.9),
                    ChordSegment(6.0, 12.0, "F", 0.9),
                    ChordSegment(12.0, 16.0, "G", 0.9),
                ],
                duration_sec=duration_sec or 16.0,
                engine="chordino",
            )

    class _FakeKeyAligner:
        def estimate_key(self, *, audio_path: Path | None = None, chords: Any = None) -> KeyEstimate:
            del audio_path, chords
            return KeyEstimate(key="C Major", confidence=0.95)

    class _FakeMdxSeparator:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def separate(
            self,
            audio_path: Path,
            output_dir: Path,
            *,
            save_instrumental: bool = True,
        ) -> VocalSeparationResult:
            del audio_path, save_instrumental
            recorded["mdx_calls"] += 1
            output_dir.mkdir(parents=True, exist_ok=True)
            vocals_path = output_dir / "vocals.wav"
            vocals_path.write_bytes(_make_wav_bytes(duration_sec=0.5))
            inst_path = output_dir / "instrumental.wav"
            inst_path.write_bytes(_make_wav_bytes(duration_sec=0.5))
            return VocalSeparationResult(
                vocals_path=vocals_path,
                instrumental_path=inst_path,
                duration_sec=16.0,
                sample_rate=44100,
                engine="mdx_vocal_sep",
                provider="CPUExecutionProvider",
                chunk_count=1,
            )

        def close(self) -> None:
            pass

    class _FakeCrepeTracker:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def extract_contour(self, audio_path: Path, *, backend: str = "auto") -> tuple[Any, str, str, float]:
            del audio_path, backend
            contour = np.array(
                [
                    [2.50, 261.63, 0.95],
                    [3.00, 329.63, 0.92],
                    [3.50, 392.00, 0.91],
                ],
                dtype=np.float32,
            )
            return contour, "crepe_onnx", "CPUExecutionProvider", 16.0

    def _fake_segment_pitch_contour(
        contour: Any,
        *,
        audio_path: Path | None = None,
        tempo_bpm: float | None = None,
        grid_subdivision: int = 16,
        detail_level: str = "clean",
        key_name: str | None = None,
        timed_chords: Sequence[Any] | None = None,
    ) -> MelodyQuantizationResult:
        del contour, audio_path, tempo_bpm, detail_level, key_name, timed_chords
        return MelodyQuantizationResult(
            notes=[
                NoteEvent(2.5, 3.0, 60, 60.0, 0.95, beats=1.0, start_beat=4.5),
                NoteEvent(3.0, 3.5, 64, 64.0, 0.92, beats=1.0, start_beat=5.5),
                NoteEvent(3.5, 4.0, 67, 67.0, 0.91, beats=1.0, start_beat=6.5),
            ],
            tempo_bpm=120.0,
            grid_subdivision=grid_subdivision,
            duration_sec=16.0,
            beat_offset_sec=0.25,
        )

    class _FakeBasicPitchExtractor:
        def __init__(
            self,
            model_path: Path | None = None,
            device: str = "CPU",
            intra_op_threads: int = 4,
        ) -> None:
            recorded["bp_init"].append(
                {
                    "model_path": model_path,
                    "device": device,
                    "intra_op_threads": intra_op_threads,
                }
            )

        def transcribe_notes(self, audio_path: Path, **_kwargs: Any) -> tuple[list[PolyphonicNote], str, str, float]:
            assert audio_path.is_file()
            return (
                [
                    # Intro line [0..2s]: C4 + E4 -> skyline E4 (64)
                    PolyphonicNote(0.25, 0.75, 60, 0.70),
                    PolyphonicNote(0.25, 0.75, 64, 0.75),
                    PolyphonicNote(0.75, 1.25, 67, 0.80),  # G4
                    # Lyric line [2..6s]: A4
                    PolyphonicNote(2.50, 3.00, 69, 0.85),
                    # Interlude [6..12s]: C5
                    PolyphonicNote(7.00, 7.75, 72, 0.88),
                ],
                "basic_pitch_onnx",
                "CPUExecutionProvider",
                16.0,
            )

        def close(self) -> None:
            recorded["bp_closed"] += 1

    monkeypatch.setattr(worker_module, "normalize_to_wav", _fake_normalize)
    monkeypatch.setattr(worker_module, "ChordinoExtractor", _FakeChordino)
    monkeypatch.setattr(worker_module, "KeyAligner", _FakeKeyAligner)
    monkeypatch.setattr(worker_module, "MdxVocalSeparator", _FakeMdxSeparator)
    monkeypatch.setattr(worker_module, "CrepePitchTracker", _FakeCrepeTracker)
    monkeypatch.setattr(worker_module, "segment_pitch_contour", _fake_segment_pitch_contour)
    monkeypatch.setattr(worker_module, "BasicPitchExtractor", _FakeBasicPitchExtractor)
    return recorded


def test_worker_extract_instrumental_melody_cached_full_and_failure_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "extract_instrumental_melody" in default_handlers()

    settings = _make_settings(tmp_path)
    settings.ensure_dirs()
    init_db(settings.db_path)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    settings.resolved_basic_pitch_model_path.write_bytes(b"fake-bp-onnx")

    recorded = _install_fake_pipeline_with_basic_pitch(monkeypatch)

    # Song 1: stem_instrumental already on disk + cached chords.json -> runs Basic Pitch directly
    song1, _j1 = create_audio_song(
        settings.db_path,
        title="Cached Stem Song",
        artist=None,
        source_ref="/tmp/ignored1.wav",
    )
    s1_id = song1["id"]
    s1_dir = settings.songs_dir / s1_id
    s1_dir.mkdir(parents=True, exist_ok=True)
    inst_wav = s1_dir / "instrumental.wav"
    inst_wav.write_bytes(_make_wav_bytes(duration_sec=0.5))
    (s1_dir / "chords.json").write_text(
        json.dumps({"tempo_bpm": 120.0, "beat_offset_sec": 0.25, "time_signature": "4/4"}),
        encoding="utf-8",
    )
    upsert_asset(
        settings.db_path,
        song_id=s1_id,
        asset_type="stem_instrumental",
        rel_path=f"songs/{s1_id}/instrumental.wav",
    )
    update_song_status(settings.db_path, s1_id, status="ready", original_key="C Major")
    conn = connect(settings.db_path)
    try:
        conn.execute("UPDATE jobs SET status = 'completed' WHERE song_id = ?", (s1_id,))
        conn.commit()
    finally:
        conn.close()

    job1 = enqueue_job(settings.db_path, job_type="extract_instrumental_melody", song_id=s1_id)
    worker = Worker(settings, worker_id="bp-worker")
    res1 = worker.run_once()
    assert res1 is not None
    assert res1["id"] == job1["id"]
    assert res1["status"] == "completed", res1.get("error")
    assert recorded["mdx_calls"] == 0
    assert recorded["bp_closed"] == 1

    inst_json = json.loads((s1_dir / "instrumental_notes.json").read_text(encoding="utf-8"))
    assert inst_json["tempo_bpm"] == 120.0
    assert inst_json["beat_offset_sec"] == 0.25
    assert inst_json["time_signature"] == "4/4"
    assert inst_json["engine"] == "basic_pitch_onnx"
    assert inst_json["provider"] == "CPUExecutionProvider"
    assert len(inst_json["polyphonic_notes"]) == 5
    assert len(inst_json["skyline_notes"]) == 4
    assert get_asset(settings.db_path, s1_id, "instrumental_notes_json") is not None

    # Song 2: no stem_instrumental yet -> runs full vocal+instrumental pipeline
    song2, _j2 = create_audio_song(
        settings.db_path,
        title="No Stem Song",
        artist=None,
        source_ref="/tmp/ignored2.wav",
    )
    s2_id = song2["id"]
    s2_dir = settings.songs_dir / s2_id
    s2_dir.mkdir(parents=True, exist_ok=True)
    (s2_dir / "source.wav").write_bytes(_make_wav_bytes(duration_sec=0.5))
    update_song_status(settings.db_path, s2_id, status="ready", original_key="C Major")
    conn = connect(settings.db_path)
    try:
        conn.execute("UPDATE jobs SET status = 'completed' WHERE song_id = ?", (s2_id,))
        conn.commit()
    finally:
        conn.close()

    enqueue_job(settings.db_path, job_type="extract_instrumental_melody", song_id=s2_id)
    res2 = worker.run_once()
    assert res2 is not None
    assert res2["status"] == "completed", res2.get("error")
    assert recorded["mdx_calls"] == 1
    assert get_asset(settings.db_path, s2_id, "melody_notes_json") is not None
    assert get_asset(settings.db_path, s2_id, "instrumental_notes_json") is not None

    # Song 1 failure safety: broken BasicPitchExtractor must NOT mark ready song 'failed'
    class _BrokenBP:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def transcribe_notes(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("BP ONNX error")

        def close(self) -> None:
            pass

    monkeypatch.setattr(worker_module, "BasicPitchExtractor", _BrokenBP)
    bad_job = enqueue_job(settings.db_path, job_type="extract_instrumental_melody", song_id=s1_id)
    failed = worker.run_once()
    assert failed is not None
    assert failed["id"] == bad_job["id"]
    assert failed["status"] == "failed"
    assert "BP ONNX error" in (failed["error"] or "")

    song1_after = get_song_detail(settings.db_path, s1_id)
    assert song1_after is not None
    assert song1_after["status"] == "ready"


def test_api_extract_instrumental_and_dual_track_sheet_transposition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    _install_fake_pipeline_with_basic_pitch(monkeypatch)

    with TestClient(app) as client:
        # 1. 404 for unknown song
        assert client.post("/api/v1/songs/missing/extract-instrumental").status_code == 404

        # 2. 409 for ChordPro song
        cho = create_chordpro_song(
            settings.db_path,
            title="ChordPro Only",
            artist=None,
            original_key=None,
            chordpro_text="{title: Test}\n[C]Hello",
        )
        assert client.post(f"/api/v1/songs/{cho['id']}/extract-instrumental").status_code == 409

        # 3. Analyze audio song with LRC having Intro + Lyric + Interlude
        src_wav = tmp_path / "song.wav"
        src_wav.write_bytes(_make_wav_bytes(duration_sec=0.5))
        lrc = "[00:02.00]Sing a line\n[00:12.00]Second verse\n"
        created = client.post(
            "/api/v1/songs/from-audio",
            json={
                "title": "Dual Track Test",
                "artist": "Band",
                "source_ref": str(src_wav),
                "lrc_text": lrc,
            },
        )
        assert created.status_code == 202
        song_id = created.json()["song"]["id"]

        worker = Worker(settings, worker_id="api-worker")
        assert worker.run_once()["status"] == "completed"

        # 4. 503 when basic_pitch_nmp.onnx model file is missing
        resp_503 = client.post(f"/api/v1/songs/{song_id}/extract-instrumental")
        assert resp_503.status_code == 503

        # 5. Create model file -> 202 + deduplication
        settings.models_dir.mkdir(parents=True, exist_ok=True)
        settings.resolved_basic_pitch_model_path.write_bytes(b"fake-bp-onnx")

        ext_1 = client.post(f"/api/v1/songs/{song_id}/extract-instrumental")
        assert ext_1.status_code == 202
        job_1 = ext_1.json()
        assert job_1["job_type"] == "extract_instrumental_melody"

        ext_2 = client.post(f"/api/v1/songs/{song_id}/extract-instrumental")
        assert ext_2.status_code == 202
        assert ext_2.json()["id"] == job_1["id"]

        # Run extraction job -> populates vocal + instrumental tracks
        done = worker.run_once()
        assert done is not None
        assert done["status"] == "completed", done.get("error")
        assert find_active_song_job(settings.db_path, song_id, "extract_instrumental_melody") is None

        # Also verify deduplication against active extract_vocals_and_melody job
        voc_job = client.post(f"/api/v1/songs/{song_id}/extract-vocals").json()
        dedup_inst = client.post(f"/api/v1/songs/{song_id}/extract-instrumental")
        assert dedup_inst.status_code == 202
        assert dedup_inst.json()["id"] == voc_job["id"]

        # 6. GET /sheet returns dual-track vocal + instrumental Jianpu across Intro, Lyric, Interlude
        sheet_c = client.get(
            f"/api/v1/songs/{song_id}/sheet",
            params={"lyric_offset_sec": 0.0},
        ).json()
        assert sheet_c["has_jianpu"] is True
        assert sheet_c["has_instrumental_jianpu"] is True
        assert sheet_c["instrumental_note_count"] == 4
        assert sheet_c["jianpu_key_header"] == "1=C"

        intro_lines = [ln for ln in sheet_c["lines"] if ln["label"] == "Intro"]
        lyric_lines = [ln for ln in sheet_c["lines"] if ln["kind"] == "lyric"]
        interlude_lines = [ln for ln in sheet_c["lines"] if ln["label"] == "Interlude"]
        assert len(intro_lines) == 1
        assert len(intro_lines[0]["instrumental_jianpu_notes"]) == 2
        assert intro_lines[0]["instrumental_jianpu_text"] == "3 5"
        assert len(lyric_lines[0]["jianpu_notes"]) == 3
        assert len(lyric_lines[0]["instrumental_jianpu_notes"]) == 1
        assert lyric_lines[0]["instrumental_jianpu_text"] == "6"
        assert len(interlude_lines) == 1
        assert len(interlude_lines[0]["instrumental_jianpu_notes"]) == 1
        assert interlude_lines[0]["instrumental_jianpu_text"] == "1'."

        # 7. Transposition invariance (+2 semitones -> 1=D, movable-do digits unchanged!)
        sheet_d = client.get(
            f"/api/v1/songs/{song_id}/sheet",
            params={"semitone_shift": 2, "lyric_offset_sec": 0.0},
        ).json()
        assert sheet_d["target_key"] == "D Major"
        assert sheet_d["jianpu_key_header"] == "1=D"
        assert sheet_d["has_instrumental_jianpu"] is True
        assert sheet_d["instrumental_note_count"] == 4
        intro_d = next(ln for ln in sheet_d["lines"] if ln["label"] == "Intro")
        assert intro_d["instrumental_jianpu_text"] == "3 5"
        assert [n["degree"] for n in intro_d["instrumental_jianpu_notes"]] == ["3", "5"]
        interlude_d = next(ln for ln in sheet_d["lines"] if ln["label"] == "Interlude")
        assert interlude_d["instrumental_jianpu_text"] == "1'."
