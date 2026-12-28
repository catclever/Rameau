"""Unit, audio, and API tests for melody quantization, Movable-Do Jianpu, and 3-line sheets."""

from __future__ import annotations

import importlib.util
import io
import re
import shutil
import subprocess
import wave
from collections.abc import Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rameau.config import Settings
from rameau.engines.chordino import ChordSegment
from rameau.engines.crepe_pitch import CrepePitchTracker
from rameau.engines.quantizer import (
    NoteEvent,
    _merge_same_pitch_micro_gaps,
    _snap_midi_to_key_scale,
    estimate_tempo_and_beat_offset,
    segment_pitch_contour,
)
from rameau.main import create_app
from rameau.services.chord_sheet import (
    align_chords_and_lyrics,
    render_html_sheet,
    render_text_sheet,
)
from rameau.services.jianpu import (
    JianpuNote,
    annotate_vocal_jianpu_notes,
    format_jianpu_note_text,
    format_line_jianpu,
    midi_to_jianpu_token,
    notes_to_jianpu,
    render_jianpu_text,
    resolve_jianpu_tonic,
)

# Rudolph chorus motif in C Major: G4 A4 G4 E4 C5 A4 G4 | G4 A4 G4 A4 G4 C5 B4
_RUDOLPH_MIDI_DUR: tuple[tuple[int, float], ...] = (
    (67, 0.30),  # G4 -> 5
    (69, 0.35),  # A4 -> 6
    (67, 0.30),  # G4 -> 5
    (64, 0.35),  # E4 -> 3
    (72, 0.45),  # C5 -> 1'
    (69, 0.35),  # A4 -> 6
    (67, 0.55),  # G4 -> 5
    (67, 0.30),  # G4 -> 5 (repeated note across barline)
    (69, 0.30),  # A4 -> 6
    (67, 0.30),  # G4 -> 5
    (69, 0.30),  # A4 -> 6
    (67, 0.40),  # G4 -> 5
    (72, 0.40),  # C5 -> 1'
    (71, 0.55),  # B4 -> 7
)


def _has_numpy() -> bool:
    return importlib.util.find_spec("numpy") is not None


def _has_audio_stack() -> bool:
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


def _contains_subsequence(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    """Return True if `needle` appears as a contiguous slice inside `haystack`."""
    n = len(needle)
    if n == 0:
        return True
    return any(list(haystack[i : i + n]) == list(needle) for i in range(len(haystack) - n + 1))


def _make_melody_wav_bytes(
    notes_with_dur: Sequence[tuple[int, float]],
    *,
    sample_rate: int = 16000,
    gap_sec: float = 0.015,
) -> bytes:
    """Synthesize a harmonic vocal-like mono 16-bit PCM WAV from `(midi, duration_sec)` pairs."""
    import numpy as np

    chunks: list[np.ndarray] = []
    gap_samples = round(sample_rate * gap_sec)

    for idx, (midi_val, dur_sec) in enumerate(notes_with_dur):
        note_samples = max(1, round(sample_rate * dur_sec))
        fade_samples = min(note_samples // 4, round(sample_rate * 0.015))
        t = np.arange(note_samples, dtype=np.float64) / float(sample_rate)
        envelope = np.ones(note_samples, dtype=np.float64)
        if fade_samples > 0:
            envelope[:fade_samples] = np.linspace(0.0, 1.0, fade_samples)
            envelope[-fade_samples:] = np.linspace(1.0, 0.0, fade_samples)

        freq_hz = 440.0 * (2.0 ** ((float(midi_val) - 69.0) / 12.0))
        sig = (
            np.sin(2.0 * np.pi * freq_hz * t)
            + 0.4 * np.sin(2.0 * np.pi * (2.0 * freq_hz) * t)
            + 0.2 * np.sin(2.0 * np.pi * (3.0 * freq_hz) * t)
        )
        peak = float(np.max(np.abs(sig))) or 1.0
        chunks.append((sig / peak) * 0.78 * envelope)
        if gap_samples > 0 and idx < len(notes_with_dur) - 1:
            chunks.append(np.zeros(gap_samples, dtype=np.float64))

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


def test_resolve_jianpu_tonic_major_flat_and_minor() -> None:
    assert resolve_jianpu_tonic("C Major") == (0, "1=C", False)
    assert resolve_jianpu_tonic("F# Major") == (6, "1=F#", False)
    assert resolve_jianpu_tonic("Ab Major") == (8, "1=Ab", True)
    assert resolve_jianpu_tonic("Eb") == (3, "1=Eb", True)
    assert resolve_jianpu_tonic("F Major") == (5, "1=F", True)

    # Minor keys use relative major tonic as `1` (minor tonic is `6`).
    assert resolve_jianpu_tonic("A Minor") == (0, "1=C (A Minor)", False)
    assert resolve_jianpu_tonic("Am") == (0, "1=C (A Minor)", False)
    assert resolve_jianpu_tonic("D Minor") == (5, "1=F (D Minor)", True)
    assert resolve_jianpu_tonic("F#m") == (9, "1=A (F# Minor)", False)

    with pytest.raises(ValueError):
        resolve_jianpu_tonic("H Major")


def test_midi_to_jianpu_token_degrees_accidentals_and_octaves() -> None:
    # Diatonic C Major scale starting at C4 (MIDI 60).
    c_major_midis = [60, 62, 64, 65, 67, 69, 71]
    assert [
        midi_to_jianpu_token(m, base_tonic_midi=60, prefer_flats=False) for m in c_major_midis
    ] == [
        ("1", 0),
        ("2", 0),
        ("3", 0),
        ("4", 0),
        ("5", 0),
        ("6", 0),
        ("7", 0),
    ]

    # Sharp vs flat chromatic spellings.
    assert midi_to_jianpu_token(61, base_tonic_midi=60, prefer_flats=False) == ("#1", 0)
    assert midi_to_jianpu_token(61, base_tonic_midi=60, prefer_flats=True) == ("b2", 0)
    assert midi_to_jianpu_token(66, base_tonic_midi=60, prefer_flats=False) == ("#4", 0)
    assert midi_to_jianpu_token(66, base_tonic_midi=60, prefer_flats=True) == ("b5", 0)
    assert midi_to_jianpu_token(70, base_tonic_midi=60, prefer_flats=False) == ("#6", 0)
    assert midi_to_jianpu_token(70, base_tonic_midi=60, prefer_flats=True) == ("b7", 0)

    # Octave shifts up and down.
    assert midi_to_jianpu_token(72, base_tonic_midi=60) == ("1", 1)
    assert midi_to_jianpu_token(84, base_tonic_midi=60) == ("1", 2)
    assert midi_to_jianpu_token(59, base_tonic_midi=60) == ("7", -1)
    assert midi_to_jianpu_token(48, base_tonic_midi=60) == ("1", -1)
    assert midi_to_jianpu_token(36, base_tonic_midi=60) == ("1", -2)


def test_format_jianpu_note_text_rhythms_and_octaves() -> None:
    assert format_jianpu_note_text("5", 0, 4.0) == "5 - - -"
    assert format_jianpu_note_text("5", 0, 3.0) == "5 - -"
    assert format_jianpu_note_text("5", 0, 2.0) == "5 -"
    assert format_jianpu_note_text("5", 0, 1.5) == "5."
    assert format_jianpu_note_text("5", 0, 1.0) == "5"
    assert format_jianpu_note_text("5", 0, 0.75) == "5_."
    assert format_jianpu_note_text("3", 0, 0.5) == "3_"
    assert format_jianpu_note_text("3", 0, 0.25) == "3="

    assert format_jianpu_note_text("1", 1, 1.0) == "1'"
    assert format_jianpu_note_text("6", -1, 2.0) == "6, -"
    assert format_jianpu_note_text("#4", 2, 0.5) == "#4''_"


def test_notes_to_jianpu_and_render_text() -> None:
    # Rudolph bar 1 in C Major: G4 A4 G4 E4 C5 A4 G4.
    rudolph_events = [
        NoteEvent(0.0, 0.5, 67, 67.0, 0.95, beats=0.5, start_beat=0.0),
        NoteEvent(0.5, 1.0, 69, 69.0, 0.95, beats=1.0, start_beat=0.5),
        NoteEvent(1.0, 1.5, 67, 67.0, 0.95, beats=0.5, start_beat=1.5),
        NoteEvent(1.5, 2.0, 64, 64.0, 0.95, beats=1.0, start_beat=2.0),
        NoteEvent(2.0, 2.5, 72, 72.0, 0.95, beats=1.0, start_beat=3.0),
        NoteEvent(2.5, 3.0, 69, 69.0, 0.95, beats=1.0, start_beat=4.0),
        NoteEvent(3.0, 4.0, 67, 67.0, 0.95, beats=2.0, start_beat=5.0),
    ]
    score = notes_to_jianpu(rudolph_events, key="C Major", tempo_bpm=120.0)
    assert score.key == "C Major"
    assert score.jianpu_key_header == "1=C"
    assert score.time_signature == "4/4"
    assert score.base_tonic_midi == 60
    assert [n.degree for n in score.notes] == ["5", "6", "5", "3", "1", "6", "5"]
    assert score.notes[4].octave_shift == 1
    assert score.notes[4].text_token == "1'"
    assert score.notes[6].text_token == "5 -"
    assert len(score.bars) == 2

    rendered = render_jianpu_text(score, bars_per_line=4)
    lines = rendered.splitlines()
    assert lines[0] == "1=C  4/4  BPM=120"
    assert lines[1] == "| 5_ 6 5_ 3 1' | 6 5 - |"

    # Minor key: A Minor -> relative major 1=C, so A4 (69) is degree "6".
    minor_score = notes_to_jianpu(
        [
            NoteEvent(0.0, 0.5, 69, 69.0, 0.9, beats=1.0),
            NoteEvent(0.5, 1.0, 72, 72.0, 0.9, beats=1.0),
            NoteEvent(1.0, 1.5, 76, 76.0, 0.9, beats=2.0),
        ],
        key="A Minor",
        tempo_bpm=100.0,
    )
    assert minor_score.jianpu_key_header == "1=C (A Minor)"
    assert [n.degree for n in minor_score.notes] == ["6", "1", "3"]

    # Empty note list renders header cleanly.
    empty_score = notes_to_jianpu([], key="Bb Major", tempo_bpm=92.0)
    assert empty_score.notes == []
    assert empty_score.bars == []
    assert render_jianpu_text(empty_score) == "1=Bb  4/4  BPM=92"


def test_format_line_jianpu_window_bounds() -> None:
    jnotes = [
        JianpuNote(0.90, 1.20, 67, "5", 0, 1.0, "5"),  # within [1.0 - 0.12, 3.0 - 0.05)
        JianpuNote(1.50, 2.00, 69, "6", 0, 1.0, "6"),
        JianpuNote(2.96, 3.30, 67, "5", 0, 1.0, "5"),  # >= 3.0 - 0.05 -> excluded
    ]
    assert format_line_jianpu(jnotes, 1.0, 3.0) == "5 6"
    assert format_line_jianpu(jnotes, 5.0, 8.0) is None


def test_three_line_chord_sheet_with_jianpu_text_and_html(tmp_path: Path) -> None:
    chords = [
        ChordSegment(0.0, 4.0, "C"),
        ChordSegment(4.0, 8.0, "G7"),
    ]
    lrc = "[00:00.00]Rudolph the Red-Nosed Reindeer\n[00:04.00]Had a very shiny nose\n"
    melody = [
        NoteEvent(0.05, 0.50, 67, 67.0, 0.95, beats=1.0),  # 5
        NoteEvent(0.50, 1.00, 69, 69.0, 0.95, beats=1.0),  # 6
        NoteEvent(1.00, 1.50, 67, 67.0, 0.95, beats=1.0),  # 5
        NoteEvent(1.50, 2.00, 64, 64.0, 0.95, beats=1.0),  # 3
        NoteEvent(2.00, 2.60, 72, 72.0, 0.95, beats=1.0),  # 1'
        NoteEvent(2.60, 3.20, 57, 57.0, 0.95, beats=1.0),  # 6,
        NoteEvent(4.10, 4.70, 67, 67.0, 0.95, beats=1.0),  # 5
        NoteEvent(4.70, 5.50, 71, 71.0, 0.95, beats=2.0),  # 7 -
    ]

    # 1. Original key (C Major, shift=0).
    sheet_c = align_chords_and_lyrics(
        chords,
        lrc,
        title="Rudolph",
        original_key="C Major",
        melody_notes=melody,
        tempo_bpm=120.0,
        duration_sec=8.0,
    )
    assert sheet_c.has_jianpu is True
    assert sheet_c.jianpu_key_header == "1=C"
    assert sheet_c.lines[0].jianpu_text == "5 6 5 3 1' 6,"
    assert sheet_c.lines[1].jianpu_text == "5 7 -"

    txt_c = render_text_sheet(sheet_c)
    txt_lines = txt_c.splitlines()
    assert "Jianpu: 1=C" in txt_lines
    lyric_idx = txt_lines.index("Rudolph the Red-Nosed Reindeer")
    assert txt_lines[lyric_idx - 1] == "♪ 5 6 5 3 1' 6,"
    assert txt_lines[lyric_idx - 2].strip() == "C"

    # 2. Transposed +2 semitones -> chords & header move to D Major (1=D), digits stay identical!
    sheet_d = align_chords_and_lyrics(
        chords,
        lrc,
        title="Rudolph",
        original_key="C Major",
        semitone_shift=2,
        melody_notes=melody,
        tempo_bpm=120.0,
        duration_sec=8.0,
    )
    assert sheet_d.target_key == "D Major"
    assert sheet_d.jianpu_key_header == "1=D"
    assert sheet_d.lines[0].chords[0].chord == "D"
    assert sheet_d.lines[0].jianpu_text == "5 6 5 3 1' 6,"

    # 3. HTML 3-line view checks: header badge, toggle checkbox, octave dots, JS syntax.
    html_c = render_html_sheet(sheet_c)
    assert 'id="jianpu-key-badge">1=C</span>' in html_c
    assert 'id="chk-jianpu"' in html_c
    assert 'class="jianpu-row"' in html_c
    assert "♪" in html_c
    assert "jp-dot-hi" in html_c
    assert "jp-dot-lo" in html_c
    assert "jianpuKeyHeader" in html_c

    js_match = re.search(r"<script>\n(.*?)</script>", html_c, re.DOTALL)
    assert js_match is not None
    node_bin = shutil.which("node")
    if node_bin is not None:
        js_file = tmp_path / "jianpu_sheet_inline.js"
        js_file.write_text(js_match.group(1), encoding="utf-8")
        proc = subprocess.run(
            [node_bin, "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


def test_melody_jianpu_api_validation_errors(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        # 400 on unsupported extension (.txt).
        resp_txt = client.post(
            "/api/v1/melody/jianpu",
            files={"audio_file": ("notes.txt", b"not audio", "text/plain")},
        )
        assert resp_txt.status_code == 400

        # 400 on empty WAV upload.
        resp_empty = client.post(
            "/api/v1/melody/jianpu",
            files={"audio_file": ("empty.wav", b"", "audio/wav")},
        )
        assert resp_empty.status_code == 400

        # 422 on invalid key name.
        resp_bad_key = client.post(
            "/api/v1/melody/jianpu",
            files={"audio_file": ("silent.wav", _make_silent_wav_bytes(), "audio/wav")},
            data={"key": "InvalidKey"},
        )
        assert resp_bad_key.status_code == 422


@pytest.mark.skipif(not _has_numpy(), reason="numpy is not installed")
def test_segment_pitch_contour_smoothing_gap_bridging_and_glitches() -> None:
    import numpy as np

    # 1. Empty & all-unvoiced contours return empty notes with default tempo 100.0.
    empty_res = segment_pitch_contour(np.empty((0, 3), dtype=np.float32))
    assert empty_res.notes == []
    assert empty_res.tempo_bpm == 100.0
    assert empty_res.duration_sec == 0.0

    unvoiced = np.column_stack(
        (
            np.arange(50, dtype=np.float32) * 0.01,
            np.zeros(50, dtype=np.float32),
            np.zeros(50, dtype=np.float32),
        )
    )
    unvoiced_res = segment_pitch_contour(unvoiced)
    assert unvoiced_res.notes == []
    assert unvoiced_res.tempo_bpm == 100.0
    assert unvoiced_res.duration_sec == pytest.approx(0.5, abs=1e-3)

    # 2. Synthetic contour with:
    #    - Note 1: G4 (67) for 40 frames (0.40s) with an octave glitch (+12st) at frame 15
    #      AND a 3-frame (0.03s <= 0.06s) unvoiced dip at frames 25..27 -> must bridge into ONE G4!
    #    - Micro-glitch: 3 frames (0.03s < 0.08s) of C5 after a 0.10s gap -> must be filtered out!
    #    - Note 2: A4 (69) for 35 frames (0.35s) -> must segment as A4!
    n_frames = 100
    times = np.arange(n_frames, dtype=np.float32) * 0.01
    midi_vals = np.zeros(n_frames, dtype=np.float64)
    midi_vals[0:40] = 67.0
    midi_vals[15] = 79.0  # single-frame octave spike
    midi_vals[25:28] = 0.0  # 0.03s unvoiced dip (bridged)
    midi_vals[50:53] = 72.0  # 0.03s micro-glitch (filtered)
    midi_vals[60:95] = 69.0  # A4

    freqs = np.where(midi_vals > 0.0, 440.0 * np.power(2.0, (midi_vals - 69.0) / 12.0), 0.0)
    confs = np.where(midi_vals > 0.0, 0.92, 0.0)
    contour = np.column_stack((times, freqs, confs)).astype(np.float32)

    res = segment_pitch_contour(contour, tempo_bpm=120.0, grid_subdivision=8)
    assert len(res.notes) == 2
    assert [n.midi for n in res.notes] == [67, 69]
    assert res.notes[0].beats is not None and res.notes[0].beats >= 0.5
    assert res.notes[1].start_beat is not None
    assert res.notes[0].start_beat is not None
    assert res.notes[1].start_beat >= res.notes[0].start_beat + res.notes[0].beats


@pytest.mark.skipif(not _has_audio_stack(), reason="audio extras (librosa/soundfile) not installed")
def test_rudolph_motif_audio_to_jianpu(tmp_path: Path) -> None:
    wav_path = tmp_path / "rudolph_chorus.wav"
    wav_path.write_bytes(_make_melody_wav_bytes(_RUDOLPH_MIDI_DUR))

    tracker = CrepePitchTracker()
    contour, _engine, _provider, _dur = tracker.extract_contour(wav_path, backend="auto")
    quantized = segment_pitch_contour(contour, audio_path=wav_path, grid_subdivision=8)
    score = notes_to_jianpu(quantized.notes, key="C Major", tempo_bpm=quantized.tempo_bpm)

    degrees = [n.degree for n in score.notes]
    assert score.jianpu_key_header == "1=C"
    assert _contains_subsequence(degrees, ["5", "6", "5", "3", "1", "6", "5"]), (
        f"Expected Rudolph motif subsequence ['5','6','5','3','1','6','5'] in {degrees}"
    )
    # Repeated G4 | G4 across the barline should be split into consecutive "5", "5".
    assert _contains_subsequence(degrees, ["5", "5", "6"]), (
        f"Expected repeated-note onset split ['5','5','6'] in {degrees}"
    )


@pytest.mark.skipif(not _has_audio_stack(), reason="audio extras (librosa/soundfile) not installed")
def test_melody_jianpu_api_synthesized_wav_and_silence(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    rudolph_wav = _make_melody_wav_bytes(_RUDOLPH_MIDI_DUR)
    silent_wav = _make_silent_wav_bytes(duration_sec=1.0)

    with TestClient(app) as client:
        # 1. Synthesized Rudolph motif with explicit key="C Major".
        resp_ok = client.post(
            "/api/v1/melody/jianpu",
            files={"audio_file": ("rudolph.wav", rudolph_wav, "audio/wav")},
            data={"key": "C Major", "grid_subdivision": "8", "pitch_backend": "auto"},
        )
        assert resp_ok.status_code == 200, resp_ok.text
        body = resp_ok.json()
        assert body["key"] == "C Major"
        assert body["jianpu_key_header"] == "1=C"
        assert body["vocal_separated"] is False
        assert body["pitch_engine"] in {"crepe_onnx", "pyin"}
        assert body["note_count"] == len(body["notes"])
        assert body["note_count"] >= 7
        assert body["jianpu_text"].startswith("1=C")
        degrees = [note["degree"] for note in body["notes"]]
        assert _contains_subsequence(degrees, ["5", "6", "5", "3", "1", "6", "5"])

        # 2. Auto-estimated key when `key` form parameter is omitted.
        resp_auto = client.post(
            "/api/v1/melody/jianpu",
            files={"audio_file": ("rudolph.wav", rudolph_wav, "audio/wav")},
        )
        assert resp_auto.status_code == 200, resp_auto.text
        auto_body = resp_auto.json()
        assert auto_body["note_count"] >= 7
        assert auto_body["jianpu_key_header"].startswith("1=")

        # 3. Silent audio returns 422.
        resp_silent = client.post(
            "/api/v1/melody/jianpu",
            files={"audio_file": ("silent.wav", silent_wav, "audio/wav")},
            data={"key": "C Major"},
        )
        assert resp_silent.status_code == 422


@pytest.mark.skipif(not _has_numpy(), reason="numpy is not installed")
def test_clean_vs_detailed_ornaments_octave_jumps_and_same_pitch_merge() -> None:
    import numpy as np

    # Build 10ms-hop contour (2.5s):
    # - 0.00..0.40s: C4 (60) with a 70ms (7-frame) +12st octave spike at 0.16..0.23s -> healed!
    # - 0.48..0.54s: same-pitch C4 (60) after a 0.08s gap -> merged into ONE C4 in clean mode!
    # - 0.60..0.90s: D4 (62)
    # - 0.90..1.00s: D#4 (63, 0.10s < 0.14s) passing blip between D4 (0.30s) and E4 (0.35s)
    # - 1.00..1.35s: E4 (64)
    n_frames = 140
    times = np.arange(n_frames, dtype=np.float64) * 0.01
    midi_vals = np.zeros(n_frames, dtype=np.float64)
    midi_vals[0:40] = 60.0
    midi_vals[16:23] = 72.0  # 70ms +12st octave jump
    midi_vals[48:58] = 60.0  # 0.10s? Wait: make 0.13s (48..61) so min_note_sec=0.12 keeps it before merge check
    midi_vals[48:62] = 60.0  # 0.14s C4 after 0.08s gap (0.40 -> 0.48)
    midi_vals[70:100] = 62.0  # 0.30s D4
    midi_vals[100:110] = 63.0  # 0.10s D#4 passing blip
    midi_vals[110:140] = 64.0  # 0.30s E4

    freqs = np.where(midi_vals > 0.0, 440.0 * np.power(2.0, (midi_vals - 69.0) / 12.0), 0.0)
    confs = np.where(midi_vals > 0.0, 0.92, 0.0)
    contour = np.column_stack((times, freqs, confs)).astype(np.float32)

    clean_res = segment_pitch_contour(
        contour,
        tempo_bpm=120.0,
        detail_level="clean",
    )
    # Expect: [60 (healed & merged 0.0..0.62), 62, 64] -> D#4 passing blip dropped!
    assert [n.midi for n in clean_res.notes] == [60, 62, 64]

    detailed_res = segment_pitch_contour(
        contour,
        tempo_bpm=120.0,
        detail_level="detailed",
    )
    # Detailed keeps the 0.08s gap C4 and the 0.10s D#4 passing blip, while still healing the 70ms octave jump.
    assert [n.midi for n in detailed_res.notes] == [60, 60, 62, 63, 64]


@pytest.mark.skipif(not _has_audio_stack(), reason="audio extras (librosa/soundfile) not installed")
def test_rms_vocal_gating_silences_quiet_bleed_and_estimates_beat_offset(tmp_path: Path) -> None:
    import numpy as np

    sr = 22050
    # 1.2s quiet instrumental bleed (amp 0.015) + 1.6s loud vocal (amp 0.75)
    t_bleed = np.arange(int(sr * 1.2), dtype=np.float64) / float(sr)
    bleed = 0.015 * np.sin(2.0 * np.pi * 261.63 * t_bleed)

    t_vocal = np.arange(int(sr * 1.6), dtype=np.float64) / float(sr)
    vocal = 0.75 * np.sin(2.0 * np.pi * 329.63 * t_vocal)

    mono = np.concatenate([bleed, vocal])
    pcm = np.clip(mono * 32767.0, -32768.0, 32767.0).astype("<i2")
    wav_path = tmp_path / "bleed_then_vocal.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    # Contour reports voiced pitch during BOTH bleed (0.0..1.2s, C4) and vocal (1.2..2.8s, E4).
    times = np.arange(280, dtype=np.float64) * 0.01
    freqs = np.where(times < 1.2, 261.63, 329.63)
    confs = np.full(280, 0.90, dtype=np.float64)
    contour = np.column_stack((times, freqs, confs)).astype(np.float32)

    gated = segment_pitch_contour(contour, audio_path=wav_path, detail_level="clean")
    assert len(gated.notes) >= 1
    # Quiet C4 (60) bleed in 0.0..1.2s must be completely silenced; only E4 (64) survives!
    assert all(n.midi == 64 for n in gated.notes), gated.notes
    assert gated.notes[0].start_sec >= 1.10

    beat_info = estimate_tempo_and_beat_offset(wav_path)
    if beat_info is not None:
        tempo_bpm, beat_offset = beat_info
        bar_sec = 4.0 * 60.0 / tempo_bpm
        assert 0.0 <= beat_offset < bar_sec


@pytest.mark.skipif(not _has_numpy(), reason="numpy is not installed")
def test_segment_pitch_contour_coalesces_vocal_vibrato() -> None:
    """Broad 5.5 Hz +-0.65st vocal vibrato on a sustained note must NOT be erased in clean mode."""
    import numpy as np

    times = np.arange(80, dtype=np.float64) * 0.01  # 0.80s
    # Sustained G4 (66.85 center) oscillating 66.2 <-> 67.5 at 5.5 Hz
    midi_vals = 66.85 + 0.65 * np.sin(2.0 * np.pi * 5.5 * times)
    freqs = 440.0 * np.power(2.0, (midi_vals - 69.0) / 12.0)
    confs = np.full(80, 0.86, dtype=np.float64)
    contour = np.column_stack((times, freqs, confs)).astype(np.float32)

    res = segment_pitch_contour(contour, tempo_bpm=112.35, grid_subdivision=16, detail_level="clean")
    assert len(res.notes) == 1, f"Expected single coalesced vibrato note, got {res.notes}"
    assert res.notes[0].midi == 67
    assert (res.notes[0].end_sec - res.notes[0].start_sec) >= 0.70

    # Wide theatrical vibrato (+-1.05st around C4 = 60.0 for 0.90s) must also coalesce into 1 C4 note
    t_wide = np.arange(90, dtype=np.float64) * 0.01
    m_wide = 59.8 + 1.05 * np.sin(2.0 * np.pi * 5.5 * t_wide)
    c_wide = np.column_stack(
        (t_wide, 440.0 * np.power(2.0, (m_wide - 69.0) / 12.0), np.full(90, 0.85))
    ).astype(np.float32)
    res_wide = segment_pitch_contour(c_wide, tempo_bpm=112.35, grid_subdivision=16, detail_level="clean")
    assert len(res_wide.notes) == 1, f"Expected 1 wide-vibrato C4 note, got {res_wide.notes}"
    assert res_wide.notes[0].midi == 60
    assert (res_wide.notes[0].end_sec - res_wide.notes[0].start_sec) >= 0.80

    # 3rd-harmonic (+19st = 3*f0) CREPE lock lasting 0.22s inside an E4 (64) note must fold back to E4!
    t_harm = np.arange(55, dtype=np.float64) * 0.01
    m_harm = np.full(55, 64.0, dtype=np.float64)
    m_harm[15:37] = 83.0  # +19st 3rd harmonic lock for 0.22s
    c_harm = np.column_stack(
        (t_harm, 440.0 * np.power(2.0, (m_harm - 69.0) / 12.0), np.full(55, 0.78))
    ).astype(np.float32)
    res_harm = segment_pitch_contour(c_harm, tempo_bpm=112.35, grid_subdivision=16, detail_level="clean")
    assert len(res_harm.notes) == 1, f"Expected folded single E4 note, got {res_harm.notes}"
    assert res_harm.notes[0].midi == 64


@pytest.mark.skipif(not _has_audio_stack(), reason="audio extras (librosa/soundfile) not installed")
def test_segment_pitch_contour_rescues_staccato_and_splits_rms_valley(tmp_path: Path) -> None:
    """Loud gap-isolated staccato syllables (0.08s) survive clean mode & RMS valleys split repeated notes."""
    import numpy as np

    sr = 22050
    dur = 1.20
    n_samples = int(sr * dur)
    t_audio = np.arange(n_samples, dtype=np.float64) / sr
    # Envelope:
    # - 0.05..0.13s (0.08s): loud staccato G3 ("What") followed by 0.15s silence
    # - 0.28..0.72s (0.44s): two legato G3 syllables ("can you") with a clear 55% RMS valley at 0.50s
    env = np.zeros(n_samples, dtype=np.float64)
    s1, e1 = int(0.05 * sr), int(0.13 * sr)
    env[s1:e1] = 0.65
    s2, e2 = int(0.28 * sr), int(0.72 * sr)
    seg_t = t_audio[s2:e2]
    # Smooth two-hump envelope peaking at 0.37s and 0.62s with deep dip at 0.50s
    hump1 = 0.55 * np.exp(-0.5 * ((seg_t - 0.37) / 0.055) ** 2)
    hump2 = 0.45 * np.exp(-0.5 * ((seg_t - 0.62) / 0.060) ** 2)
    env[s2:e2] = np.maximum(0.10, hump1 + hump2)

    tone = env * np.sin(2.0 * np.pi * 196.0 * t_audio)  # G3 (MIDI 55)
    pcm = np.clip(tone * 32767.0, -32768.0, 32767.0).astype("<i2")
    wav_path = tmp_path / "what_can_you.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    times = np.arange(120, dtype=np.float64) * 0.01
    freqs = np.where(
        ((times >= 0.05) & (times < 0.13)) | ((times >= 0.28) & (times < 0.72)),
        196.0,
        0.0,
    )
    confs = np.where(freqs > 0.0, 0.85, 0.0)
    contour = np.column_stack((times, freqs, confs)).astype(np.float32)

    res = segment_pitch_contour(
        contour,
        audio_path=wav_path,
        tempo_bpm=112.35,
        grid_subdivision=16,
        detail_level="clean",
    )
    assert len(res.notes) == 3, f"Expected 3 repeated G3 notes (What / can / you), got {res.notes}"
    assert [n.midi for n in res.notes] == [55, 55, 55]


@pytest.mark.skipif(not _has_numpy(), reason="numpy is not installed")
def test_segment_pitch_contour_key_scale_snap_and_consonant_gap_preservation() -> None:
    """Diatonic Scale Snap fixes flat-scoop accidentals while keeping centered chromatics & articulated steps."""
    import numpy as np

    # 4 notes in C Major separated by 0.10s gaps:
    # - 0.00..0.28s: 66.26 (flat-scoop G4 outside +-0.18st tol -> snaps to 67 = 5)
    # - 0.38..0.50s: 65.00 (0.12s articulated F4 after 0.10s gap -> must NOT be absorbed as ornament!)
    # - 0.60..0.90s: 63.26 (flat-scoop E4 -> snaps to 64 = 3)
    # - 1.00..1.30s: 66.15 (centered intentional F#4 within +-0.18st -> stays 66 = #4!)
    times = np.arange(135, dtype=np.float64) * 0.01
    midi_vals = np.zeros(135, dtype=np.float64)
    midi_vals[0:28] = 66.26
    midi_vals[38:50] = 65.00
    midi_vals[60:90] = 63.26
    midi_vals[100:130] = 66.15
    freqs = np.where(midi_vals > 0.0, 440.0 * np.power(2.0, (midi_vals - 69.0) / 12.0), 0.0)
    confs = np.where(midi_vals > 0.0, 0.88, 0.0)
    contour = np.column_stack((times, freqs, confs)).astype(np.float32)

    res = segment_pitch_contour(
        contour,
        tempo_bpm=112.35,
        grid_subdivision=16,
        detail_level="clean",
        key_name="C Major",
    )
    assert [n.midi for n in res.notes] == [67, 65, 64, 66]


def test_filter_line_jianpu_notes_disjoint_midpoint_and_no_duplication() -> None:
    from rameau.services.jianpu import filter_line_jianpu_notes

    notes = [
        JianpuNote(8.27, 8.63, 62, "1", 0, 0.75, "1."),  # midpoint 8.45 -> belongs to [8.47, 10.05)
        JianpuNote(9.88, 10.04, 71, "6", 0, 0.25, "6="),  # midpoint 9.96 -> belongs ONLY to [10.05, 12.04)
        JianpuNote(21.00, 21.09, 71, "6", 0, 0.25, "6="),  # midpoint 21.045 -> belongs ONLY to [21.06, 22.99)
    ]
    l2 = filter_line_jianpu_notes(notes, 8.47, 10.05)
    l3 = filter_line_jianpu_notes(notes, 10.05, 12.04)
    l8 = filter_line_jianpu_notes(notes, 19.36, 21.06)
    l9 = filter_line_jianpu_notes(notes, 21.06, 22.99)
    assert [n.degree for n in l2] == ["1"]
    assert [n.degree for n in l3] == ["6"]
    assert [n.degree for n in l8] == []
    assert [n.degree for n in l9] == ["6"]


@pytest.mark.skipif(not _has_numpy(), reason="numpy is not installed")
def test_bpm_adaptive_floor_and_no_silence_noise_harmonic_welding() -> None:
    import numpy as np

    # 1. Fast 129 BPM 0.10s vowel survives clean mode via BPM-adaptive floor (~0.089s)
    # 2. Two G4 (67) syllables separated by 0.12s silence containing a brief 0.03s low-conf
    #    +18st noise blip (85) MUST NOT be welded across the silent gap!
    times = np.arange(80, dtype=np.float64) * 0.01
    midi_vals = np.zeros(80, dtype=np.float64)
    confs = np.zeros(80, dtype=np.float64)
    midi_vals[5:15] = 67.0
    confs[5:15] = 0.85
    # 0.03s low-confidence +18st silence-floor noise blip inside [15..28) gap
    midi_vals[20:23] = 85.0
    confs[20:23] = 0.52
    midi_vals[28:55] = 67.0
    confs[28:55] = 0.88
    freqs = np.where(midi_vals > 0.0, 440.0 * np.power(2.0, (midi_vals - 69.0) / 12.0), 0.0)
    contour = np.column_stack((times, freqs, confs)).astype(np.float32)

    res = segment_pitch_contour(contour, tempo_bpm=129.2, grid_subdivision=16, detail_level="clean")
    assert len(res.notes) == 2, f"Expected 2 separate G4 notes without gap welding, got {res.notes}"
    assert res.notes[0].end_sec <= 0.17
    assert res.notes[1].start_sec >= 0.26


def test_snap_midi_to_key_scale_accidental_tol_and_chord_pcs_protection() -> None:
    """0.18st tol preserves centered +-18c chromatics, snaps >18c drift, and chord_pcs protects chord tones."""
    c_major_pcs = frozenset({0, 2, 4, 5, 7, 9, 11})
    d_major_pcs = frozenset({2, 4, 6, 7, 9, 11, 1})
    d7_pcs = frozenset({2, 6, 9, 0})  # D, F#, A, C
    c_triad_pcs = frozenset({0, 4, 7})  # C, E, G

    # +/-18c dead-center accidental preserved without chord_pcs
    assert _snap_midi_to_key_scale(66.16, c_major_pcs) == 66
    assert _snap_midi_to_key_scale(65.84, c_major_pcs) == 66
    # +20.3c drift toward in-key scale degree (e.g. D Major 65.203 -> 66 = 3) snaps cleanly
    assert _snap_midi_to_key_scale(65.203, d_major_pcs) == 66
    # Outside 0.18st on non-chord tone snaps to adjacent scale degree
    assert _snap_midi_to_key_scale(66.30, c_major_pcs, chord_pcs=c_triad_pcs) == 67
    # Genuine chord tone (#4 = F# on D7 in C Major) is preserved even at +0.30st
    assert _snap_midi_to_key_scale(66.30, c_major_pcs, chord_pcs=d7_pcs) == 66


@pytest.mark.skipif(not _has_numpy(), reason="numpy is not installed")
def test_segment_pitch_contour_respects_timed_chords_for_chord_tone_snap() -> None:
    """segment_pitch_contour preserves #4 over D7 while snapping #4 (66.30) over C."""
    import numpy as np

    times = np.arange(100, dtype=np.float64) * 0.01
    midi_vals = np.zeros(100, dtype=np.float64)
    midi_vals[5:40] = 66.30  # under C -> snaps to 67 (5)
    midi_vals[55:90] = 66.30  # under D7 -> preserved as 66 (#4)
    freqs = np.where(midi_vals > 0.0, 440.0 * np.power(2.0, (midi_vals - 69.0) / 12.0), 0.0)
    confs = np.where(midi_vals > 0.0, 0.90, 0.0)
    contour = np.column_stack((times, freqs, confs)).astype(np.float32)

    timed_chords = [
        {"start_sec": 0.0, "end_sec": 0.50, "chord": "C"},
        {"start_sec": 0.50, "end_sec": 1.00, "chord": "D7"},
    ]
    res = segment_pitch_contour(
        contour,
        tempo_bpm=120.0,
        grid_subdivision=16,
        detail_level="clean",
        key_name="C Major",
        timed_chords=timed_chords,
    )
    assert [n.midi for n in res.notes] == [67, 66]


def test_merge_same_pitch_micro_gaps_preserves_strongly_snapped_onset() -> None:
    """Preserve strongly snapped onsets while merging contiguous drifting vocal tails & short scoops."""
    # 1. Strongly snapped onset (66.22 -> 67) followed by steady 67.0 within 0.04s micro-gap -> distinct!
    snapped_onset = (0.00, 0.20, 67, 66.22, 0.90)
    steady_target = (0.24, 0.60, 67, 67.00, 0.92)
    steady_tail = (0.63, 0.90, 67, 66.96, 0.91)

    merged = _merge_same_pitch_micro_gaps([snapped_onset, steady_target, steady_tail], [])
    assert len(merged) == 2
    assert merged[0][3] == pytest.approx(66.22)
    assert merged[1][0] == pytest.approx(0.24)
    assert merged[1][1] == pytest.approx(0.90)

    # 2. Normal in-key note (70.765 -> 71) followed contiguously by drifting sharp tail (71.557 -> 71)
    #    must merge into ONE sustained note instead of splitting children's-chorus pitch drift.
    drifting_a = (15.89, 16.08, 71, 70.765, 0.88)
    drifting_b = (16.08, 16.18, 71, 71.557, 0.86)
    merged_drift = _merge_same_pitch_micro_gaps([drifting_a, drifting_b], [])
    assert len(merged_drift) == 1
    assert merged_drift[0][0] == pytest.approx(15.89)
    assert merged_drift[0][1] == pytest.approx(16.18)
    assert merged_drift[0][2] == 71

    # 3. Contiguous <=0.08s transient scoop fragment right before a >=0.16s neighbor within <=2st
    #    is absorbed cleanly without touching gap-isolated staccato notes.
    from rameau.engines.quantizer import _absorb_clean_ornaments

    scoop_frag = (15.82, 15.89, 69, 69.715, 0.82)
    target_note = (15.89, 16.08, 71, 70.765, 0.88)
    staccato_note = (15.65, 15.73, 71, 71.337, 0.88)  # 0.09s gap -> isolated, must survive!
    cleaned = _absorb_clean_ornaments([staccato_note, scoop_frag, target_note])
    assert [(round(n[0], 2), n[2]) for n in cleaned] == [(15.65, 71), (15.89, 71)]


def test_annotate_vocal_jianpu_notes_option_b_style_and_chord_protection() -> None:
    """Option B annotates scoop, passing, flat/sharp onset, skips chord tones & non-vocals, and keeps count."""
    # Sequence in C Major:
    # 0: #4 (66) -> 5 (67): upward scoop (even with legacy raw_midi == midi)
    # 1: 5  (67)
    # 2: #2 (63) -> 3 (64): upward scoop
    # 3: 3  (64)
    # 4: 4  (65) -> #4 (66) -> 5 (67): passing
    # 5: #4 (66) -> passing
    # 6: 5  (67)
    # 7: 6  (69) -> b6 (68) -> 5 (67): downward passing
    # 8: b6 (68)
    # 9: 5  (67)
    # 10: #4 (66) under D7 chord -> chord tone, must stay untagged
    # 11: 5  (67)
    # 12: 5  (67, raw_midi=66.22 -> -78c) -> flat_onset
    # 13: 5  (67, raw_midi=67.35 -> +35c) -> sharp_onset
    # 14: #4 (66) with source="instrumental" -> non-vocal, must stay untagged
    events = [
        NoteEvent(0.0, 0.2, 66, 66.0, 0.9, beats=0.5),
        NoteEvent(0.25, 0.6, 67, 67.0, 0.95, beats=1.0),
        NoteEvent(1.0, 1.2, 63, 63.04, 0.9, beats=0.5),
        NoteEvent(1.25, 1.6, 64, 64.0, 0.95, beats=1.0),
        NoteEvent(2.0, 2.3, 65, 65.0, 0.95, beats=0.5),
        NoteEvent(2.35, 2.55, 66, 66.02, 0.9, beats=0.5),
        NoteEvent(2.6, 3.0, 67, 67.0, 0.95, beats=1.0),
        NoteEvent(3.2, 3.5, 69, 69.0, 0.95, beats=0.5),
        NoteEvent(3.55, 3.75, 68, 68.0, 0.9, beats=0.5),
        NoteEvent(3.8, 4.2, 67, 67.0, 0.95, beats=1.0),
        NoteEvent(4.5, 4.8, 66, 66.0, 0.92, beats=0.5),
        NoteEvent(4.85, 5.2, 67, 67.0, 0.95, beats=1.0),
        NoteEvent(5.5, 5.7, 67, 66.22, 0.9, beats=0.5),
        NoteEvent(6.0, 6.2, 67, 67.35, 0.9, beats=0.5),
        NoteEvent(6.5, 6.7, 66, 66.0, 0.9, beats=0.5),
    ]
    base_notes = notes_to_jianpu(
        events, key="C Major", tempo_bpm=120.0, annotate_style=False
    ).notes
    # Override note 8 to "b6" (since C Major prefers sharps by default) and note 14 as instrumental.
    mixed_notes = list(base_notes)
    mixed_notes[8] = JianpuNote(
        start_sec=mixed_notes[8].start_sec,
        end_sec=mixed_notes[8].end_sec,
        midi=68,
        degree="b6",
        octave_shift=0,
        beats=0.5,
        text_token="b6_",
    )
    mixed_notes[14] = JianpuNote(
        start_sec=mixed_notes[14].start_sec,
        end_sec=mixed_notes[14].end_sec,
        midi=66,
        degree="#4",
        octave_shift=0,
        beats=0.5,
        text_token="#4_",
        source="instrumental",
    )
    # Also add a following note 15 (vocal 5) after instrumental note 14 so instrumental note has a neighbor
    mixed_notes.append(
        JianpuNote(6.75, 7.0, 67, "5", 0, 0.5, "5_", source="vocal")
    )
    events_full = list(events) + [NoteEvent(6.75, 7.0, 67, 67.0, 0.95, beats=0.5)]

    timed_chords = [
        {"start_sec": 0.0, "end_sec": 4.4, "chord": "C"},
        {"start_sec": 4.4, "end_sec": 5.4, "chord": "D7"},
        {"start_sec": 5.4, "end_sec": 7.5, "chord": "C"},
    ]
    annotated = annotate_vocal_jianpu_notes(
        mixed_notes,
        events_full,
        timed_chords=timed_chords,
    )
    assert len(annotated) == len(mixed_notes)

    # 0: #4 -> 5 legacy scoop
    assert annotated[0].cents_offset is None
    assert annotated[0].style_tag == "scoop"
    assert annotated[0].target_degree == "5"
    assert annotated[0].hint == "滑向 5（半音趋近）"

    # 2: #2 -> 3 scoop with small +4c offset
    assert annotated[2].cents_offset == 4
    assert annotated[2].style_tag == "scoop"
    assert annotated[2].target_degree == "3"

    # 5: 4 -> #4 -> 5 passing
    assert annotated[5].style_tag == "passing"
    assert annotated[5].target_degree == "5"
    assert annotated[5].hint == "半音经过 → 5"

    # 8: 6 -> b6 -> 5 downward passing
    assert annotated[8].style_tag == "passing"
    assert annotated[8].target_degree == "5"
    assert annotated[8].hint == "半音经过 → 5"

    # 10: #4 on D7 chord tone -> untagged
    assert annotated[10].style_tag is None
    assert annotated[10].target_degree is None
    assert annotated[10].hint is None

    # 12: flat_onset (-78c)
    assert annotated[12].cents_offset == -78
    assert annotated[12].style_tag == "flat_onset"
    assert annotated[12].target_degree is None
    assert annotated[12].hint == "原唱起音偏低 (-78¢)"

    # 13: sharp_onset (+35c)
    assert annotated[13].cents_offset == 35
    assert annotated[13].style_tag == "sharp_onset"
    assert annotated[13].target_degree is None
    assert annotated[13].hint == "原唱起音偏高 (+35¢)"

    # 14: non-vocal instrumental note -> untagged
    assert annotated[14].source == "instrumental"
    assert annotated[14].style_tag is None
    assert annotated[14].cents_offset is None


def test_chord_sheet_preserves_vocal_style_hints_across_transposition() -> None:
    """align_chords_and_lyrics uses original_chord for chord protection and retains Option B fields."""
    chords = [
        ChordSegment(0.0, 2.0, "C"),
        ChordSegment(2.0, 4.0, "D7"),
    ]
    lrc = "[00:00.00]Line one\n[00:02.00]Line two\n"
    melody = [
        NoteEvent(0.2, 0.4, 66, 66.0, 0.9, beats=0.5),  # #4 -> 5 scoop on C
        NoteEvent(0.45, 0.9, 67, 67.0, 0.95, beats=1.0),
        NoteEvent(1.0, 1.3, 67, 66.22, 0.92, beats=0.5),  # flat_onset -78c on C
        NoteEvent(2.2, 2.5, 66, 66.0, 0.92, beats=0.5),  # #4 on D7 (chord tone -> untagged)
        NoteEvent(2.55, 3.0, 67, 67.0, 0.95, beats=1.0),
    ]
    sheet = align_chords_and_lyrics(
        chords,
        lrc,
        original_key="C Major",
        semitone_shift=2,  # transpose display to D Major / E7, while original_chord stays C / D7
        melody_notes=melody,
        tempo_bpm=120.0,
    )
    lyric_lines = [ln for ln in sheet.lines if ln.kind == "lyric"]
    assert len(lyric_lines) == 2

    line1_lead = lyric_lines[0].lead_jianpu_notes
    assert len(line1_lead) == 3
    assert line1_lead[0].source == "vocal"
    assert line1_lead[0].style_tag == "scoop"
    assert line1_lead[0].target_degree == "5"
    assert line1_lead[2].style_tag == "flat_onset"
    assert line1_lead[2].cents_offset == -78

    line2_lead = lyric_lines[1].lead_jianpu_notes
    assert len(line2_lead) == 2
    assert line2_lead[0].source == "vocal"
    assert line2_lead[0].style_tag is None


@pytest.mark.skipif(not _has_numpy(), reason="numpy is not installed")
def test_quantizer_stabilizes_8th_note_rhythm_and_rescues_shattered_syllable() -> None:
    """Short consonant gaps preserve 8th-note rhythm parity & shattered 0.11s syllables survive."""
    import numpy as np

    # 1. Two parallel 6-note phrases at 129.2 BPM (beat = 0.4644s) with 140-190ms vowels
    #    separated by 40-80ms unvoiced consonant gaps -> all 5 leading notes must quantize
    #    consistently to 0.50-beat 8th notes instead of jittering between 0.25 and 0.50!
    from rameau.engines.quantizer import _quantize_note_grid

    phrase_a = [
        (9.88, 10.04, 71, 71.2, 0.87),
        (10.12, 10.31, 69, 68.6, 0.86),
        (10.33, 10.51, 67, 67.0, 0.82),
        (10.63, 10.77, 66, 65.7, 0.83),
        (10.81, 10.96, 64, 64.1, 0.81),
        (10.99, 11.51, 62, 62.0, 0.91),
    ]
    phrase_b = [
        (13.61, 13.75, 71, 71.0, 0.90),
        (13.81, 13.98, 69, 69.5, 0.87),
        (14.03, 14.18, 67, 66.8, 0.83),
        (14.22, 14.41, 66, 65.2, 0.86),
        (14.44, 14.71, 64, 63.3, 0.79),
        (14.72, 15.17, 61, 61.2, 0.87),
    ]
    qa = _quantize_note_grid(phrase_a, tempo_bpm=129.2, grid_subdivision=16)
    qb = _quantize_note_grid(phrase_b, tempo_bpm=129.2, grid_subdivision=16)
    assert [n.beats for n in qa] == [0.5, 0.5, 0.5, 0.5, 0.5, 1.0]
    assert [n.beats for n in qb] == [0.5, 0.5, 0.5, 0.5, 0.5, 1.0]

    # Genuine rapid 16th notes (0.08s vowel + 0.03s gap = 0.11s = 0.24b) remain 0.25b!
    rapid_16ths = [
        (0.00, 0.08, 69, 69.0, 0.85),
        (0.11, 0.19, 69, 69.0, 0.85),
        (0.22, 0.45, 69, 69.0, 0.85),
    ]
    q16 = _quantize_note_grid(rapid_16ths, tempo_bpm=129.2, grid_subdivision=16)
    assert [n.beats for n in q16[:2]] == [0.25, 0.25]

    # 2. A single 0.11s syllable with a brief 10ms unvoiced frame + 0.9st pitch dip in the middle
    #    (50ms @ 67.6 + 30ms @ 66.7 + 10ms dip + 20ms @ 67.9) must coalesce and survive clean mode!
    times = np.arange(60, dtype=np.float64) * 0.01
    midi_vals = np.zeros(60, dtype=np.float64)
    midi_vals[10:15] = 67.65
    midi_vals[15:18] = 66.75
    # frame 18 is 10ms unvoiced dip
    midi_vals[19:21] = 67.90
    midi_vals[32:50] = 66.00  # next syllable after 0.11s gap
    freqs = np.where(midi_vals > 0.0, 440.0 * np.power(2.0, (midi_vals - 69.0) / 12.0), 0.0)
    confs = np.where(midi_vals > 0.0, 0.80, 0.0)
    contour = np.column_stack((times, freqs, confs)).astype(np.float32)

    res = segment_pitch_contour(
        contour,
        tempo_bpm=129.2,
        grid_subdivision=16,
        detail_level="clean",
        key_name="D Major",
    )
    assert [n.midi for n in res.notes] == [67, 66]
