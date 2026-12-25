"""Tests for arrangement intelligence: bassline, chord texture, vocal-gap fills, and sheet layers."""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rameau.config import Settings
from rameau.db import connect, init_db
from rameau.engines.arrangement import (
    ChordTexture,
    classify_chord_texture,
    extract_bassline_notes,
    extract_vocal_gap_fills,
)
from rameau.engines.basic_pitch_ext import PolyphonicNote
from rameau.engines.chordino import ChordSegment
from rameau.main import create_app
from rameau.services.jianpu import JianpuNote
from rameau.services.songs import create_audio_song, update_song_status, upsert_asset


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


def test_extract_bassline_notes_bottom_voice_chord_boost_and_quantization() -> None:
    chords = [
        ChordSegment(0.0, 2.0, "C", 0.9),
        ChordSegment(2.0, 4.0, "G/B", 0.9),
        ChordSegment(4.0, 6.0, "Am7", 0.9),
    ]
    poly_notes = [
        # C chord [0..2s]: bass C2 (36) + G2 (43) + upper chord C4/E4/G4 (ignored) + micro-blip
        PolyphonicNote(0.0, 1.0, 36, 0.85),
        PolyphonicNote(0.0, 1.0, 43, 0.80),
        PolyphonicNote(0.0, 1.0, 60, 0.90),
        PolyphonicNote(0.0, 1.0, 64, 0.85),
        # Micro-blip < 0.12s -> discarded
        PolyphonicNote(1.05, 1.13, 38, 0.75),
        # Second bass note on C: E2 (40) split with tiny 0.03s stutter dip -> merged
        PolyphonicNote(1.25, 1.60, 40, 0.82),
        PolyphonicNote(1.63, 2.00, 40, 0.80),
        # G/B chord [2..4s]: competing D2 (38) vs slash-bass B2 (47)? Wait: D2 is 9st below B2,
        # while B1 (35) or close clash A1 (33) vs B1 (35): B1 matches slash-bass B (pc=11)
        PolyphonicNote(2.0, 3.5, 45, 0.72),  # A2 (pc=9)
        PolyphonicNote(2.0, 3.5, 47, 0.84),  # B2 (pc=11, slash bass!) -> wins over A2
        # Am7 chord [4..6s]: A2 (45, root) vs C3 (48, 3rd) + weak ghost E1 (28, amp 0.12 < 0.30*0.85)
        PolyphonicNote(4.0, 5.5, 28, 0.12),
        PolyphonicNote(4.0, 5.5, 45, 0.85),
        PolyphonicNote(4.0, 5.5, 48, 0.78),
    ]

    bass = extract_bassline_notes(
        poly_notes,
        chords,
        tempo_bpm=120.0,
        beat_offset_sec=0.0,
        grid_subdivision=16,
    )

    assert [n.midi for n in bass] == [36, 40, 47, 45]
    assert bass[0].start_beat == pytest.approx(0.0, abs=1e-4)
    assert bass[0].beats == pytest.approx(2.0, abs=1e-4)
    assert bass[1].beats == pytest.approx(1.5, abs=1e-4)
    assert bass[2].start_beat == pytest.approx(4.0, abs=1e-4)
    assert bass[3].start_beat == pytest.approx(8.0, abs=1e-4)

    for prev, cur in itertools.pairwise(bass):
        assert prev.end_sec <= cur.start_sec + 1e-6
        assert (prev.start_beat or 0.0) + (prev.beats or 0.0) <= (cur.start_beat or 0.0) + 1e-6

    # Fallback MIDI 28..60 when < 4 notes in 28..55
    upper_bass_poly = [
        PolyphonicNote(0.0, 0.5, 57, 0.8),
        PolyphonicNote(0.5, 1.0, 59, 0.8),
        PolyphonicNote(1.0, 1.5, 60, 0.8),
        PolyphonicNote(1.5, 2.0, 67, 0.8),  # > 60 excluded
    ]
    fallback_bass = extract_bassline_notes(upper_bass_poly, chords, tempo_bpm=120.0)
    assert [n.midi for n in fallback_bass] == [57, 59, 60]

    # Real-world noisy bass consolidation: jittered C2+C3 octave harmonic + mid-register G3 (55)
    # pulse + weak Eb2 (39) kick-drum transient must collapse into a single steady C2 note.
    noisy_c_bar = [
        PolyphonicNote(0.00, 0.25, 55, 0.70),  # G3 mid-register pulse (> 50 ignored)
        PolyphonicNote(0.00, 0.45, 48, 0.62),  # C3 2nd harmonic
        PolyphonicNote(0.06, 0.50, 36, 0.58),  # C2 fundamental slightly jittered
        PolyphonicNote(0.50, 0.98, 48, 0.60),  # C3 sustained next beat
        PolyphonicNote(0.54, 0.96, 36, 0.61),  # C2 fundamental
        PolyphonicNote(1.00, 1.20, 39, 0.38),  # Weak Eb2 non-chord kick-drum ghost -> dropped
        PolyphonicNote(1.50, 1.98, 43, 0.75),  # G2 (5) steady bass note
    ]
    clean_bass = extract_bassline_notes(
        noisy_c_bar,
        [ChordSegment(0.0, 2.0, "C", 0.9)],
        tempo_bpm=120.0,
    )
    assert [n.midi for n in clean_bass] == [36, 43]
    assert clean_bass[0].beats == pytest.approx(2.0, abs=1e-4)
    assert clean_bass[1].beats == pytest.approx(1.0, abs=1e-4)


def test_classify_chord_texture_all_five_patterns_and_short_silence() -> None:
    tempo = 120.0  # 1 beat = 0.5s, span [0, 2.0] = 4 beats

    # 1. Sustain (pad chord ringing across the bar)
    sustain_notes = [
        PolyphonicNote(0.0, 2.0, 48, 0.8),
        PolyphonicNote(0.0, 2.0, 60, 0.75),
        PolyphonicNote(0.0, 2.0, 64, 0.75),
        PolyphonicNote(0.0, 2.0, 67, 0.75),
    ]
    t_sus = classify_chord_texture(sustain_notes, 0.0, 2.0, tempo_bpm=tempo)
    assert t_sus == ChordTexture("sustain", "铺底", "长音铺底 · 延音垫底")

    # Single long sustained note >= 2.0 beats also yields 'sustain'
    single_long = [PolyphonicNote(0.0, 1.5, 48, 0.8)]
    t_single_sus = classify_chord_texture(single_long, 0.0, 2.0, tempo_bpm=tempo)
    assert t_single_sus is not None and t_single_sus.kind == "sustain"

    # 2. Block (on-beat simultaneous chord hits)
    block_notes = [
        PolyphonicNote(t, t + 0.4, m, 0.8)
        for t in (0.0, 0.5, 1.0, 1.5)
        for m in (60, 64, 67)
    ]
    t_blk = classify_chord_texture(block_notes, 0.0, 2.0, tempo_bpm=tempo)
    assert t_blk == ChordTexture("block", "柱式", "柱式和弦 · 正拍齐奏")

    # 3. Arpeggio (8th-note single-note staggered chord tones)
    arp_pitches = [60, 64, 67, 72, 67, 64, 60, 64]
    arp_notes = [
        PolyphonicNote(idx * 0.25, idx * 0.25 + 0.24, midi, 0.78)
        for idx, midi in enumerate(arp_pitches)
    ]
    t_arp = classify_chord_texture(arp_notes, 0.0, 2.0, tempo_bpm=tempo)
    assert t_arp == ChordTexture("arpeggio", "分解", "分解琶音 · 错拍展开")

    # 4. Oom-pah (low bass < 55 alternating with mid/high chord >= 55)
    oom_pah_notes = [
        PolyphonicNote(0.0, 0.4, 36, 0.88),
        PolyphonicNote(0.5, 0.9, 60, 0.75),
        PolyphonicNote(0.5, 0.9, 64, 0.75),
        PolyphonicNote(0.5, 0.9, 67, 0.75),
        PolyphonicNote(1.0, 1.4, 43, 0.85),
        PolyphonicNote(1.5, 1.9, 60, 0.75),
        PolyphonicNote(1.5, 1.9, 64, 0.75),
        PolyphonicNote(1.5, 1.9, 67, 0.75),
    ]
    t_oom = classify_chord_texture(oom_pah_notes, 0.0, 2.0, tempo_bpm=tempo)
    assert t_oom == ChordTexture("oom_pah", "低音交替", "低音交替 · 强拍低音 + 弱拍和弦")

    # 5. Syncopated (off-beat chord strums skipping strong integer beats)
    sync_notes = [
        PolyphonicNote(t, t + 0.22, m, 0.8)
        for t in (0.25, 0.75, 1.25, 1.75)
        for m in (60, 64, 67)
    ]
    t_sync = classify_chord_texture(sync_notes, 0.0, 2.0, tempo_bpm=tempo)
    assert t_sync == ChordTexture("syncopated", "切分", "切分律动 · 反拍扫弦")

    # 6. Straight 8th-note block chords (hitting BOTH downbeats and half-beats) MUST NOT be syncopated!
    straight_8th_block = [
        PolyphonicNote(idx * 0.25, idx * 0.25 + 0.22, m, 0.8)
        for idx in range(8)
        for m in (60, 64, 67)
    ]
    t_straight_blk = classify_chord_texture(straight_8th_block, 0.0, 2.0, tempo_bpm=tempo)
    assert t_straight_blk == ChordTexture("block", "柱式", "柱式和弦 · 正拍齐奏")

    # Edge cases -> None
    assert classify_chord_texture(block_notes, 0.0, 0.2, tempo_bpm=tempo) is None  # < 0.5 beats
    assert classify_chord_texture([], 0.0, 2.0, tempo_bpm=tempo) is None
    assert classify_chord_texture([PolyphonicNote(0.0, 0.4, 60, 0.8)], 0.0, 2.0, tempo_bpm=tempo) is None


def test_extract_vocal_gap_fills_strictly_respects_guard_and_silence_windows() -> None:
    # Line [10.0, 16.0] at 120 BPM (min_gap = max(0.55, 0.5) = 0.55s; guard = 0.15s)
    # Vocal phrase 1: 10.0..11.2
    # Internal vocal pause: 11.2..13.0 -> clean window [11.35, 12.85] (1.5s >= 0.55s)
    # Vocal phrase 2: 13.0..14.0
    # Trailing silence: 14.0..16.0 -> clean window [14.15, 16.0] (1.85s >= 0.55s)
    vocal_notes = [
        JianpuNote(10.0, 10.6, 60, "1", 0, 1.2, "1"),
        JianpuNote(10.6, 11.2, 62, "2", 0, 1.2, "2"),
        JianpuNote(13.0, 14.0, 64, "3", 0, 2.0, "3 -"),
    ]
    inst_notes = [
        # Overlaps vocal phrase 1 -> MUST be excluded
        JianpuNote(10.1, 10.5, 67, "5", 0, 0.8, "5_"),
        # Inside guard margin (< 11.2 + 0.15 = 11.35) -> MUST be excluded
        JianpuNote(11.25, 11.6, 69, "6", 0, 0.7, "6_"),
        # Inside clean internal pause [11.35, 12.85] -> KEPT!
        JianpuNote(11.5, 12.0, 67, "5", 0, 1.0, "5"),
        JianpuNote(12.0, 12.5, 64, "3", 0, 1.0, "3"),
        # Overlaps vocal phrase 2 -> MUST be excluded
        JianpuNote(13.2, 13.8, 72, "1", 1, 1.2, "1'"),
        # Inside clean trailing silence [14.15, 16.0] -> KEPT and clipped if extending past 16.0
        JianpuNote(14.5, 15.0, 67, "5", 0, 1.0, "5"),
        JianpuNote(15.0, 16.4, 69, "6", 0, 2.8, "6 - -"),
    ]

    fills = extract_vocal_gap_fills(
        10.0,
        16.0,
        vocal_notes,
        inst_notes,
        tempo_bpm=120.0,
    )
    assert [n.degree for n in fills] == ["5", "3", "5", "6"]
    assert all(n.source == "fill" for n in fills)
    assert fills[-1].end_sec == pytest.approx(16.0, abs=1e-4)
    for fn in fills:
        for vn in vocal_notes:
            assert fn.end_sec <= vn.start_sec - 0.15 + 1e-4 or fn.start_sec >= vn.end_sec + 0.15 - 1e-4

    # Empty vocal notes on a line -> no fills
    assert extract_vocal_gap_fills(10.0, 16.0, [], inst_notes, tempo_bpm=120.0) == []


def test_api_sheet_auto_relay_fills_bass_textures_and_transposition_invariance(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    settings.ensure_dirs()
    init_db(settings.db_path)

    song, _job = create_audio_song(
        settings.db_path,
        title="Arrangement Layer Song",
        artist="Rameau Ensemble",
        source_ref="/tmp/dummy.wav",
    )
    song_id = song["id"]
    song_dir = settings.songs_dir / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    update_song_status(settings.db_path, song_id, status="ready", original_key="C Major")
    conn = connect(settings.db_path)
    try:
        conn.execute("UPDATE jobs SET status = 'completed' WHERE song_id = ?", (song_id,))
        conn.commit()
    finally:
        conn.close()

    # Chords: Intro [0..2s] C, Lyric [2..8s] Am -> F, Interlude [8..12s] G -> C
    chords_payload = {
        "original_key": "C Major",
        "tempo_bpm": 120.0,
        "beat_offset_sec": 0.0,
        "time_signature": "4/4",
        "duration_sec": 12.0,
        "engine": "chordino",
        "chords": [
            {"start_sec": 0.0, "end_sec": 2.0, "chord": "C", "confidence": 0.9},
            {"start_sec": 2.0, "end_sec": 5.0, "chord": "Am", "confidence": 0.9},
            {"start_sec": 5.0, "end_sec": 8.0, "chord": "F", "confidence": 0.9},
            {"start_sec": 8.0, "end_sec": 10.0, "chord": "G", "confidence": 0.9},
            {"start_sec": 10.0, "end_sec": 12.0, "chord": "C", "confidence": 0.9},
        ],
    }
    (song_dir / "chords.json").write_text(json.dumps(chords_payload), encoding="utf-8")
    upsert_asset(
        settings.db_path,
        song_id=song_id,
        asset_type="chords_json",
        rel_path=f"songs/{song_id}/chords.json",
    )

    lrc_text = "[00:02.00]Sing this melody\n[00:08.00]Second lyric line\n[00:12.00]Outro line\n"
    (song_dir / "lyrics.lrc").write_text(lrc_text, encoding="utf-8")
    upsert_asset(
        settings.db_path,
        song_id=song_id,
        asset_type="lyrics_lrc",
        rel_path=f"songs/{song_id}/lyrics.lrc",
        meta={"lyric_offset_sec": 0.0, "lyric_offset_manual": True},
    )

    # Vocal melody: sung 2.0..3.0, internal pause 3.0..5.5, sung 5.5..6.8, trailing gap 6.8..8.0 (<2s so stays on lyric line!)
    melody_payload = {
        "tempo_bpm": 120.0,
        "beat_offset_sec": 0.0,
        "time_signature": "4/4",
        "detail_level": "clean",
        "notes": [
            {"start_sec": 2.0, "end_sec": 2.5, "midi": 60, "confidence": 0.95, "beats": 1.0, "start_beat": 4.0},
            {"start_sec": 2.5, "end_sec": 3.0, "midi": 64, "confidence": 0.94, "beats": 1.0, "start_beat": 5.0},
            {"start_sec": 5.5, "end_sec": 6.8, "midi": 67, "confidence": 0.93, "beats": 2.6, "start_beat": 11.0},
        ],
    }
    (song_dir / "melody_notes.json").write_text(json.dumps(melody_payload), encoding="utf-8")
    upsert_asset(
        settings.db_path,
        song_id=song_id,
        asset_type="melody_notes_json",
        rel_path=f"songs/{song_id}/melody_notes.json",
    )

    # Polyphonic notes covering:
    # - Intro [0..2s]: arpeggio + bass C2 (36)
    # - Am [2..5s]: oom-pah bass A2 (45) + upper Am chord
    # - F [5..8s]: block chord F3/A3/C4 + bass F2 (41)
    # - G [8..10s]: sustain G2/B3/D4/G4
    # - C [10..12s]: syncopated off-beat chords + bass C2 (36)
    poly_notes = [
        # Intro C [0..2s] arpeggio + bass
        {"start_sec": 0.0, "end_sec": 1.5, "midi": 36, "amplitude": 0.85},
        {"start_sec": 0.0, "end_sec": 0.24, "midi": 60, "amplitude": 0.75},
        {"start_sec": 0.25, "end_sec": 0.49, "midi": 64, "amplitude": 0.75},
        {"start_sec": 0.50, "end_sec": 0.74, "midi": 67, "amplitude": 0.75},
        {"start_sec": 0.75, "end_sec": 0.99, "midi": 72, "amplitude": 0.75},
        {"start_sec": 1.00, "end_sec": 1.24, "midi": 67, "amplitude": 0.75},
        {"start_sec": 1.25, "end_sec": 1.49, "midi": 64, "amplitude": 0.75},
        # Am [2..5s] oom-pah
        {"start_sec": 2.0, "end_sec": 2.4, "midi": 45, "amplitude": 0.88},
        {"start_sec": 2.5, "end_sec": 2.9, "midi": 60, "amplitude": 0.75},
        {"start_sec": 2.5, "end_sec": 2.9, "midi": 64, "amplitude": 0.75},
        {"start_sec": 2.5, "end_sec": 2.9, "midi": 69, "amplitude": 0.75},
        {"start_sec": 3.0, "end_sec": 3.4, "midi": 45, "amplitude": 0.86},
        {"start_sec": 3.5, "end_sec": 3.9, "midi": 60, "amplitude": 0.75},
        {"start_sec": 3.5, "end_sec": 3.9, "midi": 64, "amplitude": 0.75},
        {"start_sec": 3.5, "end_sec": 3.9, "midi": 69, "amplitude": 0.75},
        # F [5..8s] block + bass
        {"start_sec": 5.0, "end_sec": 5.4, "midi": 41, "amplitude": 0.90},
        {"start_sec": 5.0, "end_sec": 5.4, "midi": 60, "amplitude": 0.78},
        {"start_sec": 5.0, "end_sec": 5.4, "midi": 65, "amplitude": 0.78},
        {"start_sec": 5.5, "end_sec": 5.9, "midi": 60, "amplitude": 0.78},
        {"start_sec": 5.5, "end_sec": 5.9, "midi": 65, "amplitude": 0.78},
        {"start_sec": 6.0, "end_sec": 6.4, "midi": 41, "amplitude": 0.88},
        {"start_sec": 6.0, "end_sec": 6.4, "midi": 60, "amplitude": 0.78},
        {"start_sec": 6.0, "end_sec": 6.4, "midi": 65, "amplitude": 0.78},
        # G [8..10s] sustain
        {"start_sec": 8.0, "end_sec": 10.0, "midi": 43, "amplitude": 0.86},
        {"start_sec": 8.0, "end_sec": 10.0, "midi": 59, "amplitude": 0.75},
        {"start_sec": 8.0, "end_sec": 10.0, "midi": 62, "amplitude": 0.75},
        # C [10..12s] syncopated + bass
        {"start_sec": 10.0, "end_sec": 11.5, "midi": 36, "amplitude": 0.88},
        {"start_sec": 10.25, "end_sec": 10.45, "midi": 60, "amplitude": 0.78},
        {"start_sec": 10.25, "end_sec": 10.45, "midi": 64, "amplitude": 0.78},
        {"start_sec": 10.75, "end_sec": 10.95, "midi": 60, "amplitude": 0.78},
        {"start_sec": 10.75, "end_sec": 10.95, "midi": 64, "amplitude": 0.78},
        {"start_sec": 11.25, "end_sec": 11.45, "midi": 60, "amplitude": 0.78},
        {"start_sec": 11.25, "end_sec": 11.45, "midi": 64, "amplitude": 0.78},
    ]
    skyline_notes = [
        # Intro [0..2s]
        {"start_sec": 0.25, "end_sec": 0.75, "midi": 64, "confidence": 0.8, "beats": 1.0, "start_beat": 0.5},
        {"start_sec": 0.75, "end_sec": 1.25, "midi": 67, "confidence": 0.8, "beats": 1.0, "start_beat": 1.5},
        # Sung overlap [2..3.5s] -> must NOT leak into lead_jianpu_notes or fill_jianpu_notes on lyric line!
        {"start_sec": 2.25, "end_sec": 2.75, "midi": 69, "confidence": 0.8, "beats": 1.0, "start_beat": 4.5},
        # Clean internal pause [3.0..5.5s] -> captured as fill_jianpu_notes!
        {"start_sec": 3.80, "end_sec": 4.30, "midi": 65, "confidence": 0.85, "beats": 1.0, "start_beat": 7.6},
        {"start_sec": 4.30, "end_sec": 4.80, "midi": 64, "confidence": 0.85, "beats": 1.0, "start_beat": 8.6},
        # Clean trailing gap [6.8..8.0s] -> captured as fill_jianpu_notes!
        {"start_sec": 7.10, "end_sec": 7.60, "midi": 62, "confidence": 0.84, "beats": 1.0, "start_beat": 14.2},
        # Interlude [8..12s] -> relayed into lead_jianpu_notes on instrumental line!
        {"start_sec": 8.50, "end_sec": 9.50, "midi": 71, "confidence": 0.90, "beats": 2.0, "start_beat": 17.0},
    ]
    inst_payload = {
        "tempo_bpm": 120.0,
        "beat_offset_sec": 0.0,
        "time_signature": "4/4",
        "engine": "basic_pitch_onnx",
        "provider": "CPUExecutionProvider",
        "duration_sec": 12.0,
        "polyphonic_notes": poly_notes,
        "skyline_notes": skyline_notes,
    }
    (song_dir / "instrumental_notes.json").write_text(json.dumps(inst_payload), encoding="utf-8")
    upsert_asset(
        settings.db_path,
        song_id=song_id,
        asset_type="instrumental_notes_json",
        rel_path=f"songs/{song_id}/instrumental_notes.json",
    )

    app = create_app(settings)
    with TestClient(app) as client:
        t0 = time.perf_counter()
        resp_c = client.get(f"/api/v1/songs/{song_id}/sheet")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert resp_c.status_code == 200
        assert elapsed_ms < 500.0
        sheet_c = resp_c.json()

        assert sheet_c["has_jianpu"] is True
        assert sheet_c["has_instrumental_jianpu"] is True
        assert sheet_c["has_bass_jianpu"] is True
        assert sheet_c["has_fill_jianpu"] is True
        assert sheet_c["has_chord_textures"] is True

        intro_line = next(ln for ln in sheet_c["lines"] if ln["label"] == "Intro")
        lyric_line = next(ln for ln in sheet_c["lines"] if ln["kind"] == "lyric")

        # Lead auto-relay & source tags (sung overlap at 2.25s excluded from lead & fill!)
        assert [n["degree"] for n in intro_line["lead_jianpu_notes"]] == ["3", "5"]
        assert all(n["source"] == "instrumental" for n in intro_line["lead_jianpu_notes"])

        assert [n["degree"] for n in lyric_line["lead_jianpu_notes"]] == ["1", "3", "5"]
        assert all(n["source"] == "vocal" for n in lyric_line["lead_jianpu_notes"])

        # Vocal-gap fills on lyric line
        assert [n["degree"] for n in lyric_line["fill_jianpu_notes"]] == ["4", "3", "2"]
        assert all(n["source"] == "fill" for n in lyric_line["fill_jianpu_notes"])

        # Backwards compatibility: jianpu_notes & instrumental_jianpu_notes still present
        assert len(lyric_line["jianpu_notes"]) == 3
        assert len(intro_line["instrumental_jianpu_notes"]) == 2

        # Bassline notes present with source='bass'
        all_bass = [n for ln in sheet_c["lines"] for n in ln["bass_jianpu_notes"]]
        assert len(all_bass) >= 4
        assert all(n["source"] == "bass" for n in all_bass)

        # Inline chord textures present
        all_chords = [ic for ln in sheet_c["lines"] for ic in ln["chords"]]
        assert all(ic["texture"] is not None and ic["texture_label"] for ic in all_chords)
        assert intro_line["chords"][0]["texture"] in {"arpeggio", "oom_pah", "sustain", "block", "syncopated"}

        # Transposition invariance (+2 semitones -> D Major, 1=D, Movable-Do digits unchanged!)
        sheet_d = client.get(
            f"/api/v1/songs/{song_id}/sheet",
            params={"semitone_shift": 2},
        ).json()
        assert sheet_d["target_key"] == "D Major"
        assert sheet_d["jianpu_key_header"] == "1=D"

        intro_d = next(ln for ln in sheet_d["lines"] if ln["label"] == "Intro")
        lyric_d = next(ln for ln in sheet_d["lines"] if ln["kind"] == "lyric")
        assert [n["degree"] for n in intro_d["lead_jianpu_notes"]] == [
            n["degree"] for n in intro_line["lead_jianpu_notes"]
        ]
        assert [n["degree"] for n in lyric_d["lead_jianpu_notes"]] == [
            n["degree"] for n in lyric_line["lead_jianpu_notes"]
        ]
        assert [n["degree"] for n in lyric_d["fill_jianpu_notes"]] == [
            n["degree"] for n in lyric_line["fill_jianpu_notes"]
        ]
        all_bass_d = [n for ln in sheet_d["lines"] for n in ln["bass_jianpu_notes"]]
        assert [n["degree"] for n in all_bass_d] == [n["degree"] for n in all_bass]
