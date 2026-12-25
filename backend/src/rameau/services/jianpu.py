"""Movable-Do Jianpu (numbered musical notation) conversion and formatting.

Pure Python standard library + `rameau.services.music_theory` (zero heavy dependencies).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from rameau.engines.quantizer import NoteEvent
from rameau.services.music_theory import format_key_name, key_prefers_flats, parse_key_name

_SHARP_DEGREES: tuple[str, ...] = (
    "1",
    "#1",
    "2",
    "#2",
    "3",
    "4",
    "#4",
    "5",
    "#5",
    "6",
    "#6",
    "7",
)
_FLAT_DEGREES: tuple[str, ...] = (
    "1",
    "b2",
    "2",
    "b3",
    "3",
    "4",
    "b5",
    "5",
    "b6",
    "6",
    "b7",
    "7",
)

_LINE_START_TOLERANCE_SEC = 0.12
_LINE_END_GUARD_SEC = 0.05

JianpuSource = Literal["vocal", "instrumental", "fill", "bass"]


@dataclass(frozen=True, slots=True)
class JianpuNote:
    """A single melody note rendered in Movable-Do Jianpu notation."""

    start_sec: float
    end_sec: float
    midi: int
    degree: str
    octave_shift: int
    beats: float
    text_token: str
    source: JianpuSource | None = None


@dataclass(frozen=True, slots=True)
class JianpuScore:
    """Complete Movable-Do Jianpu score with barline grouping."""

    key: str
    jianpu_key_header: str
    tempo_bpm: float
    time_signature: str
    base_tonic_midi: int
    notes: list[JianpuNote]
    bars: list[list[JianpuNote]]


def resolve_jianpu_tonic(key: str) -> tuple[int, str, bool]:
    """Resolve a musical key into `(movable_do_tonic_pc, header_str, prefer_flats)`.

    Major keys map `1` directly to the key tonic (e.g. `'C Major'` -> `(0, '1=C', False)`).
    Minor keys follow standard Chinese Movable-Do convention where `1` is the relative
    major tonic and the minor tonic is `6` (e.g. `'A Minor'` -> `(0, '1=C (A Minor)', False)`).
    """
    pitch_class, mode = parse_key_name(key)
    canonical = format_key_name(pitch_class, mode)
    prefer_flats = key_prefers_flats(canonical)

    if mode == "major":
        root = canonical.split()[0]
        return pitch_class, f"1={root}", prefer_flats

    rel_major_pc = (pitch_class + 3) % 12
    rel_major_canonical = format_key_name(rel_major_pc, "major")
    rel_major_root = rel_major_canonical.split()[0]
    return rel_major_pc, f"1={rel_major_root} ({canonical})", prefer_flats


def midi_to_jianpu_token(
    midi: int,
    *,
    base_tonic_midi: int,
    prefer_flats: bool = False,
) -> tuple[str, int]:
    """Convert a MIDI note number to `(degree, octave_shift)` relative to `base_tonic_midi`."""
    rel = int(midi) - int(base_tonic_midi)
    octave_shift, semitone = divmod(rel, 12)
    table = _FLAT_DEGREES if prefer_flats else _SHARP_DEGREES
    return table[semitone], octave_shift


def format_jianpu_note_text(degree: str, octave_shift: int, beats: float) -> str:
    """Format a Jianpu scale degree, octave dots, and beat duration into a compact text token."""
    if octave_shift > 0:
        dots = "'" * octave_shift
        core = f"{degree}{dots}"
    elif octave_shift < 0:
        dots = "," * (-octave_shift)
        core = f"{degree}{dots}"
    else:
        core = degree

    if beats >= 3.5:
        return f"{core} - - -"
    if beats >= 2.5:
        return f"{core} - -"
    if beats >= 1.75:
        return f"{core} -"
    if beats >= 1.25:
        return f"{core}."
    if beats >= 0.875:
        return core
    if beats >= 0.625:
        return f"{core}_."
    if beats >= 0.375:
        return f"{core}_"
    return f"{core}="


def _choose_base_tonic_midi(notes: Sequence[NoteEvent], tonic_pc: int) -> int:
    """Pick `base_tonic_midi` (`base % 12 == tonic_pc`) placing median MIDI in [base, base+11]."""
    if not notes:
        return 60 + (tonic_pc % 12)
    median_midi = float(statistics.median(note.midi for note in notes))
    octave_floor = math.floor((median_midi - float(tonic_pc)) / 12.0)
    return octave_floor * 12 + (tonic_pc % 12)


def _partition_into_bars(
    notes: Sequence[JianpuNote],
    beats_per_bar: int,
) -> list[list[JianpuNote]]:
    """Partition sequential Jianpu notes into bars of approximately `beats_per_bar` beats."""
    bar_cap = float(beats_per_bar)
    bars: list[list[JianpuNote]] = []
    current_bar: list[JianpuNote] = []
    current_beats = 0.0

    for jnote in notes:
        if current_bar and (current_beats + jnote.beats) > (bar_cap + 1e-6):
            bars.append(current_bar)
            current_bar = []
            current_beats = 0.0

        current_bar.append(jnote)
        current_beats += jnote.beats

        if current_beats >= (bar_cap - 1e-6):
            bars.append(current_bar)
            current_bar = []
            current_beats = 0.0

    if current_bar:
        bars.append(current_bar)

    return bars


def notes_to_jianpu(
    notes: Sequence[NoteEvent],
    *,
    key: str = "C Major",
    tempo_bpm: float = 100.0,
    beats_per_bar: int = 4,
) -> JianpuScore:
    """Convert quantized NoteEvents into a Movable-Do JianpuScore grouped into bars."""
    if not math.isfinite(tempo_bpm) or tempo_bpm <= 0.0:
        raise ValueError(f"tempo_bpm must be finite and > 0, got {tempo_bpm!r}")
    if beats_per_bar < 1:
        raise ValueError(f"beats_per_bar must be >= 1, got {beats_per_bar!r}")

    pitch_class, mode = parse_key_name(key)
    canonical_key = format_key_name(pitch_class, mode)
    tonic_pc, jianpu_key_header, prefer_flats = resolve_jianpu_tonic(canonical_key)
    base_tonic_midi = _choose_base_tonic_midi(notes, tonic_pc)

    jianpu_notes: list[JianpuNote] = []
    for note in notes:
        if note.beats is not None and math.isfinite(note.beats) and note.beats > 0.0:
            beats = float(note.beats)
        else:
            dur_sec = max(0.0, float(note.end_sec) - float(note.start_sec))
            beats = max(0.25, dur_sec * float(tempo_bpm) / 60.0)

        degree, octave_shift = midi_to_jianpu_token(
            note.midi,
            base_tonic_midi=base_tonic_midi,
            prefer_flats=prefer_flats,
        )
        token = format_jianpu_note_text(degree, octave_shift, beats)
        jianpu_notes.append(
            JianpuNote(
                start_sec=round(float(note.start_sec), 4),
                end_sec=round(float(note.end_sec), 4),
                midi=int(note.midi),
                degree=degree,
                octave_shift=octave_shift,
                beats=round(beats, 4),
                text_token=token,
            )
        )

    bars = _partition_into_bars(jianpu_notes, beats_per_bar)
    return JianpuScore(
        key=canonical_key,
        jianpu_key_header=jianpu_key_header,
        tempo_bpm=round(float(tempo_bpm), 2),
        time_signature=f"{beats_per_bar}/4",
        base_tonic_midi=base_tonic_midi,
        notes=jianpu_notes,
        bars=bars,
    )


def render_jianpu_text(score: JianpuScore, *, bars_per_line: int = 4) -> str:
    """Render a JianpuScore as human-readable bar-delimited plain text."""
    if bars_per_line < 1:
        raise ValueError(f"bars_per_line must be >= 1, got {bars_per_line!r}")

    header = f"{score.jianpu_key_header}  {score.time_signature}  BPM={round(score.tempo_bpm)}"
    if not score.bars:
        return header

    rows: list[str] = [header]
    for start_idx in range(0, len(score.bars), bars_per_line):
        chunk = score.bars[start_idx : start_idx + bars_per_line]
        bar_texts = [" ".join(note.text_token for note in bar) for bar in chunk]
        rows.append(f"| {' | '.join(bar_texts)} |")
    return "\n".join(rows)


def filter_line_jianpu_notes(
    notes: Sequence[JianpuNote],
    start_sec: float,
    end_sec: float,
) -> list[JianpuNote]:
    """Return timed JianpuNote items starting in `[start_sec - 0.12, end_sec - 0.05)`."""
    lo = float(start_sec) - _LINE_START_TOLERANCE_SEC
    hi = float(end_sec) - _LINE_END_GUARD_SEC
    return [note for note in notes if lo <= note.start_sec < hi]


def format_line_jianpu(
    notes: Sequence[JianpuNote],
    start_sec: float,
    end_sec: float,
) -> str | None:
    """Return space-joined Jianpu tokens starting in `[start_sec - 0.12, end_sec - 0.05)`."""
    matched = filter_line_jianpu_notes(notes, start_sec, end_sec)
    if not matched:
        return None
    return " ".join(note.text_token for note in matched)
