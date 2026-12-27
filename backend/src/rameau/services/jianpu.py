"""Movable-Do Jianpu (numbered musical notation) conversion and formatting.

Pure Python standard library + `rameau.services.music_theory` (zero heavy dependencies).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from rameau.engines.quantizer import NoteEvent
from rameau.services.music_theory import (
    chord_pitch_class_weights,
    format_key_name,
    key_prefers_flats,
    parse_key_name,
)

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

_LINE_MIDPOINT_ANTICIPATION_SEC = 0.10

JianpuSource = Literal["vocal", "instrumental", "fill", "bass"]
JianpuStyleTag = Literal["scoop", "passing", "flat_onset", "sharp_onset"]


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
    cents_offset: int | None = None
    style_tag: JianpuStyleTag | None = None
    target_degree: str | None = None
    hint: str | None = None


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


def _is_chromatic_degree(degree: str) -> bool:
    return degree.strip().startswith(("#", "b"))


def _extract_chord_pc_intervals(
    timed_chords: Sequence[Any] | None,
) -> list[tuple[float, float, frozenset[int]]]:
    if not timed_chords:
        return []
    intervals: list[tuple[float, float, frozenset[int]]] = []
    for item in timed_chords:
        if isinstance(item, dict):
            raw_label = item.get("original_chord") or item.get("chord") or ""
            start_val = item.get("start_sec")
            end_val = item.get("end_sec")
        else:
            raw_label = getattr(item, "original_chord", None) or getattr(item, "chord", "")
            start_val = getattr(item, "start_sec", None)
            end_val = getattr(item, "end_sec", None)
        label = str(raw_label).strip()
        if not label or label == "N" or start_val is None or end_val is None:
            continue
        try:
            start_sec = float(start_val)
            end_sec = float(end_val)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start_sec) and math.isfinite(end_sec)) or end_sec <= start_sec:
            continue
        weights = chord_pitch_class_weights(label)
        pcs = frozenset(pc for pc, w in weights.items() if w > 0.0)
        if pcs:
            intervals.append((start_sec, end_sec, pcs))
    intervals.sort(key=lambda entry: (entry[0], entry[1]))
    return intervals


def _resolve_chord_pcs_at(
    midpoint_sec: float,
    chord_intervals: Sequence[tuple[float, float, frozenset[int]]],
) -> frozenset[int] | None:
    for c_start, c_end, pcs in chord_intervals:
        if c_start <= midpoint_sec < c_end:
            return pcs
        if c_start > midpoint_sec:
            break
    return None


def _match_note_event(
    jnote: JianpuNote,
    index: int,
    note_events: Sequence[NoteEvent] | None,
) -> NoteEvent | None:
    if not note_events:
        return None
    if index < len(note_events):
        cand = note_events[index]
        if int(cand.midi) == jnote.midi and abs(float(cand.start_sec) - jnote.start_sec) <= 0.01:
            return cand
    best: NoteEvent | None = None
    best_diff = 0.02 + 1e-9
    for ev in note_events:
        if int(ev.midi) != jnote.midi:
            continue
        diff = abs(float(ev.start_sec) - jnote.start_sec)
        if diff <= best_diff:
            best_diff = diff
            best = ev
    return best


def annotate_vocal_jianpu_notes(
    notes: Sequence[JianpuNote],
    note_events: Sequence[NoteEvent] | None = None,
    *,
    timed_chords: Sequence[Any] | None = None,
) -> list[JianpuNote]:
    """Attach non-collapsing vocal style & pitch-drift annotations without altering note count."""
    if not notes:
        return []

    chord_intervals = _extract_chord_pc_intervals(timed_chords)
    vocal_indices = [i for i, n in enumerate(notes) if n.source in (None, "vocal")]
    out = list(notes)

    for pos, idx in enumerate(vocal_indices):
        cur = notes[idx]
        prev_note = notes[vocal_indices[pos - 1]] if pos > 0 else None
        next_note = (
            notes[vocal_indices[pos + 1]] if pos + 1 < len(vocal_indices) else None
        )

        matched_event = _match_note_event(cur, idx, note_events)
        if matched_event is not None:
            raw_midi = float(matched_event.raw_midi)
            if math.isfinite(raw_midi) and raw_midi != float(cur.midi):
                cents_offset: int | None = round((raw_midi - float(cur.midi)) * 100.0)
            else:
                cents_offset = None
        else:
            cents_offset = cur.cents_offset

        midpoint = 0.5 * (float(cur.start_sec) + float(cur.end_sec))
        active_pcs = (
            _resolve_chord_pcs_at(midpoint, chord_intervals)
            if chord_intervals
            else None
        )
        is_chord_tone = active_pcs is not None and (cur.midi % 12) in active_pcs

        style_tag: JianpuStyleTag | None = None
        target_degree: str | None = None
        hint: str | None = None

        if _is_chromatic_degree(cur.degree):
            if (
                not is_chord_tone
                and next_note is not None
                and (float(next_note.start_sec) - float(cur.end_sec)) <= 0.25
                and not _is_chromatic_degree(next_note.degree)
            ):
                has_diatonic_prev = (
                    prev_note is not None
                    and (float(cur.start_sec) - float(prev_note.end_sec)) <= 0.25
                    and not _is_chromatic_degree(prev_note.degree)
                )
                if next_note.midi - cur.midi == 1:
                    if (
                        has_diatonic_prev
                        and prev_note is not None
                        and cur.midi - prev_note.midi == 1
                    ):
                        style_tag = "passing"
                        target_degree = next_note.degree
                        hint = f"半音经过 → {next_note.degree}"
                    else:
                        style_tag = "scoop"
                        target_degree = next_note.degree
                        hint = f"滑向 {next_note.degree}（半音趋近）"
                elif next_note.midi - cur.midi == -1:
                    if (
                        has_diatonic_prev
                        and prev_note is not None
                        and prev_note.midi - cur.midi == 1
                    ):
                        style_tag = "passing"
                        target_degree = next_note.degree
                        hint = f"半音经过 → {next_note.degree}"
                    else:
                        style_tag = "scoop"
                        target_degree = next_note.degree
                        hint = f"下行趋近 → {next_note.degree}"
        elif cents_offset is not None and abs(cents_offset) >= 30:
            if cents_offset < 0:
                style_tag = "flat_onset"
                target_degree = None
                hint = f"原唱起音偏低 ({cents_offset}¢)"
            else:
                style_tag = "sharp_onset"
                target_degree = None
                hint = f"原唱起音偏高 (+{cents_offset}¢)"

        out[idx] = replace(
            cur,
            cents_offset=cents_offset,
            style_tag=style_tag,
            target_degree=target_degree,
            hint=hint,
        )

    return out


def notes_to_jianpu(
    notes: Sequence[NoteEvent],
    *,
    key: str = "C Major",
    tempo_bpm: float = 100.0,
    beats_per_bar: int = 4,
    timed_chords: Sequence[Any] | None = None,
    annotate_style: bool = True,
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

    if annotate_style:
        jianpu_notes = annotate_vocal_jianpu_notes(
            jianpu_notes,
            notes,
            timed_chords=timed_chords,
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
    """Return timed JianpuNote items whose midpoint falls in `[start_sec - 0.10, end_sec - 0.10)`.

    Using a symmetric half-open midpoint partition guarantees that across contiguous lyric
    lines every note belongs to at most ONE line (zero boundary duplication) while still
    assigning slightly anticipated pickup notes cleanly to the line they belong to.
    """
    lo = float(start_sec) - _LINE_MIDPOINT_ANTICIPATION_SEC
    hi = float(end_sec) - _LINE_MIDPOINT_ANTICIPATION_SEC
    return [note for note in notes if lo <= 0.5 * (note.start_sec + note.end_sec) < hi]


def format_line_jianpu(
    notes: Sequence[JianpuNote],
    start_sec: float,
    end_sec: float,
) -> str | None:
    """Return space-joined Jianpu tokens belonging to `[start_sec, end_sec)`."""
    matched = filter_line_jianpu_notes(notes, start_sec, end_sec)
    if not matched:
        return None
    return " ".join(note.text_token for note in matched)
