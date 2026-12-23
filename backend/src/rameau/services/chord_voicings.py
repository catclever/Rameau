"""Tri-instrument chord voicing solver (Guitar, Ukulele, Piano) and pure-SVG renderers.

Pure Python standard library implementation (zero external dependencies).
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from rameau.services.music_theory import (
    FLAT_PITCH_NAMES,
    SHARP_PITCH_NAMES,
    normalize_chord_label,
)

VoicingInstrument = Literal["guitar", "ukulele", "piano", "all"]

GUITAR_TUNING: tuple[str, ...] = ("E2", "A2", "D3", "G3", "B3", "E4")
GUITAR_OPEN_MIDI: tuple[int, ...] = (40, 45, 50, 55, 59, 64)

UKULELE_TUNING: tuple[str, ...] = ("G4", "C4", "E4", "A4")
UKULELE_OPEN_MIDI: tuple[int, ...] = (67, 60, 64, 69)

_BURGUNDY = "#722F37"
_ROOT_TEAL = "#2F6E62"
_INK = "#231F20"
_MUTED = "#6E635E"
_GRID = "#C9BEB4"

_CHORD_ROOT_RE = re.compile(r"^([A-Ga-g])([#b]?)(.*)$")

_NOTE_TO_PC: dict[str, int] = {
    "C": 0,
    "B#": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "Fb": 4,
    "F": 5,
    "E#": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
    "Cb": 11,
}

# Exact chord intervals (semitones above root) matching music_theory.py.
_CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7),
    "m": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "m(maj7)": (0, 3, 7, 11),
    "dim": (0, 3, 6),
    "dim7": (0, 3, 6, 9),
    "m7b5": (0, 3, 6, 10),
    "aug": (0, 4, 8),
    "aug7": (0, 4, 8, 10),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "9": (0, 4, 7, 10, 2),
    "maj9": (0, 4, 7, 11, 2),
    "m9": (0, 3, 7, 10, 2),
    "add9": (0, 4, 7, 2),
    "5": (0, 7),
}


@dataclass(frozen=True, slots=True)
class FretboardVoicing:
    """Fretboard voicing representation for Guitar (6 strings) or Ukulele (4 strings)."""

    instrument: Literal["guitar", "ukulele"]
    chord: str
    tuning: tuple[str, ...]
    frets: tuple[int | None, ...]
    fingers: tuple[int | None, ...]
    base_fret: int
    barre: tuple[int, int, int] | None
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PianoVoicing:
    """Two-octave piano voicing representation with sorted MIDI notes and root pitch."""

    instrument: Literal["piano"]
    chord: str
    midi_notes: tuple[int, ...]
    note_names: tuple[str, ...]
    root_midi: int


@dataclass(frozen=True, slots=True)
class _ParsedChord:
    display: str
    root: str
    root_pc: int
    quality: str
    bass: str | None
    bass_pc: int | None
    prefer_flats: bool


@dataclass(frozen=True, slots=True)
class _OpenShape:
    frets: tuple[int | None, ...]
    fingers: tuple[int | None, ...]
    barre: tuple[int, int, int] | None = None


@dataclass(frozen=True, slots=True)
class _MovableTemplate:
    offsets: tuple[int | None, ...]
    fingers: tuple[int | None, ...]
    barre: tuple[int, int, int] | None = None


def _prefer_flats_for_chord(root: str, quality: str, bass: str | None) -> bool:
    if "b" in root or (bass is not None and "b" in bass):
        return True
    if "#" in root or (bass is not None and "#" in bass):
        return False
    if root == "F":
        return True
    q_lower = quality.lower()
    is_minor_or_dim = (
        (q_lower.startswith("m") and not q_lower.startswith("maj"))
        or "dim" in q_lower
        or "b5" in q_lower
    )
    if root == "C" and (is_minor_or_dim or quality in {"7", "9", "aug7"}):
        return True
    return root in {"G", "D"} and is_minor_or_dim


def _parse_chord(chord: str) -> _ParsedChord | None:
    normalized = normalize_chord_label(chord)
    if normalized == "N":
        return None

    if "/" in normalized:
        main_part, bass_part = normalized.split("/", 1)
    else:
        main_part, bass_part = normalized, None

    match = _CHORD_ROOT_RE.match(main_part)
    if not match:
        return None

    letter, accidental, quality = match.groups()
    root = f"{letter.upper()}{accidental}"
    root_pc = _NOTE_TO_PC.get(root)
    if root_pc is None:
        return None

    bass_pc: int | None = None
    clean_bass: str | None = None
    if bass_part is not None:
        bass_pc = _NOTE_TO_PC.get(bass_part)
        if bass_pc is not None:
            clean_bass = bass_part

    prefer_flats = _prefer_flats_for_chord(root, quality, clean_bass)
    return _ParsedChord(
        display=normalized,
        root=root,
        root_pc=root_pc,
        quality=quality,
        bass=clean_bass,
        bass_pc=bass_pc,
        prefer_flats=prefer_flats,
    )


def _midi_to_note_name(midi: int, *, prefer_flats: bool) -> str:
    names = FLAT_PITCH_NAMES if prefer_flats else SHARP_PITCH_NAMES
    octave = (midi // 12) - 1
    return f"{names[midi % 12]}{octave}"


def _compute_base_fret(frets: Sequence[int | None]) -> int:
    positive = [f for f in frets if f is not None and f > 0]
    if not positive:
        return 1
    if max(positive) <= 4:
        return 1
    return min(positive)


def _build_fretboard_voicing(
    *,
    instrument: Literal["guitar", "ukulele"],
    display_chord: str,
    frets: tuple[int | None, ...],
    fingers: tuple[int | None, ...],
    barre: tuple[int, int, int] | None,
    prefer_flats: bool,
) -> FretboardVoicing:
    tuning = GUITAR_TUNING if instrument == "guitar" else UKULELE_TUNING
    open_midi = GUITAR_OPEN_MIDI if instrument == "guitar" else UKULELE_OPEN_MIDI
    base_fret = _compute_base_fret(frets)
    notes = tuple(
        _midi_to_note_name(open_m + fret, prefer_flats=prefer_flats)
        for open_m, fret in zip(open_midi, frets, strict=True)
        if fret is not None
    )
    cleaned_fingers = tuple(
        None if (fret is None or fret == 0) else finger
        for fret, finger in zip(frets, fingers, strict=True)
    )
    return FretboardVoicing(
        instrument=instrument,
        chord=display_chord,
        tuning=tuning,
        frets=frets,
        fingers=cleaned_fingers,
        base_fret=base_fret,
        barre=barre,
        notes=notes,
    )


def _fallback_voicing_quality(quality: str) -> str:
    if quality in _CHORD_INTERVALS:
        return quality
    q_lower = quality.lower()
    if "7sus" in q_lower or "9sus" in q_lower or q_lower == "sus":
        return "sus4"
    if "sus2" in q_lower:
        return "sus2"
    if "sus4" in q_lower:
        return "sus4"
    if "m7b5" in q_lower or "hdim" in q_lower:
        return "m7b5"
    if "dim7" in q_lower:
        return "dim7"
    if "dim" in q_lower:
        return "dim"
    if "aug7" in q_lower:
        return "aug7"
    if "aug" in q_lower:
        return "aug"
    if "add9" in q_lower:
        return "add9"
    if q_lower.startswith("m") and not q_lower.startswith("maj"):
        if "maj7" in q_lower:
            return "m(maj7)"
        if "9" in q_lower:
            return "m9"
        if "7" in q_lower or "11" in q_lower or "13" in q_lower:
            return "m7"
        if "6" in q_lower:
            return "m6"
        return "m"
    if "maj9" in q_lower:
        return "maj9"
    if "maj7" in q_lower or "maj11" in q_lower or "maj13" in q_lower:
        return "maj7"
    if "9" in q_lower or "11" in q_lower or "13" in q_lower:
        return "9"
    if "7" in q_lower:
        return "7"
    if "6" in q_lower:
        return "6"
    if q_lower == "5":
        return "5"
    return ""


def _chord_intervals(quality: str) -> tuple[int, ...]:
    if quality in _CHORD_INTERVALS:
        return _CHORD_INTERVALS[quality]
    mapped = _fallback_voicing_quality(quality)
    return _CHORD_INTERVALS[mapped]


# ---------------------------------------------------------------------------
# Guitar Voicings: Curated Open + Open Slash + Movable CAGED (E & A shapes)
# Key format: (root_pc, quality, bass_pc)
# ---------------------------------------------------------------------------

_GUITAR_OPEN_VOICINGS: dict[tuple[int, str, int | None], _OpenShape] = {
    # C family (pc=0)
    (0, "", None): _OpenShape((None, 3, 2, 0, 1, 0), (None, 3, 2, None, 1, None)),
    (0, "maj7", None): _OpenShape((None, 3, 2, 0, 0, 0), (None, 3, 2, None, None, None)),
    (0, "7", None): _OpenShape((None, 3, 2, 3, 1, 0), (None, 3, 2, 4, 1, None)),
    (0, "add9", None): _OpenShape((None, 3, 2, 0, 3, 0), (None, 2, 1, None, 3, None)),
    (0, "6", None): _OpenShape((None, 3, 2, 2, 1, 0), (None, 3, 2, 4, 1, None)),
    # A family (pc=9)
    (9, "", None): _OpenShape((None, 0, 2, 2, 2, 0), (None, None, 1, 2, 3, None)),
    (9, "m", None): _OpenShape((None, 0, 2, 2, 1, 0), (None, None, 2, 3, 1, None)),
    (9, "7", None): _OpenShape((None, 0, 2, 0, 2, 0), (None, None, 2, None, 3, None)),
    (9, "m7", None): _OpenShape((None, 0, 2, 0, 1, 0), (None, None, 2, None, 1, None)),
    (9, "maj7", None): _OpenShape((None, 0, 2, 1, 2, 0), (None, None, 2, 1, 3, None)),
    (9, "sus2", None): _OpenShape((None, 0, 2, 2, 0, 0), (None, None, 2, 3, None, None)),
    (9, "sus4", None): _OpenShape((None, 0, 2, 2, 3, 0), (None, None, 1, 2, 3, None)),
    (9, "6", None): _OpenShape((None, 0, 2, 2, 2, 2), (None, None, 1, 1, 1, 1), (2, 2, 5)),
    # G family (pc=7)
    (7, "", None): _OpenShape((3, 2, 0, 0, 0, 3), (2, 1, None, None, None, 3)),
    (7, "7", None): _OpenShape((3, 2, 0, 0, 0, 1), (3, 2, None, None, None, 1)),
    (7, "maj7", None): _OpenShape((3, 2, 0, 0, 0, 2), (3, 1, None, None, None, 2)),
    (7, "6", None): _OpenShape((3, 2, 0, 0, 0, 0), (2, 1, None, None, None, None)),
    (7, "sus4", None): _OpenShape((3, None, 0, 0, 1, 3), (2, None, None, None, 1, 3)),
    # E family (pc=4)
    (4, "", None): _OpenShape((0, 2, 2, 1, 0, 0), (None, 2, 3, 1, None, None)),
    (4, "m", None): _OpenShape((0, 2, 2, 0, 0, 0), (None, 2, 3, None, None, None)),
    (4, "7", None): _OpenShape((0, 2, 0, 1, 0, 0), (None, 2, None, 1, None, None)),
    (4, "m7", None): _OpenShape((0, 2, 0, 0, 0, 0), (None, 2, None, None, None, None)),
    (4, "maj7", None): _OpenShape((0, 2, 1, 1, 0, 0), (None, 3, 1, 2, None, None)),
    (4, "sus4", None): _OpenShape((0, 2, 2, 2, 0, 0), (None, 1, 2, 3, None, None)),
    (4, "6", None): _OpenShape((0, 2, 2, 1, 2, 0), (None, 2, 3, 1, 4, None)),
    # D family (pc=2)
    (2, "", None): _OpenShape((None, None, 0, 2, 3, 2), (None, None, None, 1, 3, 2)),
    (2, "m", None): _OpenShape((None, None, 0, 2, 3, 1), (None, None, None, 2, 3, 1)),
    (2, "7", None): _OpenShape((None, None, 0, 2, 1, 2), (None, None, None, 2, 1, 3)),
    (2, "m7", None): _OpenShape((None, None, 0, 2, 1, 1), (None, None, None, 2, 1, 1), (1, 4, 5)),
    (2, "maj7", None): _OpenShape((None, None, 0, 2, 2, 2), (None, None, None, 1, 1, 1), (2, 3, 5)),
    (2, "sus2", None): _OpenShape((None, None, 0, 2, 3, 0), (None, None, None, 1, 3, None)),
    (2, "sus4", None): _OpenShape((None, None, 0, 2, 3, 3), (None, None, None, 1, 2, 3)),
    (2, "6", None): _OpenShape((None, None, 0, 2, 0, 2), (None, None, None, 1, None, 2)),
    (2, "m6", None): _OpenShape((None, None, 0, 2, 0, 1), (None, None, None, 2, None, 1)),
    # F & B open exceptions
    (5, "maj7", None): _OpenShape((None, None, 3, 2, 1, 0), (None, None, 3, 2, 1, None)),
    (11, "7", None): _OpenShape((None, 2, 1, 2, 0, 2), (None, 2, 1, 3, None, 4)),
    # Curated open slash voicings
    (0, "", 7): _OpenShape((3, 3, 2, 0, 1, 0), (3, 4, 2, None, 1, None)),  # C/G
    (0, "", 4): _OpenShape((0, 3, 2, 0, 1, 0), (None, 3, 2, None, 1, None)),  # C/E
    (7, "", 11): _OpenShape((None, 2, 0, 0, 0, 3), (None, 1, None, None, None, 3)),  # G/B
    (7, "", 6): _OpenShape((2, None, 0, 0, 0, 3), (1, None, None, None, None, 3)),  # G/F#
    (2, "", 6): _OpenShape((2, None, 0, 2, 3, 2), (1, None, None, 2, 4, 3)),  # D/F#
    (5, "", 0): _OpenShape((None, 3, 3, 2, 1, 1), (None, 3, 4, 2, 1, 1), (1, 4, 5)),  # F/C
    (9, "m", 7): _OpenShape((3, None, 2, 2, 1, 0), (3, None, 2, 4, 1, None)),  # Am/G
    (4, "m", 11): _OpenShape((None, 2, 2, 0, 0, 0), (None, 2, 3, None, None, None)),  # Em/B
    (7, "7", 11): _OpenShape((None, 2, 0, 0, 0, 1), (None, 2, None, None, None, 1)),  # G7/B
}

# E-shape movable templates (root on string 0, open E pc=4).
_GUITAR_E_TEMPLATES: dict[str, _MovableTemplate] = {
    "": _MovableTemplate((0, 2, 2, 1, 0, 0), (1, 3, 4, 2, 1, 1), (0, 0, 5)),
    "m": _MovableTemplate((0, 2, 2, 0, 0, 0), (1, 3, 4, 1, 1, 1), (0, 0, 5)),
    "7": _MovableTemplate((0, 2, 0, 1, 0, 0), (1, 3, 1, 2, 1, 1), (0, 0, 5)),
    "maj7": _MovableTemplate((0, None, 1, 1, 0, None), (1, None, 3, 4, 2, None)),
    "m7": _MovableTemplate((0, 2, 0, 0, 0, 0), (1, 3, 1, 1, 1, 1), (0, 0, 5)),
    "m(maj7)": _MovableTemplate((0, None, 1, 0, 0, None), (1, None, 4, 2, 3, None)),
    "6": _MovableTemplate((0, 2, None, 1, 2, None), (1, 3, None, 2, 4, None)),
    "m6": _MovableTemplate((0, 2, None, 0, 2, None), (1, 3, None, 2, 4, None)),
    "sus2": _MovableTemplate((0, 2, 2, None, 0, 2), (1, 2, 3, None, 1, 4)),
    "sus4": _MovableTemplate((0, 2, 2, 2, 0, 0), (1, 2, 3, 4, 1, 1), (0, 0, 5)),
    "dim": _MovableTemplate((0, 1, 2, 0, None, None), (1, 2, 4, 1, None, None), (0, 0, 3)),
    "dim7": _MovableTemplate((0, 1, None, 0, 2, None), (1, 3, None, 2, 4, None)),
    "m7b5": _MovableTemplate((0, 1, 0, 0, None, None), (1, 2, 1, 1, None, None), (0, 0, 3)),
    "aug": _MovableTemplate((0, None, 2, 1, 1, None), (1, None, 4, 2, 3, None)),
    "aug7": _MovableTemplate((0, None, 0, 1, 1, None), (1, None, 2, 3, 4, None)),
    "add9": _MovableTemplate((0, None, 2, 1, 0, 2), (1, None, 3, 2, 1, 4)),
    "9": _MovableTemplate((0, 2, 0, 1, 0, 2), (1, 3, 1, 2, 1, 4), (0, 0, 4)),
    "maj9": _MovableTemplate((0, None, 1, 1, 0, 2), (1, None, 2, 3, 1, 4)),
    "m9": _MovableTemplate((0, 2, 0, 0, 0, 2), (1, 3, 1, 1, 1, 4), (0, 0, 4)),
    "5": _MovableTemplate((0, 2, 2, None, None, None), (1, 3, 4, None, None, None)),
}

# A-shape movable templates (root on string 1, open A pc=9).
_GUITAR_A_TEMPLATES: dict[str, _MovableTemplate] = {
    "": _MovableTemplate((None, 0, 2, 2, 2, 0), (None, 1, 2, 3, 4, 1), (0, 1, 5)),
    "m": _MovableTemplate((None, 0, 2, 2, 1, 0), (None, 1, 3, 4, 2, 1), (0, 1, 5)),
    "7": _MovableTemplate((None, 0, 2, 0, 2, 0), (None, 1, 3, 1, 4, 1), (0, 1, 5)),
    "maj7": _MovableTemplate((None, 0, 2, 1, 2, 0), (None, 1, 3, 2, 4, 1), (0, 1, 5)),
    "m7": _MovableTemplate((None, 0, 2, 0, 1, 0), (None, 1, 3, 1, 2, 1), (0, 1, 5)),
    "m(maj7)": _MovableTemplate((None, 0, 2, 1, 1, 0), (None, 1, 4, 2, 3, 1), (0, 1, 5)),
    "6": _MovableTemplate((None, 0, 2, 2, 2, 2), (None, 1, 3, 3, 3, 3), (2, 2, 5)),
    "m6": _MovableTemplate((None, 0, 2, None, 1, 2), (None, 1, 3, None, 2, 4)),
    "sus2": _MovableTemplate((None, 0, 2, 2, 0, 0), (None, 1, 3, 4, 1, 1), (0, 1, 5)),
    "sus4": _MovableTemplate((None, 0, 2, 2, 3, 0), (None, 1, 2, 3, 4, 1), (0, 1, 5)),
    "dim": _MovableTemplate((None, 0, 1, 2, 1, None), (None, 1, 2, 4, 3, None)),
    "dim7": _MovableTemplate((None, 0, 1, None, 1, 2), (None, 1, 2, None, 3, 4)),
    "m7b5": _MovableTemplate((None, 0, 1, 0, 1, None), (None, 1, 3, 2, 4, None)),
    "aug": _MovableTemplate((None, 0, 3, 2, 2, None), (None, 1, 4, 2, 3, None)),
    "aug7": _MovableTemplate((None, 0, None, 0, 2, 1), (None, 1, None, 1, 3, 2)),
    "add9": _MovableTemplate((None, 0, -1, None, 0, 0), (None, 2, 1, None, 3, 4)),
    "9": _MovableTemplate((None, 0, -1, 0, 0, 0), (None, 2, 1, 3, 3, 3), (0, 3, 5)),
    "maj9": _MovableTemplate((None, 0, -1, 1, 0, None), (None, 2, 1, 4, 3, None)),
    "5": _MovableTemplate((None, 0, 2, 2, None, None), (None, 1, 3, 4, None, None)),
}


def _instantiate_template(
    template: _MovableTemplate,
    root_fret: int,
) -> tuple[tuple[int | None, ...], tuple[int | None, ...], tuple[int, int, int] | None] | None:
    abs_frets: list[int | None] = []
    for offset in template.offsets:
        if offset is None:
            abs_frets.append(None)
        else:
            fret = root_fret + offset
            if fret < 0:
                return None
            abs_frets.append(fret)

    barre: tuple[int, int, int] | None = None
    if template.barre is not None:
        b_off, b_from, b_to = template.barre
        b_fret = root_fret + b_off
        if b_fret > 0:
            barre = (b_fret, b_from, b_to)

    return tuple(abs_frets), template.fingers, barre


def get_guitar_voicing(chord: str) -> FretboardVoicing | None:
    """Resolve a playable 6-string guitar voicing (open, slash, or CAGED movable)."""
    parsed = _parse_chord(chord)
    if parsed is None:
        return None

    # 1. Exact open slash voicing lookup.
    if parsed.bass_pc is not None and parsed.bass_pc != parsed.root_pc:
        open_slash = _GUITAR_OPEN_VOICINGS.get((parsed.root_pc, parsed.quality, parsed.bass_pc))
        if open_slash is not None:
            return _build_fretboard_voicing(
                instrument="guitar",
                display_chord=parsed.display,
                frets=open_slash.frets,
                fingers=open_slash.fingers,
                barre=open_slash.barre,
                prefer_flats=parsed.prefer_flats,
            )

    # 2. Exact open base chord lookup (also graceful fallback for uncurated slash chords).
    open_base = _GUITAR_OPEN_VOICINGS.get((parsed.root_pc, parsed.quality, None))
    if open_base is not None:
        return _build_fretboard_voicing(
            instrument="guitar",
            display_chord=parsed.display,
            frets=open_base.frets,
            fingers=open_base.fingers,
            barre=open_base.barre,
            prefer_flats=parsed.prefer_flats,
        )

    # 3. Movable CAGED E-shape (root on E2, pc=4) vs A-shape (root on A2, pc=9).
    quality = _fallback_voicing_quality(parsed.quality)
    e_fret = (parsed.root_pc - 4) % 12 or 12
    a_fret = (parsed.root_pc - 9) % 12 or 12

    candidates: list[
        tuple[int, tuple[int | None, ...], tuple[int | None, ...], tuple[int, int, int] | None]
    ] = []
    if quality in _GUITAR_E_TEMPLATES:
        inst = _instantiate_template(_GUITAR_E_TEMPLATES[quality], e_fret)
        if inst is not None:
            candidates.append((e_fret, *inst))
    if quality in _GUITAR_A_TEMPLATES:
        inst = _instantiate_template(_GUITAR_A_TEMPLATES[quality], a_fret)
        if inst is not None:
            candidates.append((a_fret, *inst))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    _best_fret, frets, fingers, barre = candidates[0]
    return _build_fretboard_voicing(
        instrument="guitar",
        display_chord=parsed.display,
        frets=frets,
        fingers=fingers,
        barre=barre,
        prefer_flats=parsed.prefer_flats,
    )


# ---------------------------------------------------------------------------
# Ukulele Voicings: Curated Open + Movable Closed-Shape Templates (G4-C4-E4-A4)
# ---------------------------------------------------------------------------

_UKULELE_OPEN_VOICINGS: dict[tuple[int, str], _OpenShape] = {
    # C family (pc=0)
    (0, ""): _OpenShape((0, 0, 0, 3), (None, None, None, 3)),
    (0, "maj7"): _OpenShape((0, 0, 0, 2), (None, None, None, 2)),
    (0, "7"): _OpenShape((0, 0, 0, 1), (None, None, None, 1)),
    (0, "6"): _OpenShape((0, 0, 0, 0), (None, None, None, None)),
    # A family (pc=9)
    (9, "m"): _OpenShape((2, 0, 0, 0), (2, None, None, None)),
    (9, "m7"): _OpenShape((0, 0, 0, 0), (None, None, None, None)),
    (9, ""): _OpenShape((2, 1, 0, 0), (2, 1, None, None)),
    (9, "7"): _OpenShape((0, 1, 0, 0), (None, 1, None, None)),
    (9, "maj7"): _OpenShape((1, 1, 0, 0), (1, 2, None, None)),
    (9, "sus4"): _OpenShape((2, 2, 0, 0), (1, 2, None, None)),
    # F family (pc=5)
    (5, ""): _OpenShape((2, 0, 1, 0), (2, None, 1, None)),
    (5, "maj7"): _OpenShape((2, 4, 1, 3), (2, 4, 1, 3)),
    (5, "m"): _OpenShape((1, 0, 1, 3), (1, None, 2, 4)),
    # G family (pc=7)
    (7, ""): _OpenShape((0, 2, 3, 2), (None, 1, 3, 2)),
    (7, "7"): _OpenShape((0, 2, 1, 2), (None, 2, 1, 3)),
    (7, "m"): _OpenShape((0, 2, 3, 1), (None, 2, 3, 1)),
    (7, "6"): _OpenShape((0, 2, 0, 2), (None, 1, None, 2)),
    (7, "maj7"): _OpenShape((0, 2, 2, 2), (None, 1, 1, 1), (2, 1, 3)),
    (7, "sus4"): _OpenShape((0, 2, 3, 3), (None, 1, 2, 3)),
    # D family (pc=2)
    (2, ""): _OpenShape((2, 2, 2, 0), (1, 2, 3, None)),
    (2, "m"): _OpenShape((2, 2, 1, 0), (2, 3, 1, None)),
    (2, "m7"): _OpenShape((2, 2, 1, 3), (2, 3, 1, 4)),
    (2, "7"): _OpenShape((2, 2, 2, 3), (1, 1, 1, 2), (2, 0, 2)),
    (2, "6"): _OpenShape((2, 2, 2, 2), (1, 1, 1, 1), (2, 0, 3)),
    # E family (pc=4)
    (4, "m"): _OpenShape((0, 4, 3, 2), (None, 3, 2, 1)),
    (4, "m7"): _OpenShape((0, 2, 0, 2), (None, 1, None, 2)),
    (4, "7"): _OpenShape((1, 2, 0, 2), (1, 2, None, 3)),
    # Bb, Eb, B7
    (10, ""): _OpenShape((3, 2, 1, 1), (3, 2, 1, 1), (1, 2, 3)),
    (3, ""): _OpenShape((0, 3, 3, 1), (None, 2, 3, 1)),
    (11, "7"): _OpenShape((2, 3, 2, 2), (1, 2, 1, 1), (2, 0, 3)),
}

# Movable closed-shape families on ukulele (pc_ref, _MovableTemplate):
# - A-family (pc_ref=9): open A4 on string 3
# - F-family (pc_ref=5): F4 at fret 1 on string 2
# - C-family (pc_ref=0): open C4 on string 1
_UKULELE_MOVABLE_FAMILIES: dict[str, tuple[tuple[int, _MovableTemplate], ...]] = {
    "": (
        (9, _MovableTemplate((2, 1, 0, 0), (3, 2, 1, 1), (0, 2, 3))),
        (5, _MovableTemplate((2, 0, 1, 0), (3, 1, 2, 1), (0, 1, 3))),
        (0, _MovableTemplate((0, 0, 0, 3), (1, 1, 1, 4), (0, 0, 2))),
    ),
    "m": (
        (9, _MovableTemplate((2, 0, 0, 0), (3, 1, 1, 1), (0, 1, 3))),
        (5, _MovableTemplate((1, 0, 1, 3), (2, 1, 3, 4))),
    ),
    "7": (
        (9, _MovableTemplate((0, 1, 0, 0), (1, 2, 1, 1), (0, 0, 3))),
        (0, _MovableTemplate((0, 0, 0, 1), (1, 1, 1, 2), (0, 0, 2))),
        (5, _MovableTemplate((2, 3, 1, 0), (3, 4, 2, 1))),
    ),
    "maj7": (
        (9, _MovableTemplate((1, 1, 0, 0), (2, 3, 1, 1), (0, 2, 3))),
        (0, _MovableTemplate((0, 0, 0, 2), (1, 1, 1, 3), (0, 0, 2))),
    ),
    "m7": (
        (9, _MovableTemplate((0, 0, 0, 0), (1, 1, 1, 1), (0, 0, 3))),
        (5, _MovableTemplate((1, 3, 1, 3), (1, 3, 1, 4), (1, 0, 2))),
    ),
    "m(maj7)": (
        (9, _MovableTemplate((1, 0, 0, 0), (2, 1, 1, 1), (0, 1, 3))),
    ),
    "6": (
        (0, _MovableTemplate((0, 0, 0, 0), (1, 1, 1, 1), (0, 0, 3))),
        (9, _MovableTemplate((2, 1, 2, 0), (3, 2, 4, 1))),
    ),
    "m6": (
        (5, _MovableTemplate((1, 2, 1, 3), (1, 2, 1, 4), (1, 0, 2))),
        (9, _MovableTemplate((2, 0, 2, 0), (3, 1, 4, 1))),
    ),
    "sus2": (
        (5, _MovableTemplate((0, 0, 1, 3), (1, 1, 2, 4), (0, 0, 1))),
        (0, _MovableTemplate((0, 2, 3, 3), (1, 2, 3, 4))),
    ),
    "sus4": (
        (9, _MovableTemplate((2, 2, 0, 0), (2, 3, 1, 1), (0, 2, 3))),
        (5, _MovableTemplate((3, 0, 1, 1), (4, 1, 2, 3))),
    ),
    "dim": (
        (9, _MovableTemplate((2, 0, -1, 0), (4, 2, 1, 3))),
        (5, _MovableTemplate((1, -1, 1, 2), (2, 1, 3, 4))),
    ),
    "m7b5": (
        (9, _MovableTemplate((0, 0, -1, 0), (2, 3, 1, 4))),
        (5, _MovableTemplate((1, 3, 1, 2), (1, 4, 1, 2), (1, 0, 2))),
    ),
    "aug7": (
        (9, _MovableTemplate((0, 1, 1, 0), (1, 2, 3, 1), (0, 0, 3))),
    ),
    "add9": (
        (5, _MovableTemplate((0, 0, 1, 0), (1, 1, 2, 1), (0, 0, 3))),
        (9, _MovableTemplate((2, 1, 0, 2), (2, 1, 1, 3))),
    ),
    "9": (
        (5, _MovableTemplate((0, 3, 1, 0), (1, 4, 2, 1), (0, 0, 3))),
        (0, _MovableTemplate((3, 2, 0, 3), (3, 2, 1, 4))),
    ),
    "maj9": (
        (5, _MovableTemplate((0, 4, 1, 0), (1, 4, 2, 1), (0, 0, 3))),
        (0, _MovableTemplate((0, 0, 0, 2), (1, 1, 1, 3), (0, 0, 2))),
    ),
    "m9": (
        (5, _MovableTemplate((0, 3, 1, -1), (2, 4, 3, 1))),
        (9, _MovableTemplate((0, 0, 0, 0), (1, 1, 1, 1), (0, 0, 3))),
    ),
    "5": (
        (0, _MovableTemplate((0, 0, 3, 3), (1, 1, 3, 4), (0, 0, 1))),
        (9, _MovableTemplate((2, 4, 0, 0), (2, 4, 1, 1), (0, 2, 3))),
    ),
}

_UKULELE_AUG_BY_MOD4: tuple[_OpenShape, ...] = (
    _OpenShape((1, 0, 0, 3), (1, None, None, 4)),  # C, E, Ab
    _OpenShape((2, 1, 1, 0), (3, 1, 2, None)),  # Db, F, A
    _OpenShape((3, 2, 2, 1), (4, 2, 3, 1)),  # D, F#, Bb
    _OpenShape((0, 3, 3, 2), (None, 2, 3, 1)),  # Eb, G, B
)


def get_ukulele_voicing(chord: str) -> FretboardVoicing | None:
    """Resolve a playable 4-string standard G4-C4-E4-A4 ukulele voicing."""
    parsed = _parse_chord(chord)
    if parsed is None:
        return None

    open_shape = _UKULELE_OPEN_VOICINGS.get((parsed.root_pc, parsed.quality))
    if open_shape is not None:
        return _build_fretboard_voicing(
            instrument="ukulele",
            display_chord=parsed.display,
            frets=open_shape.frets,
            fingers=open_shape.fingers,
            barre=open_shape.barre,
            prefer_flats=parsed.prefer_flats,
        )

    quality = _fallback_voicing_quality(parsed.quality)

    # Symmetric diminished 7th chords sit cleanly in frets 0..3.
    if quality == "dim7":
        r = (parsed.root_pc - 1) % 3
        frets: tuple[int | None, ...] = (r, r + 1, r, r + 1)
        fingers: tuple[int | None, ...] = (
            (None, 1, None, 2) if r == 0 else (1, 3, 2, 4)
        )
        return _build_fretboard_voicing(
            instrument="ukulele",
            display_chord=parsed.display,
            frets=frets,
            fingers=fingers,
            barre=None,
            prefer_flats=parsed.prefer_flats,
        )

    # Symmetric augmented triads sit cleanly in frets 0..3.
    if quality == "aug":
        aug_shape = _UKULELE_AUG_BY_MOD4[parsed.root_pc % 4]
        return _build_fretboard_voicing(
            instrument="ukulele",
            display_chord=parsed.display,
            frets=aug_shape.frets,
            fingers=aug_shape.fingers,
            barre=aug_shape.barre,
            prefer_flats=parsed.prefer_flats,
        )

    families = _UKULELE_MOVABLE_FAMILIES.get(quality)
    if not families:
        return None

    best: tuple[
        tuple[int, int],
        tuple[int | None, ...],
        tuple[int | None, ...],
        tuple[int, int, int] | None,
    ] | None = None

    for pc_ref, template in families:
        shift = (parsed.root_pc - pc_ref) % 12
        for candidate_shift in (shift, shift + 12) if shift == 0 else (shift,):
            inst = _instantiate_template(template, candidate_shift)
            if inst is None:
                continue
            cand_frets, cand_fingers, cand_barre = inst
            pos = [f for f in cand_frets if f is not None and f > 0]
            max_f = max(pos) if pos else 0
            min_f = min(pos) if pos else 0
            rank = (max_f, min_f)
            if best is None or rank < best[0]:
                best = (rank, cand_frets, cand_fingers, cand_barre)

    if best is None:
        return None

    _rank, res_frets, res_fingers, res_barre = best
    return _build_fretboard_voicing(
        instrument="ukulele",
        display_chord=parsed.display,
        frets=res_frets,
        fingers=res_fingers,
        barre=res_barre,
        prefer_flats=parsed.prefer_flats,
    )


# ---------------------------------------------------------------------------
# Piano Voicings: 2-Octave Close-Position + Voice Leading
# ---------------------------------------------------------------------------


def _generate_piano_candidates(
    root_pc: int,
    chord_pcs: tuple[int, ...],
    bass_pc: int | None,
) -> list[tuple[int, ...]]:
    candidates: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    def _add(notes: Sequence[int]) -> None:
        ordered = tuple(sorted(set(notes)))
        if ordered not in seen:
            seen.add(ordered)
            candidates.append(ordered)

    if bass_pc is not None and bass_pc != root_pc:
        upper_pcs = tuple(pc for pc in chord_pcs if pc != bass_pc)
        if not upper_pcs:
            upper_pcs = chord_pcs

        # First prefer 2-octave window C4..B5 (60..83), then allow C3..B4 (48..71).
        for win_low, win_high in ((60, 83), (48, 71)):
            bass_midi = win_low + bass_pc
            if bass_midi < win_low or bass_midi > win_high:
                continue
            for start in range(bass_midi + 1, win_high + 1):
                if start % 12 not in upper_pcs:
                    continue
                voicing = [bass_midi]
                for pc in upper_pcs:
                    voicing.append(start + ((pc - start) % 12))
                if max(voicing) <= win_high:
                    _add(voicing)
            if candidates:
                break
        return candidates

    # Standard non-slash close-position voicings within C4..B5 (60..83).
    win_low, win_high = 60, 83
    for start in range(win_low, win_high + 1):
        if start % 12 not in chord_pcs:
            continue
        voicing = [start + ((pc - start) % 12) for pc in chord_pcs]
        if max(voicing) <= win_high:
            _add(voicing)

    # For 9th / add9 chords, also allow open-9th root-position voicings within 60..83.
    ninth_pc = (root_pc + 2) % 12
    if len(chord_pcs) >= 4 and ninth_pc in chord_pcs:
        base_pcs = tuple(pc for pc in chord_pcs if pc != ninth_pc)
        for root_midi in (60 + root_pc, 72 + root_pc):
            voicing = [root_midi + ((pc - root_midi) % 12) for pc in base_pcs]
            voicing.append(root_midi + 14)
            if min(voicing) >= win_low and max(voicing) <= win_high:
                _add(voicing)

    return candidates


def _voice_leading_cost(
    candidate: tuple[int, ...],
    prev_midi: Sequence[int],
) -> float:
    d_cand = sum(min(abs(n - p) for p in prev_midi) for n in candidate) / len(candidate)
    d_prev = sum(min(abs(p - n) for n in candidate) for p in prev_midi) / len(prev_midi)
    cand_mean = sum(candidate) / len(candidate)
    prev_mean = sum(prev_midi) / len(prev_midi)
    return 0.5 * (d_cand + d_prev) + 0.25 * abs(cand_mean - prev_mean)


def get_piano_voicing(
    chord: str,
    *,
    prev_midi: Sequence[int] | None = None,
    center_midi: int = 67,
) -> PianoVoicing | None:
    """Resolve a 2-octave close-position piano voicing with optional Voice Leading."""
    parsed = _parse_chord(chord)
    if parsed is None:
        return None

    intervals = _chord_intervals(parsed.quality)
    chord_pcs: list[int] = []
    for offset in intervals:
        pc = (parsed.root_pc + offset) % 12
        if pc not in chord_pcs:
            chord_pcs.append(pc)

    candidates = _generate_piano_candidates(
        parsed.root_pc,
        tuple(chord_pcs),
        parsed.bass_pc,
    )
    if not candidates:
        return None

    prev_clean = [int(n) for n in prev_midi] if prev_midi else []
    if prev_clean:
        chosen = min(
            candidates,
            key=lambda cand: (
                round(_voice_leading_cost(cand, prev_clean), 6),
                abs((sum(cand) / len(cand)) - center_midi),
                cand[0],
            ),
        )
    else:
        chosen = min(
            candidates,
            key=lambda cand: (
                round(abs((sum(cand) / len(cand)) - center_midi), 6),
                0 if cand[0] % 12 == parsed.root_pc else 1,
                cand[0],
            ),
        )

    note_names = tuple(
        _midi_to_note_name(m, prefer_flats=parsed.prefer_flats) for m in chosen
    )
    root_midi = next((m for m in chosen if m % 12 == parsed.root_pc), chosen[0])
    return PianoVoicing(
        instrument="piano",
        chord=parsed.display,
        midi_notes=chosen,
        note_names=note_names,
        root_midi=root_midi,
    )


# ---------------------------------------------------------------------------
# Pure SVG Renderers (Guitar/Ukulele Fretboard + 2-Octave Piano Keyboard)
# ---------------------------------------------------------------------------


def render_fretboard_svg(voicing: FretboardVoicing) -> str:
    """Render a crisp, self-contained SVG chord diagram for guitar or ukulele."""
    num_strings = len(voicing.tuning)
    is_guitar = num_strings == 6
    width = 148 if is_guitar else 124
    x0 = 28 if is_guitar else 32
    dx = 18 if is_guitar else 20
    y0 = 46
    dy = 26

    positive_frets = [f for f in voicing.frets if f is not None and f > 0]
    max_rel = max((f - voicing.base_fret + 1 for f in positive_frets), default=4)
    num_frets = max(4, min(5, max_rel))
    height = y0 + (num_frets * dy) + 22

    parsed = _parse_chord(voicing.chord)
    root_pc = parsed.root_pc if parsed is not None else None
    open_midi = GUITAR_OPEN_MIDI if is_guitar else UKULELE_OPEN_MIDI

    x_end = x0 + (num_strings - 1) * dx
    y_end = y0 + num_frets * dy
    title_x = width / 2
    safe_title = html.escape(voicing.chord, quote=True)

    parts: list[str] = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="{safe_title} {voicing.instrument} chord diagram">'),
        f'<rect width="{width}" height="{height}" rx="8" fill="#FFFFFF"/>',
        (f'<text x="{title_x:.1f}" y="21" text-anchor="middle" '
        'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif" '
        f'font-size="14" font-weight="700" fill="{_INK}">{safe_title}</text>'),
    ]

    # Fret horizontal lines.
    for fret_idx in range(num_frets + 1):
        y = y0 + fret_idx * dy
        if fret_idx == 0 and voicing.base_fret == 1:
            parts.append(
                f'<line x1="{x0 - 1}" y1="{y}" x2="{x_end + 1}" y2="{y}" '
                f'stroke="{_INK}" stroke-width="4.2" stroke-linecap="square"/>'
            )
        else:
            parts.append(
                f'<line x1="{x0}" y1="{y}" x2="{x_end}" y2="{y}" '
                f'stroke="{_GRID}" stroke-width="1.3"/>'
            )

    # Base fret label when shifted above the nut.
    if voicing.base_fret > 1:
        parts.append(
            f'<text x="{x0 - 6}" y="{y0 + dy * 0.65:.1f}" text-anchor="end" '
            'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" '
            f'font-size="10.5" font-weight="700" fill="{_MUTED}">'
            f"{voicing.base_fret}fr</text>"
        )

    # Vertical string lines (slightly thicker for bass strings on guitar).
    for s_idx in range(num_strings):
        x = x0 + s_idx * dx
        sw = 1.6 - (s_idx * 0.12) if is_guitar else 1.3
        parts.append(
            f'<line x1="{x}" y1="{y0}" x2="{x}" y2="{y_end}" '
            f'stroke="#8C7F78" stroke-width="{sw:.2f}"/>'
        )

    # Horizontal barre bar (rendered beneath individual finger dots).
    if voicing.barre is not None:
        b_fret, b_from, b_to = voicing.barre
        rel_b = b_fret - voicing.base_fret + 1
        if 1 <= rel_b <= num_frets:
            bx1 = x0 + b_from * dx - 6
            bx2 = x0 + b_to * dx + 6
            by = y0 + (rel_b - 0.5) * dy - 6.5
            parts.append(
                f'<rect x="{bx1}" y="{by:.1f}" width="{bx2 - bx1}" height="13" '
                f'rx="6.5" fill="{_BURGUNDY}" opacity="0.92"/>'
            )

    # Open/muted markers and fretted finger dots.
    marker_y = y0 - 11
    for s_idx, (fret, finger) in enumerate(zip(voicing.frets, voicing.fingers, strict=True)):
        x = x0 + s_idx * dx
        if fret is None:
            parts.append(
                f'<path d="M{x - 3.5:.1f} {marker_y - 3.5:.1f} '
                f'L{x + 3.5:.1f} {marker_y + 3.5:.1f} '
                f'M{x + 3.5:.1f} {marker_y - 3.5:.1f} '
                f'L{x - 3.5:.1f} {marker_y + 3.5:.1f}" '
                f'stroke="{_MUTED}" stroke-width="1.5" stroke-linecap="round"/>'
            )
            continue

        note_pc = (open_midi[s_idx] + fret) % 12
        is_root = root_pc is not None and note_pc == root_pc

        if fret == 0:
            stroke = _ROOT_TEAL if is_root else _MUTED
            parts.append(
                f'<circle cx="{x}" cy="{marker_y}" r="4" fill="none" '
                f'stroke="{stroke}" stroke-width="1.7"/>'
            )
            continue

        rel = fret - voicing.base_fret + 1
        if 1 <= rel <= num_frets:
            cy = y0 + (rel - 0.5) * dy
            fill = _ROOT_TEAL if is_root else _BURGUNDY
            parts.append(f'<circle cx="{x}" cy="{cy:.1f}" r="7.2" fill="{fill}"/>')
            if finger is not None:
                parts.append(
                    f'<text x="{x}" y="{cy + 3.2:.1f}" text-anchor="middle" '
                    'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif" '
                    f'font-size="9.5" font-weight="700" fill="#FFFFFF">{finger}</text>'
                )

    parts.append("</svg>")
    return "".join(parts)


_WHITE_KEY_PCS: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)
_BLACK_KEY_OFFSETS: tuple[tuple[int, float], ...] = (
    (1, 0.68),   # C# / Db
    (3, 1.72),   # D# / Eb
    (6, 3.66),   # F# / Gb
    (8, 4.70),   # G# / Ab
    (10, 5.74),  # A# / Bb
)


def render_piano_svg(voicing: PianoVoicing) -> str:
    """Render a crisp 2-octave piano keyboard SVG highlighting active chord notes."""
    width = 248
    height = 118
    x0 = 10.0
    y0 = 28.0
    white_w = 16.2
    white_h = 78.0
    black_w = 10.0
    black_h = 48.0

    start_midi = 48 if (voicing.midi_notes and min(voicing.midi_notes) < 60) else 60
    active_map = dict(zip(voicing.midi_notes, voicing.note_names, strict=True))
    parsed = _parse_chord(voicing.chord)
    root_pc = parsed.root_pc if parsed is not None else (voicing.root_midi % 12)

    safe_title = html.escape(voicing.chord, quote=True)
    parts: list[str] = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="{safe_title} piano chord diagram">'),
        f'<rect width="{width}" height="{height}" rx="8" fill="#FFFFFF"/>',
        (f'<text x="{width / 2:.1f}" y="19" text-anchor="middle" '
        'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif" '
        f'font-size="13.5" font-weight="700" fill="{_INK}">{safe_title}</text>'),
    ]

    # 1. Draw 14 white keys (2 octaves).
    for octave_idx in range(2):
        oct_base = start_midi + octave_idx * 12
        for w_idx, pc in enumerate(_WHITE_KEY_PCS):
            midi = oct_base + pc
            x = x0 + (octave_idx * 7 + w_idx) * white_w
            is_active = midi in active_map
            is_root = midi == voicing.root_midi or (is_active and midi % 12 == root_pc)
            if is_active:
                fill = _ROOT_TEAL if is_root else _BURGUNDY
            else:
                fill = "#FFFFFF"
            parts.append(
                f'<rect x="{x:.1f}" y="{y0:.1f}" width="{white_w:.1f}" height="{white_h:.1f}" '
                f'rx="2" fill="{fill}" stroke="#C6BBB1" stroke-width="1"/>'
            )
            if is_active:
                label = html.escape(active_map[midi].rstrip("0123456789"), quote=True)
                parts.append(
                    f'<text x="{x + white_w / 2:.1f}" y="{y0 + white_h - 7:.1f}" '
                    'text-anchor="middle" '
                    'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif" '
                    f'font-size="7.5" font-weight="700" fill="#FFFFFF">{label}</text>'
                )
            elif pc == 0:
                c_label = f"C{(midi // 12) - 1}"
                parts.append(
                    f'<text x="{x + white_w / 2:.1f}" y="{y0 + white_h - 6:.1f}" '
                    'text-anchor="middle" '
                    'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" '
                    f'font-size="6.8" fill="#9A8E86">{c_label}</text>'
                )

    # 2. Draw 10 black keys on top.
    for octave_idx in range(2):
        oct_base = start_midi + octave_idx * 12
        for pc, w_offset in _BLACK_KEY_OFFSETS:
            midi = oct_base + pc
            x = x0 + (octave_idx * 7 + w_offset) * white_w
            is_active = midi in active_map
            is_root = midi == voicing.root_midi or (is_active and midi % 12 == root_pc)
            if is_active:
                fill = _ROOT_TEAL if is_root else _BURGUNDY
                stroke = "#FFFFFF"
            else:
                fill = "#2B2526"
                stroke = "#1D191A"
            parts.append(
                f'<rect x="{x:.1f}" y="{y0:.1f}" width="{black_w:.1f}" height="{black_h:.1f}" '
                f'rx="1.8" fill="{fill}" stroke="{stroke}" stroke-width="0.9"/>'
            )
            if is_active:
                label = html.escape(active_map[midi].rstrip("0123456789"), quote=True)
                parts.append(
                    f'<text x="{x + black_w / 2:.1f}" y="{y0 + black_h - 6:.1f}" '
                    'text-anchor="middle" '
                    'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif" '
                    f'font-size="6" font-weight="700" fill="#FFFFFF">{label}</text>'
                )

    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Unified Entry Point
# ---------------------------------------------------------------------------


def _serialize_fretboard(voicing: FretboardVoicing, *, include_svg: bool) -> dict[str, Any]:
    return {
        "instrument": voicing.instrument,
        "chord": voicing.chord,
        "tuning": list(voicing.tuning),
        "frets": list(voicing.frets),
        "fingers": list(voicing.fingers),
        "base_fret": voicing.base_fret,
        "barre": voicing.barre,
        "notes": list(voicing.notes),
        "svg": render_fretboard_svg(voicing) if include_svg else None,
    }


def _serialize_piano(voicing: PianoVoicing, *, include_svg: bool) -> dict[str, Any]:
    return {
        "instrument": voicing.instrument,
        "chord": voicing.chord,
        "midi_notes": list(voicing.midi_notes),
        "note_names": list(voicing.note_names),
        "root_midi": voicing.root_midi,
        "svg": render_piano_svg(voicing) if include_svg else None,
    }


def get_chord_voicings(
    chord: str,
    *,
    instrument: VoicingInstrument = "all",
    include_svg: bool = True,
    prev_piano_midi: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Resolve tri-instrument chord voicings and optional SVGs for a chord label."""
    if instrument not in {"guitar", "ukulele", "piano", "all"}:
        raise ValueError(
            f"Unsupported instrument '{instrument}'. "
            "Expected one of: guitar, ukulele, piano, all."
        )

    parsed = _parse_chord(chord)
    if parsed is None:
        raise ValueError(f"Invalid or unplayable chord label: '{chord}'.")

    guitar_payload: dict[str, Any] | None = None
    ukulele_payload: dict[str, Any] | None = None
    piano_payload: dict[str, Any] | None = None

    if instrument in {"guitar", "all"}:
        g_voicing = get_guitar_voicing(parsed.display)
        if g_voicing is not None:
            guitar_payload = _serialize_fretboard(g_voicing, include_svg=include_svg)

    if instrument in {"ukulele", "all"}:
        u_voicing = get_ukulele_voicing(parsed.display)
        if u_voicing is not None:
            ukulele_payload = _serialize_fretboard(u_voicing, include_svg=include_svg)

    if instrument in {"piano", "all"}:
        p_voicing = get_piano_voicing(parsed.display, prev_midi=prev_piano_midi)
        if p_voicing is not None:
            piano_payload = _serialize_piano(p_voicing, include_svg=include_svg)

    return {
        "chord": parsed.display,
        "guitar": guitar_payload,
        "ukulele": ukulele_payload,
        "piano": piano_payload,
    }
