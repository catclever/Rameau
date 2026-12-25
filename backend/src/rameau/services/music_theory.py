"""Pure-Python music theory utilities: keys, signatures, chords, transposition, and KS key finding.

Zero external dependencies (Python standard library only).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

KeyMode = Literal["major", "minor"]
AccidentalType = Literal["sharp", "flat", "none"]

SHARP_PITCH_NAMES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)
FLAT_PITCH_NAMES: tuple[str, ...] = (
    "C",
    "Db",
    "D",
    "Eb",
    "E",
    "F",
    "Gb",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)

CANONICAL_MAJOR_KEYS: tuple[str, ...] = (
    "C Major",
    "Db Major",
    "D Major",
    "Eb Major",
    "E Major",
    "F Major",
    "F# Major",
    "G Major",
    "Ab Major",
    "A Major",
    "Bb Major",
    "B Major",
)

CANONICAL_MINOR_KEYS: tuple[str, ...] = (
    "C Minor",
    "C# Minor",
    "D Minor",
    "Eb Minor",
    "E Minor",
    "F Minor",
    "F# Minor",
    "G Minor",
    "G# Minor",
    "A Minor",
    "Bb Minor",
    "B Minor",
)

GUITAR_OPEN_CHORDS: frozenset[str] = frozenset(
    {
        "C",
        "A",
        "G",
        "E",
        "D",
        "Am",
        "Em",
        "Dm",
        "C7",
        "A7",
        "G7",
        "E7",
        "D7",
        "Am7",
        "Em7",
        "Dm7",
        "Cmaj7",
        "Gmaj7",
        "Dmaj7",
        "Amaj7",
        "Emaj7",
        "Dsus2",
        "Dsus4",
        "Asus2",
        "Asus4",
        "Esus4",
        "Gsus4",
        "Cadd9",
        "G6",
        "D6",
        "A6",
        "E6",
        "C6",
    }
)

_SHARP_ORDER: tuple[str, ...] = ("F#", "C#", "G#", "D#", "A#", "E#", "B#")
_FLAT_ORDER: tuple[str, ...] = ("Bb", "Eb", "Ab", "Db", "Gb", "Cb", "Fb")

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

# Signed fifths count (>0 sharps, <0 flats, 0 none) for canonical & enharmonic keys.
_KEY_FIFTHS: dict[tuple[str, KeyMode], int] = {
    # Major keys
    ("C", "major"): 0,
    ("G", "major"): 1,
    ("D", "major"): 2,
    ("A", "major"): 3,
    ("E", "major"): 4,
    ("B", "major"): 5,
    ("F#", "major"): 6,
    ("C#", "major"): 7,
    ("F", "major"): -1,
    ("Bb", "major"): -2,
    ("Eb", "major"): -3,
    ("Ab", "major"): -4,
    ("Db", "major"): -5,
    ("Gb", "major"): -6,
    ("Cb", "major"): -7,
    # Minor keys
    ("A", "minor"): 0,
    ("E", "minor"): 1,
    ("B", "minor"): 2,
    ("F#", "minor"): 3,
    ("C#", "minor"): 4,
    ("G#", "minor"): 5,
    ("D#", "minor"): 6,
    ("A#", "minor"): 7,
    ("D", "minor"): -1,
    ("G", "minor"): -2,
    ("C", "minor"): -3,
    ("F", "minor"): -4,
    ("Bb", "minor"): -5,
    ("Eb", "minor"): -6,
    ("Ab", "minor"): -7,
}

# Krumhansl-Kessler / Krumhansl-Schmuckler tonal hierarchy probe-tone profiles.
_KS_MAJOR_PROFILE: tuple[float, ...] = (
    6.35,
    2.23,
    3.48,
    2.33,
    4.38,
    4.09,
    2.52,
    5.19,
    2.39,
    3.66,
    2.29,
    2.88,
)
_KS_MINOR_PROFILE: tuple[float, ...] = (
    6.33,
    2.68,
    3.52,
    5.38,
    2.60,
    3.53,
    2.54,
    4.75,
    3.98,
    2.69,
    3.34,
    3.17,
)

# Opening / closing tonic salience fractions relative to total non-N chord duration.
_FIRST_CHORD_SALIENCE = 0.30
_LAST_CHORD_SALIENCE = 0.08

_KEY_RE = re.compile(
    r"^\s*([A-Ga-g])([#b]?)\s*(?::\s*)?(major|maj|minor|min|M|m)?\s*$",
    re.IGNORECASE,
)
_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)$")
_CHORD_ROOT_RE = re.compile(r"^([A-Ga-g])([#b]?)(.*)$")
_HARTE_DEGREE_RE = re.compile(r"^([#b]?)(\d+)$")

_NO_CHORD_TOKENS: frozenset[str] = frozenset({"", "n", "x", "no_chord", "none", "nc", "n.c."})

_QUALITY_ALIASES: dict[str, str] = {
    "": "",
    "maj": "",
    "major": "",
    "M": "",
    "min": "m",
    "minor": "m",
    "m": "m",
    "-": "m",
    "7": "7",
    "dom7": "7",
    "maj7": "maj7",
    "M7": "maj7",
    "min7": "m7",
    "m7": "m7",
    "-7": "m7",
    "minmaj7": "m(maj7)",
    "mmaj7": "m(maj7)",
    "m(maj7)": "m(maj7)",
    "dim": "dim",
    "o": "dim",
    "dim7": "dim7",
    "o7": "dim7",
    "hdim7": "m7b5",
    "m7b5": "m7b5",
    "min7b5": "m7b5",
    "aug": "aug",
    "+": "aug",
    "aug7": "aug7",
    "+7": "aug7",
    "sus2": "sus2",
    "sus4": "sus4",
    "sus": "sus4",
    "6": "6",
    "maj6": "6",
    "min6": "m6",
    "m6": "m6",
    "9": "9",
    "dom9": "9",
    "maj9": "maj9",
    "min9": "m9",
    "m9": "m9",
    "add9": "add9",
    "5": "5",
}

_MAJOR_SCALE_DEGREE_SEMITONES: dict[int, int] = {
    1: 0,
    2: 2,
    3: 4,
    4: 5,
    5: 7,
    6: 9,
    7: 11,
    8: 0,
    9: 2,
    10: 4,
    11: 5,
    12: 7,
    13: 9,
}

# Relative semitone offsets -> pitch-class weight (excluding root=1.5).
_CHORD_INTERVAL_WEIGHTS: dict[str, tuple[tuple[int, float], ...]] = {
    "": ((4, 1.0), (7, 0.8)),
    "m": ((3, 1.0), (7, 0.8)),
    "7": ((4, 1.0), (7, 0.8), (10, 0.5)),
    "maj7": ((4, 1.0), (7, 0.8), (11, 0.5)),
    "m7": ((3, 1.0), (7, 0.8), (10, 0.5)),
    "m(maj7)": ((3, 1.0), (7, 0.8), (11, 0.5)),
    "dim": ((3, 1.0), (6, 0.8)),
    "dim7": ((3, 1.0), (6, 0.8), (9, 0.5)),
    "m7b5": ((3, 1.0), (6, 0.8), (10, 0.5)),
    "aug": ((4, 1.0), (8, 0.8)),
    "aug7": ((4, 1.0), (8, 0.8), (10, 0.5)),
    "sus2": ((2, 1.0), (7, 0.8)),
    "sus4": ((5, 1.0), (7, 0.8)),
    "6": ((4, 1.0), (7, 0.8), (9, 0.5)),
    "m6": ((3, 1.0), (7, 0.8), (9, 0.5)),
    "9": ((4, 1.0), (7, 0.8), (10, 0.5), (2, 0.5)),
    "maj9": ((4, 1.0), (7, 0.8), (11, 0.5), (2, 0.5)),
    "m9": ((3, 1.0), (7, 0.8), (10, 0.5), (2, 0.5)),
    "add9": ((4, 1.0), (7, 0.8), (2, 0.5)),
    "5": ((7, 0.8),),
}


@dataclass(frozen=True, slots=True)
class KeySignature:
    """Standard key signature metadata (accidentals count, type, and ordered pitches)."""

    count: int
    type: AccidentalType
    accidentals: list[str]


@dataclass(frozen=True, slots=True)
class CapoRecommendation:
    """Guitar capo position scoring entry for open-chord playability."""

    capo: int
    play_key: str | None
    open_chord_ratio: float
    barre_count: int
    score: float


def _clean_accidentals(text: str) -> str:
    return text.replace("♯", "#").replace("♭", "b").strip()


def _parse_key_components(key: str) -> tuple[str, int, KeyMode]:
    cleaned = _clean_accidentals(key)
    if not cleaned:
        raise ValueError("Key name cannot be empty.")

    match = _KEY_RE.match(cleaned)
    if not match:
        raise ValueError(f"Unrecognized key name: '{key}'.")

    letter, accidental, raw_mode = match.groups()
    tonic = f"{letter.upper()}{accidental}"
    if tonic not in _NOTE_TO_PC:
        raise ValueError(f"Invalid tonic note '{tonic}' in key '{key}'.")

    if raw_mode is None or raw_mode == "M" or raw_mode.lower() in {"maj", "major"}:
        mode: KeyMode = "major"
    elif raw_mode == "m" or raw_mode.lower() in {"min", "minor"}:
        mode = "minor"
    else:
        raise ValueError(f"Invalid key mode '{raw_mode}' in key '{key}'.")

    return tonic, _NOTE_TO_PC[tonic], mode


def parse_key_name(key: str) -> tuple[int, KeyMode]:
    """Parse a key string (e.g. 'C Major', 'F#m', 'Eb Minor') into (pitch_class, mode)."""
    _tonic, pitch_class, mode = _parse_key_components(key)
    return pitch_class, mode


def format_key_name(pitch_class: int, mode: KeyMode) -> str:
    """Format a pitch class (0-11) and mode into its canonical key name."""
    pc = pitch_class % 12
    if mode == "major":
        return CANONICAL_MAJOR_KEYS[pc]
    if mode == "minor":
        return CANONICAL_MINOR_KEYS[pc]
    raise ValueError(f"Unsupported key mode: '{mode}'. Expected 'major' or 'minor'.")


def transpose_key(key: str, semitones: int) -> str:
    """Transpose a musical key by the specified number of semitones."""
    pitch_class, mode = parse_key_name(key)
    return format_key_name((pitch_class + semitones) % 12, mode)


def fold_semitone_shift(raw_semitones: float) -> tuple[int, int]:
    """Fold a raw semitone difference into `(shift_in_-6_to_+6, octave_offset)`.

    Tritones (`rounded % 12 == 6`) preserve the sign of `raw_semitones` (`+6` when
    non-negative, `-6` when negative) so key shifts stay intuitive.
    """
    if not math.isfinite(raw_semitones):
        raise ValueError(f"Semitone shift must be finite, got {raw_semitones!r}")

    rounded = round(raw_semitones)
    if rounded % 12 == 6:
        folded = 6 if raw_semitones >= 0.0 else -6
    else:
        folded = ((rounded + 6) % 12) - 6
    octave_offset = (rounded - folded) // 12
    return folded, octave_offset


def get_key_signature(key: str) -> KeySignature:
    """Return the key signature (accidental count, sharp/flat/none, ordered accidentals)."""
    tonic, pitch_class, mode = _parse_key_components(key)
    fifths = _KEY_FIFTHS.get((tonic, mode))
    if fifths is None:
        canonical = format_key_name(pitch_class, mode)
        canonical_tonic, _pc, canonical_mode = _parse_key_components(canonical)
        fifths = _KEY_FIFTHS[(canonical_tonic, canonical_mode)]

    if fifths > 0:
        return KeySignature(
            count=fifths,
            type="sharp",
            accidentals=list(_SHARP_ORDER[:fifths]),
        )
    if fifths < 0:
        flat_count = -fifths
        return KeySignature(
            count=flat_count,
            type="flat",
            accidentals=list(_FLAT_ORDER[:flat_count]),
        )
    return KeySignature(count=0, type="none", accidentals=[])


def key_prefers_flats(key: str | None) -> bool:
    """Return True when the given key signature uses flats (e.g. F, Bb, Eb, Dm, Gm, Cm)."""
    if not key or not key.strip():
        return False
    try:
        return get_key_signature(key).type == "flat"
    except ValueError:
        return False


def _normalize_quality(raw_quality: str) -> str:
    quality = raw_quality.strip()
    if quality.startswith(":"):
        quality = quality[1:].strip()

    if quality in _QUALITY_ALIASES:
        return _QUALITY_ALIASES[quality]

    lower = quality.lower()
    if lower in _QUALITY_ALIASES:
        return _QUALITY_ALIASES[lower]

    # Handle extended Harte colon notations such as 'min11' or 'maj13' cleanly.
    if lower.startswith("min") and len(quality) > 3:
        return f"m{quality[3:]}"
    if lower.startswith("maj") and len(quality) > 3 and quality[3].isdigit():
        return f"maj{quality[3:]}"
    return quality


def _normalize_bass(raw_bass: str, root_pc: int, *, prefer_flats: bool) -> str | None:
    bass = _clean_accidentals(raw_bass)
    if not bass:
        return None

    note_match = _NOTE_RE.match(bass)
    if note_match:
        letter, accidental = note_match.groups()
        return f"{letter.upper()}{accidental}"

    # Support Harte interval bass degrees (e.g., C:maj/5 -> C/G, A:min/b3 -> Am/C).
    degree_match = _HARTE_DEGREE_RE.match(bass)
    if degree_match:
        accidental, digits = degree_match.groups()
        degree = int(digits)
        semitones = _MAJOR_SCALE_DEGREE_SEMITONES.get(degree)
        if semitones is not None:
            if accidental == "#":
                semitones += 1
            elif accidental == "b":
                semitones -= 1
            bass_pc = (root_pc + semitones) % 12
            if bass_pc == root_pc:
                return None
            names = FLAT_PITCH_NAMES if (prefer_flats or accidental == "b") else SHARP_PITCH_NAMES
            return names[bass_pc]

    return None


def normalize_chord_label(label: str) -> str:
    """Normalize Chordino shorthand or Harte colon chord labels into canonical display form."""
    cleaned = _clean_accidentals(label)
    if cleaned.lower() in _NO_CHORD_TOKENS:
        return "N"

    if "/" in cleaned:
        main_part, bass_part = cleaned.split("/", 1)
    else:
        main_part, bass_part = cleaned, None

    main_part = main_part.strip()
    match = _CHORD_ROOT_RE.match(main_part)
    if not match:
        return "N"

    letter, accidental, raw_quality = match.groups()
    root = f"{letter.upper()}{accidental}"
    root_pc = _NOTE_TO_PC.get(root)
    if root_pc is None:
        return "N"

    quality = _normalize_quality(raw_quality)
    normalized = f"{root}{quality}"

    if bass_part is not None:
        norm_bass = _normalize_bass(bass_part, root_pc, prefer_flats=(accidental == "b"))
        if norm_bass is not None:
            return f"{normalized}/{norm_bass}"

    return normalized


def transpose_chord(chord: str, semitones: int, *, prefer_flats: bool = False) -> str:
    """Transpose (and enharmonically respell) a chord label by a semitone offset."""
    normalized = normalize_chord_label(chord)
    if normalized == "N":
        return "N"

    if "/" in normalized:
        main_part, bass_part = normalized.split("/", 1)
    else:
        main_part, bass_part = normalized, None

    match = _CHORD_ROOT_RE.match(main_part)
    if not match:
        return "N"

    letter, accidental, quality = match.groups()
    root_pc = _NOTE_TO_PC[f"{letter.upper()}{accidental}"]
    names = FLAT_PITCH_NAMES if prefer_flats else SHARP_PITCH_NAMES
    new_root = names[(root_pc + semitones) % 12]

    if bass_part is not None:
        bass_pc = _NOTE_TO_PC.get(bass_part)
        if bass_pc is not None:
            new_bass = names[(bass_pc + semitones) % 12]
            return f"{new_root}{quality}/{new_bass}"

    return f"{new_root}{quality}"


def parse_chord_root_and_bass(chord: str) -> tuple[int | None, int | None]:
    """Parse a chord label into `(root_pitch_class, explicit_bass_pitch_class)` in 0..11."""
    normalized = normalize_chord_label(chord)
    if normalized == "N":
        return None, None

    if "/" in normalized:
        main_part, bass_part = normalized.split("/", 1)
    else:
        main_part, bass_part = normalized, None

    match = _CHORD_ROOT_RE.match(main_part)
    if not match:
        return None, None

    letter, accidental, _quality = match.groups()
    root_pc = _NOTE_TO_PC.get(f"{letter.upper()}{accidental}")
    if root_pc is None:
        return None, None

    bass_pc = _NOTE_TO_PC.get(bass_part) if bass_part is not None else None
    return root_pc, bass_pc


def is_open_guitar_chord(chord: str) -> bool:
    """Return True if the normalized base chord is a standard open guitar shape."""
    normalized = normalize_chord_label(chord)
    if normalized == "N":
        return False

    base_part = normalized.split("/", 1)[0]
    match = _CHORD_ROOT_RE.match(base_part)
    if not match:
        return False

    letter, accidental, quality = match.groups()
    root_pc = _NOTE_TO_PC.get(f"{letter.upper()}{accidental}")
    if root_pc is None:
        return False

    canonical_base = f"{SHARP_PITCH_NAMES[root_pc]}{quality}"
    return canonical_base in GUITAR_OPEN_CHORDS


def recommend_capo(
    chords: Sequence[str],
    target_key: str | None = None,
    *,
    max_capo: int = 7,
) -> list[CapoRecommendation]:
    """Rank guitar capo positions 0..max_capo by open-chord playability."""
    if max_capo < 0:
        raise ValueError("max_capo must be >= 0.")

    valid_chords = [
        normalized
        for raw in chords
        if (normalized := normalize_chord_label(raw)) != "N"
    ]
    total = len(valid_chords)
    clean_target = target_key.strip() if target_key and target_key.strip() else None

    recommendations: list[CapoRecommendation] = []
    for capo in range(max_capo + 1):
        play_key: str | None = None
        if clean_target is not None:
            try:
                play_key = transpose_key(clean_target, -capo)
            except ValueError:
                play_key = clean_target

        prefer_flats = key_prefers_flats(play_key) if play_key else False
        if total > 0:
            open_count = sum(
                1
                for chord in valid_chords
                if is_open_guitar_chord(
                    transpose_chord(chord, -capo, prefer_flats=prefer_flats)
                )
            )
            barre_count = total - open_count
            ratio = open_count / total
        else:
            barre_count = 0
            ratio = 0.0

        open_chord_ratio = round(ratio, 4)
        score = round(ratio * 100.0 - capo * 1.5, 2)
        recommendations.append(
            CapoRecommendation(
                capo=capo,
                play_key=play_key,
                open_chord_ratio=open_chord_ratio,
                barre_count=barre_count,
                score=score,
            )
        )

    recommendations.sort(key=lambda rec: (-rec.score, rec.capo))
    return recommendations


def chord_pitch_class_weights(chord: str) -> dict[int, float]:
    """Extract pitch-class salience weights for a chord label (root, 3rd, 5th, ext, bass)."""
    normalized = normalize_chord_label(chord)
    if normalized == "N":
        return {}

    if "/" in normalized:
        main_part, bass_part = normalized.split("/", 1)
    else:
        main_part, bass_part = normalized, None

    match = _CHORD_ROOT_RE.match(main_part)
    if not match:
        return {}

    letter, accidental, quality = match.groups()
    root_pc = _NOTE_TO_PC.get(f"{letter.upper()}{accidental}")
    if root_pc is None:
        return {}

    weights: dict[int, float] = {root_pc: 1.5}
    intervals = _CHORD_INTERVAL_WEIGHTS.get(quality)

    if intervals is not None:
        for offset, weight in intervals:
            pc = (root_pc + offset) % 12
            weights[pc] = max(weights.get(pc, 0.0), weight)
    else:
        q_lower = quality.lower()
        if "dim" in q_lower:
            base: tuple[tuple[int, float], ...] = ((3, 1.0), (6, 0.8))
        elif "aug" in q_lower:
            base = ((4, 1.0), (8, 0.8))
        elif "sus2" in q_lower:
            base = ((2, 1.0), (7, 0.8))
        elif "sus" in q_lower:
            base = ((5, 1.0), (7, 0.8))
        elif q_lower.startswith("m") and not q_lower.startswith("maj"):
            base = ((3, 1.0), (7, 0.8))
        else:
            base = ((4, 1.0), (7, 0.8))

        for offset, weight in base:
            pc = (root_pc + offset) % 12
            weights[pc] = max(weights.get(pc, 0.0), weight)

        if "maj7" in q_lower:
            weights[(root_pc + 11) % 12] = max(weights.get((root_pc + 11) % 12, 0.0), 0.5)
        elif "7" in q_lower:
            weights[(root_pc + 10) % 12] = max(weights.get((root_pc + 10) % 12, 0.0), 0.5)
        if "6" in q_lower:
            weights[(root_pc + 9) % 12] = max(weights.get((root_pc + 9) % 12, 0.0), 0.5)
        if "9" in q_lower:
            weights[(root_pc + 2) % 12] = max(weights.get((root_pc + 2) % 12, 0.0), 0.5)

    if bass_part is not None:
        bass_pc = _NOTE_TO_PC.get(bass_part)
        if bass_pc is not None:
            weights[bass_pc] = round(weights.get(bass_pc, 0.0) + 0.4, 4)

    return weights


def _pearson_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n == 0 or n != len(y):
        return 0.0
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y, strict=True))
    den_x = math.sqrt(sum((a - mean_x) ** 2 for a in x))
    den_y = math.sqrt(sum((b - mean_y) ** 2 for b in y))
    if den_x <= 0.0 or den_y <= 0.0:
        return 0.0
    return num / (den_x * den_y)


def build_chord_pitch_profile(
    segments: Sequence[tuple[float, float, str]],
) -> list[float]:
    """Compute a 12-bin duration-weighted pitch-class profile from chord segments.

    Applies mild opening/closing phrase-boundary tonic salience so progressions sharing
    identical chord multisets (e.g. C-Am-F-G vs Am-F-C-G) resolve accurately to their
    perceived tonic key.
    """
    profile = [0.0] * 12
    valid_chords: list[tuple[float, dict[int, float]]] = []

    for start_sec, end_sec, label in segments:
        duration = float(end_sec) - float(start_sec)
        if duration <= 0.0:
            continue
        weights = chord_pitch_class_weights(label)
        if not weights:
            continue
        valid_chords.append((duration, weights))
        for pc, weight in weights.items():
            profile[pc] += weight * duration

    if not valid_chords:
        return profile

    total_duration = sum(duration for duration, _ in valid_chords)
    first_weights = valid_chords[0][1]
    last_weights = valid_chords[-1][1]

    for pc, weight in first_weights.items():
        profile[pc] += weight * total_duration * _FIRST_CHORD_SALIENCE
    for pc, weight in last_weights.items():
        profile[pc] += weight * total_duration * _LAST_CHORD_SALIENCE

    return profile


def rank_keys_from_profile(
    profile: Sequence[float],
    *,
    top_k: int = 3,
) -> list[tuple[str, float]]:
    """Rank musical keys across all 24 major/minor KS profiles, returning Top-K `(key, score)`."""
    if len(profile) != 12:
        raise ValueError(f"Pitch-class profile must have length 12, got {len(profile)}.")
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k!r}.")
    if sum(profile) <= 0.0:
        return []

    vec = [float(v) for v in profile]
    scored: list[tuple[str, float]] = []

    for pc in range(12):
        rotated = vec[pc:] + vec[:pc]
        maj_corr = _pearson_correlation(rotated, _KS_MAJOR_PROFILE)
        scored.append((CANONICAL_MAJOR_KEYS[pc], maj_corr))

        min_corr = _pearson_correlation(rotated, _KS_MINOR_PROFILE)
        scored.append((CANONICAL_MINOR_KEYS[pc], min_corr))

    scored.sort(key=lambda item: -item[1])
    return [(key, max(0.0, min(1.0, corr))) for key, corr in scored[:top_k]]


def estimate_key_from_profile(profile: Sequence[float]) -> tuple[str, float]:
    """Run Krumhansl-Schmuckler correlation across all 24 keys on a 12-bin pitch profile."""
    ranked = rank_keys_from_profile(profile, top_k=1)
    if not ranked:
        return "C Major", 0.0
    return ranked[0]


def estimate_key_from_chords(
    segments: Sequence[tuple[float, float, str]],
) -> tuple[str, float]:
    """Estimate the canonical musical key and [0, 1] confidence from timed chord segments."""
    profile = build_chord_pitch_profile(segments)
    if sum(profile) <= 0.0:
        return "C Major", 0.0
    return estimate_key_from_profile(profile)
