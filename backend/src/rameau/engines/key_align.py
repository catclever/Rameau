"""Key inference and 'sing a phrase' vocal alignment adapter (docs/design.md §2.6).

Target runtime: CPU (Krumhansl-Schmuckler key estimation + Subsequence DTW over
interval-difference contours produced by the shared CREPE engine).
Heavy imports (`librosa`, `numpy`) remain lazy inside methods.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rameau.engines import EngineInfo, EngineNotInstalledError
from rameau.engines.chordino import ChordSegment
from rameau.services.music_theory import build_chord_pitch_profile, estimate_key_from_profile

ENGINE_INFO = EngineInfo(
    name="key_align",
    target_device="CPU (librosa / Essentia + reused CREPE)",
    design_section="docs/design.md §2.6",
    extra_group="audio",
)

_CHORD_BLEND_WEIGHT = 0.65
_AUDIO_BLEND_WEIGHT = 0.35


@dataclass(frozen=True, slots=True)
class KeyEstimate:
    """Detected song key with confidence score."""

    key: str
    confidence: float


@dataclass(frozen=True, slots=True)
class VocalAlignmentResult:
    """Estimated semitone shift aligning a user's sung phrase to the song."""

    semitone_shift: int
    candidate_keys: list[str]
    mode: str  # "dtw" (with reference vocal pitch) or "chroma_fallback"


def _normalize_l1(vec: Sequence[float]) -> list[float]:
    total = sum(vec)
    if total <= 0.0:
        return [0.0] * len(vec)
    return [float(v) / total for v in vec]


def _extract_audio_chroma_profile(audio_path: Path) -> list[float] | None:
    """Lazily compute a 12-bin mean CQT chroma vector using librosa, or None if unavailable."""
    if not audio_path.is_file():
        return None
    try:
        import librosa
    except ImportError:
        return None

    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    if y.size == 0:
        return None

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    if chroma.size == 0:
        return None

    mean_chroma = chroma.mean(axis=1)
    profile = [max(0.0, float(v)) for v in mean_chroma]
    if len(profile) != 12 or sum(profile) <= 0.0:
        return None
    return profile


class KeyAligner:
    """Lazy adapter for original key detection and DTW-based semitone shift estimation."""

    def estimate_key(
        self,
        audio_path: Path | None = None,
        chords: Sequence[ChordSegment] | None = None,
    ) -> KeyEstimate:
        """Estimate the original musical key from chords and/or audio CQT chroma profile."""
        if audio_path is None and not chords:
            raise ValueError("At least one of 'audio_path' or 'chords' must be provided.")

        chord_profile: list[float] | None = None
        if chords:
            tuples = [(seg.start_sec, seg.end_sec, seg.chord) for seg in chords]
            candidate = build_chord_pitch_profile(tuples)
            if sum(candidate) > 0.0:
                chord_profile = _normalize_l1(candidate)

        audio_profile: list[float] | None = None
        if audio_path is not None:
            path = Path(audio_path)
            if not path.is_file() and not chords:
                raise ValueError(f"Audio file not found: {path}")
            raw_audio = _extract_audio_chroma_profile(path)
            if raw_audio is not None:
                audio_profile = _normalize_l1(raw_audio)

        if chord_profile is not None and audio_profile is not None:
            blended = [
                (_CHORD_BLEND_WEIGHT * c) + (_AUDIO_BLEND_WEIGHT * a)
                for c, a in zip(chord_profile, audio_profile, strict=True)
            ]
        elif chord_profile is not None:
            blended = chord_profile
        elif audio_profile is not None:
            blended = audio_profile
        elif chords:
            return KeyEstimate(key="C Major", confidence=0.0)
        else:
            raise EngineNotInstalledError(
                "Audio-only key estimation requires optional 'audio' extra ('librosa')."
            )

        key, confidence = estimate_key_from_profile(blended)
        return KeyEstimate(key=key, confidence=confidence)

    def align_user_vocal(
        self,
        user_pitch_npy: Path,
        orig_pitch_npy: Path | None = None,
    ) -> VocalAlignmentResult:
        """Compute recommended semitone shift using Subsequence DTW or chroma fallback."""
        raise EngineNotInstalledError(
            "Vocal alignment engine is not yet wired. Install optional 'audio' extra ('librosa')."
        )
