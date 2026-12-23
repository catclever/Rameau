"""Key inference and 'sing a phrase' vocal alignment adapter (docs/design.md §2.6).

Target runtime: CPU (Krumhansl-Schmuckler key estimation + Subsequence DTW over
interval-difference contours produced by the shared CREPE engine).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rameau.engines import EngineInfo, EngineNotInstalledError

ENGINE_INFO = EngineInfo(
    name="key_align",
    target_device="CPU (librosa / Essentia + reused CREPE)",
    design_section="docs/design.md §2.6",
    extra_group="audio",
)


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


class KeyAligner:
    """Lazy adapter for original key detection and DTW-based semitone shift estimation."""

    def estimate_key(self, audio_path: Path, chords: list[str] | None = None) -> KeyEstimate:
        """Estimate the original musical key using chords and pitch-class profile."""
        raise EngineNotInstalledError(
            "Key estimation engine is not yet wired. Install optional 'audio' extra ('librosa')."
        )

    def align_user_vocal(
        self,
        user_pitch_npy: Path,
        orig_pitch_npy: Path | None = None,
    ) -> VocalAlignmentResult:
        """Compute recommended semitone shift using Subsequence DTW or chroma fallback."""
        raise EngineNotInstalledError(
            "Vocal alignment engine is not yet wired. Install optional 'audio' extra ('librosa')."
        )
