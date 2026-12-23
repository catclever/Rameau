"""Chordino chord recognition adapter (docs/design.md §2.2).

Target runtime: CPU (traditional DSP via Vamp / `chord-extractor`).
Heavy imports (`chord_extractor`, `librosa`) must remain lazy inside `extract_chords()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rameau.engines import EngineInfo, EngineNotInstalledError

ENGINE_INFO = EngineInfo(
    name="chordino",
    target_device="CPU (DSP / Vamp)",
    design_section="docs/design.md §2.2",
    extra_group="audio",
)


@dataclass(frozen=True, slots=True)
class ChordSegment:
    """A single timestamped chord label."""

    timestamp_sec: float
    chord: str
    confidence: float | None = None


class ChordinoExtractor:
    """Lazy adapter for CPU-based Chordino chord progression extraction."""

    def extract_chords(self, audio_path: Path) -> list[ChordSegment]:
        """Analyze bass/accompaniment bands and return timestamped chord segments."""
        raise EngineNotInstalledError(
            "Chordino engine is not yet wired. Install optional 'audio' extra ('chord-extractor')."
        )
