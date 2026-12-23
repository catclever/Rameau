"""MIDI rhythm quantization adapter (docs/design.md §2.5).

Target runtime: CPU (pure Python / lightweight MIDI post-processing).
Snaps micro-timed AI transcription notes to standard 8th/16th-note grids for readability.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rameau.engines import EngineInfo, EngineNotInstalledError

ENGINE_INFO = EngineInfo(
    name="quantizer",
    target_device="CPU",
    design_section="docs/design.md §2.5",
    extra_group="export",
)


@dataclass(frozen=True, slots=True)
class QuantizeResult:
    """Paths to the quantized MIDI and MusicXML artifacts."""

    midi_path: Path
    musicxml_path: Path | None = None
    grid_subdivision: int = 16


class MidiQuantizer:
    """Lazy adapter for snapping raw transcribed MIDI notes onto rhythmic grids."""

    def quantize(
        self,
        input_midi_path: Path,
        output_midi_path: Path,
        *,
        grid_subdivision: int = 16,
    ) -> QuantizeResult:
        """Align notes in `input_midi_path` to an 8th/16th-note grid."""
        raise EngineNotInstalledError(
            "MIDI quantizer is not yet wired. Install optional 'export' extra ('music21')."
        )
