"""Key-transposed asset bundle exporter adapter (docs/design.md §4.1).

Target runtime: CPU (`music21` for MIDI/MusicXML transposition with proper key signatures,
`pyrubberband` for pitch-shifted `.wav` stems, and `.cho` ChordPro export).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rameau.engines import EngineInfo, EngineNotInstalledError

ENGINE_INFO = EngineInfo(
    name="exporter",
    target_device="CPU (music21 + pyrubberband)",
    design_section="docs/design.md §4.1",
    extra_group="export",
)


@dataclass(frozen=True, slots=True)
class ExportBundleResult:
    """Metadata for a generated offline asset bundle."""

    archive_path: Path
    semitone_shift: int
    included_assets: list[str]


class AssetExporter:
    """Lazy adapter for generating original-key or transposed export archives."""

    def export_bundle(
        self,
        song_dir: Path,
        output_zip: Path,
        *,
        semitone_shift: int = 0,
    ) -> ExportBundleResult:
        """Package transposed stems, MIDI/MusicXML, and ChordPro chart into a zip archive."""
        raise EngineNotInstalledError(
            "Asset exporter is not yet wired. "
            "Install optional 'export' extra ('music21', 'pyrubberband')."
        )
