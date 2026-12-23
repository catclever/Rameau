"""Basic Pitch melody-to-MIDI transcription adapter (docs/design.md §2.3).

Target runtime: Intel Iris Xe iGPU via ONNX Runtime + OpenVINO Execution Provider.
Heavy imports (`basic_pitch`, `onnxruntime`, `numpy`) must remain lazy inside `transcribe()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rameau.engines import EngineInfo, EngineNotInstalledError

ENGINE_INFO = EngineInfo(
    name="basic_pitch",
    target_device="GPU (ONNX Runtime / OpenVINO EP)",
    design_section="docs/design.md §2.3",
    extra_group="openvino",
)


@dataclass(frozen=True, slots=True)
class MelodyResult:
    """Output artifact produced by Basic Pitch transcription."""

    midi_path: Path
    note_count: int


class BasicPitchExtractor:
    """Lazy adapter for Basic Pitch discrete MIDI extraction with pitch-bend capture."""

    def __init__(self, device: str = "GPU") -> None:
        self.device = device

    def transcribe(self, stem_path: Path, output_midi_path: Path) -> MelodyResult:
        """Transcribe an isolated vocal or solo instrument stem into a MIDI file."""
        raise EngineNotInstalledError(
            "Basic Pitch engine is not yet wired. "
            "Install optional 'openvino'/'audio' extras ('basic-pitch', 'onnxruntime-openvino')."
        )
