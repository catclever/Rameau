"""Demucs v4 4-stem source separation adapter (docs/design.md §2.1).

Target runtime: Intel Iris Xe iGPU via OpenVINO (`demucs-openvino`).
Heavy imports (`openvino`, `demucs`, `soundfile`, `numpy`) must be performed lazily
inside `separate()` once the `openvino` / `audio` extras are wired.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rameau.engines import EngineInfo, EngineNotInstalledError

ENGINE_INFO = EngineInfo(
    name="demucs_v4",
    target_device="GPU (OpenVINO / Iris Xe)",
    design_section="docs/design.md §2.1",
    extra_group="openvino",
)


@dataclass(frozen=True, slots=True)
class StemResult:
    """File paths to the four separated audio stems."""

    vocals: Path
    drums: Path
    bass: Path
    other: Path


class DemucsSeparator:
    """Lazy adapter for OpenVINO-accelerated Demucs v4 separation."""

    def __init__(self, device: str = "GPU", model_dir: Path | None = None) -> None:
        self.device = device
        self.model_dir = model_dir

    def separate(self, audio_path: Path, output_dir: Path) -> StemResult:
        """Separate an input mix into vocals, drums, bass, and other stems."""
        raise EngineNotInstalledError(
            "Demucs OpenVINO engine is not yet wired. "
            "Install optional 'openvino'/'audio' extras and provide demucs-openvino weights."
        )
