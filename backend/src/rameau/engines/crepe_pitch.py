"""CREPE continuous pitch contour tracker adapter (docs/design.md §2.4).

Target runtime: Intel Iris Xe iGPU via ONNX Runtime + OpenVINO Execution Provider.
Serves both 'sing a phrase' key alignment and Sonic Visualiser pitch-contour overlays.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rameau.engines import EngineInfo, EngineNotInstalledError

ENGINE_INFO = EngineInfo(
    name="crepe",
    target_device="GPU (ONNX Runtime / OpenVINO EP)",
    design_section="docs/design.md §2.4",
    extra_group="openvino",
)


@dataclass(frozen=True, slots=True)
class PitchContourResult:
    """Persisted continuous frequency contour extracted from audio."""

    npy_path: Path
    hop_ms: float
    frame_count: int


class CrepePitchTracker:
    """Lazy adapter for high-rate continuous frequency (f0) tracking."""

    def __init__(self, device: str = "GPU", hop_ms: float = 10.0) -> None:
        self.device = device
        self.hop_ms = hop_ms

    def track(self, audio_path: Path, output_npy_path: Path) -> PitchContourResult:
        """Extract continuous f0 contour and save it as a `.npy` asset."""
        raise EngineNotInstalledError(
            "CREPE engine is not yet wired. "
            "Install optional 'openvino'/'audio' extras ('crepe', 'onnxruntime-openvino')."
        )
