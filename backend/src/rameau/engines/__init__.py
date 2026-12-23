"""Decoupled AI/DSP engine adapter boundary.

All engine adapters avoid eager imports of heavy ML/DSP libraries (Demucs, OpenVINO,
ONNX Runtime, Chordino, Basic Pitch, CREPE, librosa, music21, pyrubberband) so core
API and queue tests run instantaneously without GPU hardware or model weights.
"""

from __future__ import annotations

from dataclasses import dataclass


class EngineNotInstalledError(RuntimeError):
    """Raised when an optional ML/DSP engine or model backend is not yet installed/wired."""


@dataclass(frozen=True, slots=True)
class EngineInfo:
    """Static descriptor for a Rameau computation engine."""

    name: str
    target_device: str
    design_section: str
    extra_group: str


__all__ = [
    "EngineInfo",
    "EngineNotInstalledError",
    "basic_pitch_ext",
    "chordino",
    "crepe_pitch",
    "demucs_sep",
    "exporter",
    "key_align",
    "quantizer",
]
