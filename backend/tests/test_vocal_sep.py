"""Tests for MDX-Net ONNX vocal separator config, STFT/ISTFT exactness, and chunking."""

from __future__ import annotations

import importlib.util
import wave
from pathlib import Path
from typing import Any

import pytest

from rameau.config import Settings
from rameau.engines import EngineNotInstalledError
from rameau.engines.vocal_sep import (
    ENGINE_INFO,
    MdxModelConfig,
    MdxVocalSeparator,
)


def _has_audio_dsp_stack() -> bool:
    return all(
        importlib.util.find_spec(mod) is not None
        for mod in ("numpy", "scipy", "librosa", "soundfile")
    )


def _find_kim_vocal_model() -> Path | None:
    candidates = [
        Path("/root/Projects/Rameau/models/Kim_Vocal_2.onnx"),
        Path(__file__).resolve().parents[2] / "models" / "Kim_Vocal_2.onnx",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _has_mdx_onnx_stack() -> bool:
    return (
        _has_audio_dsp_stack()
        and importlib.util.find_spec("onnxruntime") is not None
        and _find_kim_vocal_model() is not None
    )


class _FakeIO:
    def __init__(self, name: str) -> None:
        self.name = name


class _IdentityOnnxSession:
    """Minimal ONNX Runtime session mock returning the packed STFT input unchanged."""

    def get_inputs(self) -> list[_FakeIO]:
        return [_FakeIO("input")]

    def get_outputs(self) -> list[_FakeIO]:
        return [_FakeIO("output")]

    def run(self, output_names: list[str], feeds: dict[str, Any]) -> list[Any]:
        del output_names
        return [feeds["input"]]


def _write_stereo_wav(wav_path: Path, stereo_2xn: Any, sample_rate: int = 44100) -> None:
    """Write a `(2, N)` float waveform in `[-1, 1]` to a 16-bit PCM stereo WAV file."""
    import numpy as np

    interleaved = np.asarray(stereo_2xn, dtype=np.float64).T.reshape(-1)
    pcm = np.clip(interleaved * 32767.0, -32768.0, 32767.0).astype("<i2")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def test_mdx_model_config_defaults_and_validation() -> None:
    cfg = MdxModelConfig()
    assert cfg.n_fft == 7680
    assert cfg.hop_length == 1024
    assert cfg.dim_f == 3072
    assert cfg.dim_t == 256
    assert cfg.compensate == pytest.approx(1.009)
    assert cfg.sample_rate == 44100
    assert cfg.chunk_size == 261120
    assert cfg.trim == 3840
    assert cfg.gen_size == 253440
    assert cfg.n_bins == 3841
    assert ENGINE_INFO.name == "mdx_vocal_sep"
    assert ENGINE_INFO.extra_group == "audio"

    with pytest.raises(ValueError):
        MdxModelConfig(n_fft=7681)
    with pytest.raises(ValueError):
        MdxModelConfig(hop_length=0)
    with pytest.raises(ValueError):
        MdxModelConfig(dim_f=3842)
    with pytest.raises(ValueError):
        MdxModelConfig(dim_t=1)
    with pytest.raises(ValueError):
        MdxModelConfig(compensate=0.0)
    with pytest.raises(ValueError):
        MdxModelConfig(sample_rate=0)
    with pytest.raises(ValueError):
        MdxModelConfig(n_fft=4096, hop_length=512, dim_f=1024, dim_t=4)


def test_settings_resolved_vocal_sep_model_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAMEAU_VOCAL_SEP_MODEL_PATH", raising=False)
    default_settings = Settings(_env_file=None, models_dir=tmp_path / "models")
    assert (
        default_settings.resolved_vocal_sep_model_path
        == tmp_path / "models" / "Kim_Vocal_2.onnx"
    )

    explicit_path = tmp_path / "custom" / "UVR-MDX-NET-Inst_HQ_3.onnx"
    override_settings = Settings(
        _env_file=None,
        models_dir=tmp_path / "models",
        vocal_sep_model_path=explicit_path,
    )
    assert override_settings.resolved_vocal_sep_model_path == explicit_path


def test_mdx_separator_validation_and_missing_model_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        MdxVocalSeparator(intra_op_threads=0)

    separator_none = MdxVocalSeparator(model_path=None)
    with pytest.raises(FileNotFoundError):
        separator_none.separate(tmp_path / "missing.wav", tmp_path / "out")

    dummy_wav = tmp_path / "dummy.wav"
    dummy_wav.write_bytes(b"RIFF")

    with pytest.raises(ValueError):
        separator_none.separate(dummy_wav, tmp_path / "out", max_duration_sec=0.0)

    with pytest.raises(EngineNotInstalledError):
        separator_none.separate(dummy_wav, tmp_path / "out")

    separator_missing = MdxVocalSeparator(model_path=tmp_path / "no_such_model.onnx")
    with pytest.raises(EngineNotInstalledError):
        separator_missing.separate(dummy_wav, tmp_path / "out")


@pytest.mark.skipif(
    not _has_audio_dsp_stack(),
    reason="numpy/scipy/librosa/soundfile not installed",
)
def test_stft_pack_and_istft_unpack_exactness() -> None:
    import numpy as np

    separator = MdxVocalSeparator()
    cfg = separator.model_config
    t = np.arange(cfg.chunk_size, dtype=np.float64) / float(cfg.sample_rate)
    orig = np.stack(
        (
            0.6 * np.sin(2.0 * np.pi * 440.0 * t),
            0.6 * np.sin(2.0 * np.pi * 660.0 * t + 0.35),
        ),
        axis=0,
    ).astype(np.float32)

    packed = separator.stft_pack(orig)
    assert packed.shape == (1, 4, cfg.dim_f, cfg.dim_t)
    assert packed.dtype == np.float32

    recon = separator.istft_unpack(packed)
    assert recon.shape == (2, cfg.chunk_size)
    assert recon.dtype == np.float32

    trim = cfg.trim
    interior_err = float(np.max(np.abs(recon[:, trim:-trim] - orig[:, trim:-trim])))
    assert interior_err < 1e-4, f"STFT/ISTFT interior error {interior_err:.3e} >= 1e-4"


@pytest.mark.skipif(
    not _has_audio_dsp_stack(),
    reason="numpy/scipy/librosa/soundfile not installed",
)
def test_mocked_session_two_chunk_stitching_and_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    import soundfile as sf

    cfg = MdxModelConfig()
    duration_sec = 9.0
    n_samples = round(duration_sec * cfg.sample_rate)
    t = np.arange(n_samples, dtype=np.float64) / float(cfg.sample_rate)

    fade = round(0.02 * cfg.sample_rate)
    envelope = np.ones(n_samples, dtype=np.float64)
    envelope[:fade] = np.linspace(0.0, 1.0, fade)
    envelope[-fade:] = np.linspace(1.0, 0.0, fade)

    mix = np.stack(
        (
            0.5 * envelope * np.sin(2.0 * np.pi * 440.0 * t),
            0.5 * envelope * np.sin(2.0 * np.pi * 660.0 * t + 0.2),
        ),
        axis=0,
    ).astype(np.float32)

    input_wav = tmp_path / "nine_sec.wav"
    _write_stereo_wav(input_wav, mix, sample_rate=cfg.sample_rate)
    input_read, _ = sf.read(str(input_wav), dtype="float32", always_2d=True)
    input_stereo = input_read.T

    separator = MdxVocalSeparator(model_config=cfg)
    monkeypatch.setattr(
        separator,
        "_get_session",
        lambda: (_IdentityOnnxSession(), "CPUExecutionProvider"),
    )

    progress_events: list[tuple[int, int]] = []
    out_dir = tmp_path / "stems"
    result = separator.separate(
        input_wav,
        out_dir,
        save_instrumental=True,
        progress_cb=lambda done, total: progress_events.append((done, total)),
    )

    assert result.vocals_path == out_dir / "vocals.wav"
    assert result.instrumental_path == out_dir / "instrumental.wav"
    assert result.vocals_path.is_file()
    assert result.instrumental_path.is_file()
    assert result.sample_rate == cfg.sample_rate
    assert result.duration_sec == pytest.approx(duration_sec, abs=1e-3)
    assert result.engine == "mdx_vocal_sep"
    assert result.provider == "CPUExecutionProvider"
    assert result.chunk_count == 2
    assert progress_events == [(1, 2), (2, 2)]

    vocals_data, vocals_sr = sf.read(str(result.vocals_path), dtype="float32", always_2d=True)
    inst_data, inst_sr = sf.read(str(result.instrumental_path), dtype="float32", always_2d=True)
    assert vocals_sr == cfg.sample_rate
    assert inst_sr == cfg.sample_rate
    assert vocals_data.shape == (n_samples, 2)
    assert inst_data.shape == (n_samples, 2)

    expected_vocals = np.clip(input_stereo * cfg.compensate, -1.0, 1.0)
    expected_inst = np.clip(input_stereo - expected_vocals, -1.0, 1.0)

    max_vocal_err = float(np.max(np.abs(vocals_data.T - expected_vocals)))
    max_inst_err = float(np.max(np.abs(inst_data.T - expected_inst)))
    assert max_vocal_err < 5e-4, f"Full-track vocal reconstruction error {max_vocal_err:.3e}"
    assert max_inst_err < 5e-4, f"Full-track instrumental error {max_inst_err:.3e}"

    seam = cfg.gen_size
    seam_slice = slice(seam - 4096, seam + 4096)
    seam_err = float(
        np.max(np.abs(vocals_data.T[:, seam_slice] - expected_vocals[:, seam_slice]))
    )
    assert seam_err < 5e-4, f"Chunk seam discontinuity error {seam_err:.3e}"

    # Verify save_instrumental=False skips writing instrumental.wav.
    out_vocals_only = tmp_path / "vocals_only"
    res_only = separator.separate(
        input_wav,
        out_vocals_only,
        save_instrumental=False,
        max_duration_sec=1.0,
    )
    assert res_only.vocals_path.is_file()
    assert res_only.instrumental_path is None
    assert not (out_vocals_only / "instrumental.wav").exists()
    assert res_only.chunk_count == 1


@pytest.mark.skipif(
    not _has_mdx_onnx_stack(),
    reason="onnxruntime/audio DSP stack or models/Kim_Vocal_2.onnx not available",
)
def test_kim_vocal_2_onnx_integration(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf

    model_path = _find_kim_vocal_model()
    assert model_path is not None

    sr = 44100
    n_samples = round(6.0 * sr)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)

    # Synthesize a stereo mix combining a vibrato harmonic vocal-range tone and a low bass tone.
    phase_v = 2.0 * np.pi * (
        440.0 * t + (8.0 / (2.0 * np.pi * 5.5)) * np.sin(2.0 * np.pi * 5.5 * t)
    )
    vocal_like = (
        0.35 * np.sin(phase_v)
        + 0.18 * np.sin(2.0 * phase_v)
        + 0.08 * np.sin(3.0 * phase_v)
    )
    bass_like = (
        0.30 * np.sin(2.0 * np.pi * 80.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 160.0 * t)
    )
    mix = np.stack(
        (
            vocal_like + bass_like,
            0.95 * vocal_like + 0.9 * bass_like,
        ),
        axis=0,
    ).astype(np.float32)

    input_wav = tmp_path / "synth_mix.wav"
    _write_stereo_wav(input_wav, mix, sample_rate=sr)

    separator = MdxVocalSeparator(
        model_path=model_path,
        device="CPU",
        intra_op_threads=4,
    )
    out_dir = tmp_path / "kim_out"
    result = separator.separate(
        input_wav,
        out_dir,
        save_instrumental=True,
        max_duration_sec=5.0,
    )

    expected_samples = round(5.0 * sr)
    assert result.vocals_path == out_dir / "vocals.wav"
    assert result.instrumental_path == out_dir / "instrumental.wav"
    assert result.vocals_path.is_file()
    assert result.instrumental_path.is_file()
    assert result.sample_rate == sr
    assert result.duration_sec == pytest.approx(5.0, abs=1e-3)
    assert result.engine == "mdx_vocal_sep"
    assert result.provider == "CPUExecutionProvider"
    assert result.chunk_count == 1

    vocals_data, vocals_sr = sf.read(str(result.vocals_path), dtype="float32", always_2d=True)
    inst_data, inst_sr = sf.read(str(result.instrumental_path), dtype="float32", always_2d=True)
    assert vocals_sr == sr
    assert inst_sr == sr
    assert vocals_data.shape == (expected_samples, 2)
    assert inst_data.shape == (expected_samples, 2)
    assert bool(np.all(np.isfinite(vocals_data)))
    assert bool(np.all(np.isfinite(inst_data)))
    assert float(np.max(np.abs(vocals_data))) > 1e-4
    assert float(np.max(np.abs(inst_data))) > 1e-4
