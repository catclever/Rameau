"""Lightweight MDX-Net ONNX vocal separator adapter (docs/design.md §2.1).

Target runtime: ONNX Runtime (CPU or OpenVINO Execution Provider) running Kim_Vocal_2
or compatible 2-stem MDX-Net ONNX weights without PyTorch. All heavy DSP/ML imports
(`numpy`, `scipy`, `librosa`, `soundfile`, `soxr`, `onnxruntime`) remain lazy inside
functions/methods so core API imports stay instant without optional audio extras.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rameau.engines import EngineInfo, EngineNotInstalledError
from rameau.services.audio_io import normalize_to_wav

ENGINE_INFO = EngineInfo(
    name="mdx_vocal_sep",
    target_device="CPU / OpenVINO EP (ONNX Runtime)",
    design_section="docs/design.md §2.1",
    extra_group="audio",
)


def _import_numpy() -> Any:
    """Lazily import numpy or raise EngineNotInstalledError."""
    try:
        import numpy as np
    except ImportError as exc:
        raise EngineNotInstalledError(
            "numpy is not installed. Install optional 'audio' extra (`uv sync --extra audio`)."
        ) from exc
    return np


def _import_librosa() -> Any:
    """Lazily import librosa or raise EngineNotInstalledError."""
    try:
        import librosa
    except ImportError as exc:
        raise EngineNotInstalledError(
            "librosa is not installed. Install optional 'audio' extra (`uv sync --extra audio`)."
        ) from exc
    return librosa


def _import_soundfile() -> Any:
    """Lazily import soundfile or raise EngineNotInstalledError."""
    try:
        import soundfile as sf
    except ImportError as exc:
        raise EngineNotInstalledError(
            "soundfile is not installed. Install optional 'audio' extra (`uv sync --extra audio`)."
        ) from exc
    return sf


@dataclass(frozen=True, slots=True)
class MdxModelConfig:
    """STFT and chunking parameters for an MDX-Net ONNX model (default: Kim_Vocal_2)."""

    n_fft: int = 7680
    hop_length: int = 1024
    dim_f: int = 3072
    dim_t: int = 256
    compensate: float = 1.009
    sample_rate: int = 44100

    def __post_init__(self) -> None:
        if self.n_fft <= 0 or self.n_fft % 2 != 0:
            raise ValueError(f"n_fft must be a positive even integer, got {self.n_fft!r}")
        if self.hop_length <= 0:
            raise ValueError(f"hop_length must be positive, got {self.hop_length!r}")
        if self.dim_f <= 0 or self.dim_f > self.n_bins:
            raise ValueError(f"dim_f must be in [1, {self.n_bins}], got {self.dim_f!r}")
        if self.dim_t < 2:
            raise ValueError(f"dim_t must be >= 2, got {self.dim_t!r}")
        if not math.isfinite(self.compensate) or self.compensate <= 0.0:
            raise ValueError(f"compensate must be finite and positive, got {self.compensate!r}")
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate!r}")
        if self.gen_size <= 0:
            raise ValueError(
                f"gen_size must be positive (got {self.gen_size}; "
                f"chunk_size={self.chunk_size}, trim={self.trim})"
            )

    @property
    def chunk_size(self) -> int:
        """Number of audio samples per STFT chunk (`hop_length * (dim_t - 1)`)."""
        return self.hop_length * (self.dim_t - 1)

    @property
    def trim(self) -> int:
        """Samples trimmed from each edge of every separated chunk (`n_fft // 2`)."""
        return self.n_fft // 2

    @property
    def gen_size(self) -> int:
        """Net valid samples produced per chunk (`chunk_size - 2 * trim`)."""
        return self.chunk_size - 2 * self.trim

    @property
    def n_bins(self) -> int:
        """Total positive STFT frequency bins (`n_fft // 2 + 1`)."""
        return self.n_fft // 2 + 1


@dataclass(frozen=True, slots=True)
class VocalSeparationResult:
    """Output paths and execution metadata from MDX-Net ONNX vocal separation."""

    vocals_path: Path
    instrumental_path: Path | None
    duration_sec: float
    sample_rate: int
    engine: str
    provider: str
    chunk_count: int


class MdxVocalSeparator:
    """Lazy ONNX Runtime adapter for lightweight MDX-Net 2-stem vocal separation."""

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        model_config: MdxModelConfig | None = None,
        device: str = "CPU",
        intra_op_threads: int = 4,
    ) -> None:
        if intra_op_threads <= 0:
            raise ValueError(f"intra_op_threads must be positive, got {intra_op_threads!r}")

        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.model_config: MdxModelConfig = (
            model_config if model_config is not None else MdxModelConfig()
        )
        self.device = device
        self.intra_op_threads = intra_op_threads
        self._session: Any | None = None
        self._provider_name: str | None = None
        self._window: Any | None = None

    def _get_window(self) -> Any:
        """Lazily build and cache the periodic Hann STFT/ISTFT window."""
        if self._window is not None:
            return self._window

        np = _import_numpy()
        try:
            from scipy.signal.windows import hann
        except ImportError as exc:
            raise EngineNotInstalledError(
                "scipy is not installed. Install optional 'audio' extra (`uv sync --extra audio`)."
            ) from exc

        self._window = hann(self.model_config.n_fft, sym=False).astype(np.float32)
        return self._window

    def _get_session(self) -> tuple[Any, str]:
        """Lazily initialize and cache the ONNX Runtime inference session."""
        if self._session is not None and self._provider_name is not None:
            return self._session, self._provider_name

        if self.model_path is None or not self.model_path.is_file():
            raise EngineNotInstalledError(
                f"MDX vocal separator ONNX model file not found: {self.model_path}"
            )

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise EngineNotInstalledError(
                "onnxruntime is not installed. Install optional 'audio' extra "
                "(`uv sync --extra audio`)."
            ) from exc

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = self.intra_op_threads
        sess_options.inter_op_num_threads = 1
        # Disable ONNX Runtime's CPU memory arena and pattern planner so large
        # MDX-Net UNet activation buffers are returned to the OS immediately
        # instead of staying pinned (~2.4 GiB idle RSS -> ~98 MiB).
        sess_options.enable_cpu_mem_arena = False
        sess_options.enable_mem_pattern = False

        available = set(ort.get_available_providers())
        wants_openvino = self.device.upper() in {"GPU", "AUTO", "OPENVINO"}
        if wants_openvino and "OpenVINOExecutionProvider" in available:
            providers = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=providers,
        )
        active = session.get_providers()
        provider_name = active[0] if active else providers[0]
        self._session = session
        self._provider_name = provider_name
        return session, provider_name

    def close(self) -> None:
        """Release the cached ONNX Runtime session and window buffers."""
        self._session = None
        self._provider_name = None
        self._window = None

    def _load_stereo_audio(self, audio_path: Path) -> Any:
        """Load audio as `(2, N)` `float32` stereo resampled to `model_config.sample_rate`."""
        np = _import_numpy()
        sf = _import_soundfile()
        path = Path(audio_path)
        target_sr = self.model_config.sample_rate

        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        except (RuntimeError, OSError):
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_wav = Path(tmp_dir) / "normalized_stereo.wav"
                normalize_to_wav(
                    path,
                    tmp_wav,
                    sample_rate=target_sr,
                    channels=2,
                )
                data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)

        arr = np.asarray(data, dtype=np.float32).T
        if arr.shape[0] == 1:
            arr = np.repeat(arr, 2, axis=0)
        elif arr.shape[0] > 2:
            arr = arr[:2, :]

        if arr.shape[1] == 0:
            return np.empty((2, 0), dtype=np.float32)

        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if sr != target_sr:
            try:
                import soxr

                ch_l = soxr.resample(arr[0], sr, target_sr)
                ch_r = soxr.resample(arr[1], sr, target_sr)
            except ImportError:
                librosa = _import_librosa()
                ch_l = librosa.resample(arr[0], orig_sr=sr, target_sr=target_sr)
                ch_r = librosa.resample(arr[1], orig_sr=sr, target_sr=target_sr)
            arr = np.stack((ch_l, ch_r), axis=0).astype(np.float32, copy=False)

        return np.ascontiguousarray(arr, dtype=np.float32)

    def stft_pack(self, chunk_2xl: Any) -> Any:
        """Transform a `(2, chunk_size)` stereo chunk into `(1, 4, dim_f, dim_t)` `float32`."""
        np = _import_numpy()
        librosa = _import_librosa()
        window = self._get_window()
        cfg = self.model_config

        arr = np.asarray(chunk_2xl, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != 2:
            raise ValueError(
                f"Expected stereo waveform of shape (2, L), got shape {arr.shape}"
            )

        spec_l = librosa.stft(
            arr[0],
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.n_fft,
            window=window,
            center=True,
        )
        spec_r = librosa.stft(
            arr[1],
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.n_fft,
            window=window,
            center=True,
        )

        packed = np.zeros((1, 4, cfg.dim_f, cfg.dim_t), dtype=np.float32)
        f_copy = min(cfg.dim_f, spec_l.shape[0])
        t_copy = min(cfg.dim_t, spec_l.shape[1])
        packed[0, 0, :f_copy, :t_copy] = spec_l.real[:f_copy, :t_copy]
        packed[0, 1, :f_copy, :t_copy] = spec_l.imag[:f_copy, :t_copy]
        packed[0, 2, :f_copy, :t_copy] = spec_r.real[:f_copy, :t_copy]
        packed[0, 3, :f_copy, :t_copy] = spec_r.imag[:f_copy, :t_copy]
        return packed

    def istft_unpack(self, spec_1x4xfxt: Any, *, length: int | None = None) -> Any:
        """Invert a `(1, 4, dim_f, dim_t)` spectrogram tensor back to `(2, length)` `float32`."""
        np = _import_numpy()
        librosa = _import_librosa()
        window = self._get_window()
        cfg = self.model_config

        arr = np.asarray(spec_1x4xfxt, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[1] != 4:
            raise ValueError(
                f"Expected packed spectrogram of shape (1, 4, F, T), got shape {arr.shape}"
            )

        target_len = cfg.chunk_size if length is None else length
        if target_len < 0:
            raise ValueError(f"length must be non-negative, got {target_len!r}")
        if target_len == 0:
            return np.empty((2, 0), dtype=np.float32)

        t_frames = arr.shape[3]
        f_copy = min(cfg.dim_f, arr.shape[2], cfg.n_bins)

        spec_l = np.zeros((cfg.n_bins, t_frames), dtype=np.complex64)
        spec_r = np.zeros((cfg.n_bins, t_frames), dtype=np.complex64)
        spec_l.real[:f_copy, :] = arr[0, 0, :f_copy, :]
        spec_l.imag[:f_copy, :] = arr[0, 1, :f_copy, :]
        spec_r.real[:f_copy, :] = arr[0, 2, :f_copy, :]
        spec_r.imag[:f_copy, :] = arr[0, 3, :f_copy, :]

        wav_l = librosa.istft(
            spec_l,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.n_fft,
            window=window,
            center=True,
            length=target_len,
        )
        wav_r = librosa.istft(
            spec_r,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.n_fft,
            window=window,
            center=True,
            length=target_len,
        )
        return np.stack((wav_l, wav_r), axis=0).astype(np.float32, copy=False)

    def separate(
        self,
        audio_path: Path,
        output_dir: Path,
        *,
        vocals_filename: str = "vocals.wav",
        instrumental_filename: str = "instrumental.wav",
        save_instrumental: bool = True,
        max_duration_sec: float | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> VocalSeparationResult:
        """Separate vocals (and optionally instrumental) from an audio file into WAV stems."""
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if max_duration_sec is not None and (
            not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0
        ):
            raise ValueError(
                f"max_duration_sec must be finite and positive, got {max_duration_sec!r}"
            )

        session, provider_name = self._get_session()
        np = _import_numpy()
        sf = _import_soundfile()
        cfg = self.model_config

        mix = self._load_stereo_audio(path)
        if max_duration_sec is not None:
            max_samples = round(max_duration_sec * cfg.sample_rate)
            if max_samples < mix.shape[1]:
                mix = mix[:, :max_samples]

        n_samples = mix.shape[1]
        if n_samples == 0:
            vocals = np.empty((2, 0), dtype=np.float32)
            chunk_count = 0
        else:
            trim = cfg.trim
            gen_size = cfg.gen_size
            chunk_size = cfg.chunk_size
            chunk_count = math.ceil(n_samples / gen_size)
            total_gen = chunk_count * gen_size
            pad_tail = total_gen - n_samples

            padded = np.pad(
                mix,
                ((0, 0), (trim, pad_tail + trim)),
                mode="constant",
            )
            input_name = session.get_inputs()[0].name
            output_name = session.get_outputs()[0].name
            compensate = np.float32(cfg.compensate)

            vocals_buf = np.empty((2, total_gen), dtype=np.float32)
            for idx in range(chunk_count):
                start = idx * gen_size
                chunk = padded[:, start : start + chunk_size]
                spec_in = self.stft_pack(chunk)
                outputs = session.run([output_name], {input_name: spec_in})
                spec_out = np.asarray(outputs[0], dtype=np.float32)
                if spec_out.ndim != 4 or spec_out.shape[:2] != (1, 4):
                    raise RuntimeError(
                        f"Unexpected MDX ONNX output shape {spec_out.shape}; "
                        f"expected (1, 4, {cfg.dim_f}, {cfg.dim_t})"
                    )
                chunk_wav = self.istft_unpack(spec_out, length=chunk_size)
                if cfg.compensate != 1.0:
                    chunk_wav = chunk_wav * compensate
                vocals_buf[:, start : start + gen_size] = chunk_wav[:, trim : trim + gen_size]
                if progress_cb is not None:
                    progress_cb(idx + 1, chunk_count)

            vocals = np.clip(vocals_buf[:, :n_samples], -1.0, 1.0).astype(
                np.float32,
                copy=False,
            )

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        vocals_path = out_dir / vocals_filename
        sf.write(str(vocals_path), vocals.T, cfg.sample_rate, subtype="PCM_16")

        instrumental_path: Path | None = None
        if save_instrumental:
            instrumental_path = out_dir / instrumental_filename
            instrumental = np.clip(mix - vocals, -1.0, 1.0).astype(np.float32, copy=False)
            sf.write(str(instrumental_path), instrumental.T, cfg.sample_rate, subtype="PCM_16")

        return VocalSeparationResult(
            vocals_path=vocals_path,
            instrumental_path=instrumental_path,
            duration_sec=float(n_samples) / float(cfg.sample_rate),
            sample_rate=cfg.sample_rate,
            engine=ENGINE_INFO.name,
            provider=provider_name,
            chunk_count=chunk_count,
        )
