"""CREPE ONNX continuous pitch contour tracker adapter (docs/design.md §2.4).

Target runtime: lightweight ONNX Runtime (CPU or OpenVINO Execution Provider) with
a `librosa.pyin` fallback when CREPE ONNX weights or `onnxruntime` are unavailable.
Heavy imports (`numpy`, `onnxruntime`, `soundfile`, `soxr`, `librosa`) remain lazy
inside functions/methods so core API imports stay instant without audio extras.
"""

from __future__ import annotations

import importlib.util
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rameau.engines import EngineInfo, EngineNotInstalledError
from rameau.services.audio_io import normalize_to_wav
from rameau.services.music_theory import SHARP_PITCH_NAMES

ENGINE_INFO = EngineInfo(
    name="crepe",
    target_device="CPU / GPU (ONNX Runtime / OpenVINO EP + librosa pyin fallback)",
    design_section="docs/design.md §2.4",
    extra_group="audio",
)

PitchBackend = Literal["auto", "crepe_onnx", "pyin"]

_CREPE_SAMPLE_RATE = 16000
_CREPE_FRAME_LENGTH = 1024
_CREPE_PAD = 512
_CREPE_NUM_BINS = 360
_CREPE_CENTS_PER_BIN = 20.0
_CREPE_CENTS_OFFSET = 1997.3794084376111
_PYIN_FMIN_HZ = 65.41
_PYIN_FMAX_HZ = 1046.5
_PYIN_FRAME_LENGTH = 2048


def hz_to_midi(f0_hz: float) -> float:
    """Convert a positive frequency in Hz to a continuous MIDI note number."""
    if not math.isfinite(f0_hz) or f0_hz <= 0.0:
        raise ValueError(f"Frequency must be finite and > 0, got {f0_hz!r}")
    return 69.0 + 12.0 * math.log2(f0_hz / 440.0)


def midi_to_hz(midi: float) -> float:
    """Convert a MIDI note number to frequency in Hz."""
    if not math.isfinite(midi):
        raise ValueError(f"MIDI note must be finite, got {midi!r}")
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def midi_to_note_name(midi: float) -> str:
    """Convert a MIDI note number to its nearest scientific pitch name (e.g. 60 -> 'C4')."""
    if not math.isfinite(midi):
        raise ValueError(f"MIDI note must be finite, got {midi!r}")
    note_int = round(midi)
    octave = (note_int // 12) - 1
    pitch_class = note_int % 12
    return f"{SHARP_PITCH_NAMES[pitch_class]}{octave}"


def _import_numpy() -> Any:
    """Lazily import numpy or raise EngineNotInstalledError."""
    try:
        import numpy as np
    except ImportError as exc:
        raise EngineNotInstalledError(
            "numpy is not installed. Install optional 'audio' extra (`uv sync --extra audio`)."
        ) from exc
    return np


def save_pitch_contour(path: Path, contour: Any) -> Path:
    """Validate an `(N, 3)` pitch contour `[time_sec, f0_hz, confidence]` and save as `.npy`."""
    np = _import_numpy()
    arr = np.asarray(contour, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            f"Expected pitch contour with 2D shape (N, 3), got shape {arr.shape}"
        )

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        np.save(handle, arr)
    return target


def load_pitch_contour(path: Path) -> Any:
    """Load and validate an `(N, 3)` `float32` pitch contour `.npy` file."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Pitch contour file not found: {target}")

    np = _import_numpy()
    arr = np.load(target, allow_pickle=False)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            f"Corrupt pitch contour in '{target}': expected shape (N, 3), got {arr.shape}"
        )
    return arr.astype(np.float32, copy=False)


@dataclass(frozen=True, slots=True)
class PitchContourResult:
    """Persisted continuous frequency contour extracted from audio."""

    npy_path: Path
    hop_ms: float
    frame_count: int
    voiced_frame_count: int
    duration_sec: float
    engine: str
    provider: str


class CrepePitchTracker:
    """Lazy adapter for high-rate continuous frequency (f0) tracking."""

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        device: str = "CPU",
        hop_ms: float = 10.0,
        confidence_threshold: float = 0.5,
        silence_rms_threshold: float = 1e-4,
        batch_size: int = 256,
        intra_op_threads: int = 4,
    ) -> None:
        if hop_ms <= 0.0:
            raise ValueError(f"hop_ms must be positive, got {hop_ms!r}")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError(
                f"confidence_threshold must be in [0.0, 1.0], got {confidence_threshold!r}"
            )
        if silence_rms_threshold < 0.0:
            raise ValueError(
                f"silence_rms_threshold must be non-negative, got {silence_rms_threshold!r}"
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size!r}")
        if intra_op_threads <= 0:
            raise ValueError(f"intra_op_threads must be positive, got {intra_op_threads!r}")

        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.device = device
        self.hop_ms = float(hop_ms)
        self.confidence_threshold = float(confidence_threshold)
        self.silence_rms_threshold = float(silence_rms_threshold)
        self.batch_size = int(batch_size)
        self.intra_op_threads = int(intra_op_threads)
        self._session: Any | None = None
        self._provider_name: str | None = None

    def _hop_length(self) -> int:
        return max(1, round(_CREPE_SAMPLE_RATE * self.hop_ms / 1000.0))

    def _can_use_crepe_onnx(self) -> bool:
        return (
            self.model_path is not None
            and self.model_path.is_file()
            and importlib.util.find_spec("onnxruntime") is not None
        )

    def _get_onnx_session(self) -> tuple[Any, str]:
        if self._session is not None and self._provider_name is not None:
            return self._session, self._provider_name

        if self.model_path is None or not self.model_path.is_file():
            raise EngineNotInstalledError(
                f"CREPE ONNX model file not found: {self.model_path}"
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

        available = set(ort.get_available_providers())
        if self.device.upper() == "GPU" and "OpenVINOExecutionProvider" in available:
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

    def _load_mono_16k(self, audio_path: Path) -> Any:
        """Load audio as a 1D `float32` mono signal resampled to 16 kHz."""
        np = _import_numpy()
        path = Path(audio_path)

        y: Any
        sr: int
        try:
            import soundfile as sf
        except ImportError:
            sf = None

        if sf is not None:
            try:
                y, sr = sf.read(str(path), dtype="float32", always_2d=False)
            except (RuntimeError, OSError):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_wav = Path(tmp_dir) / "normalized_16k.wav"
                    normalize_to_wav(
                        path,
                        tmp_wav,
                        sample_rate=_CREPE_SAMPLE_RATE,
                        channels=1,
                    )
                    y, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
        else:
            try:
                import librosa
            except ImportError as exc:
                raise EngineNotInstalledError(
                    "soundfile/librosa are not installed. Install optional 'audio' extra "
                    "(`uv sync --extra audio`)."
                ) from exc
            y, sr = librosa.load(str(path), sr=_CREPE_SAMPLE_RATE, mono=True)

        arr = np.asarray(y, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if arr.size == 0:
            return np.empty(0, dtype=np.float32)

        sr_int = int(sr)
        if sr_int != _CREPE_SAMPLE_RATE:
            try:
                import soxr

                arr = soxr.resample(arr, sr_int, _CREPE_SAMPLE_RATE)
            except ImportError:
                try:
                    import librosa
                except ImportError as exc:
                    raise EngineNotInstalledError(
                        "Resampling requires 'soxr' or 'librosa'. Install optional 'audio' "
                        "extra (`uv sync --extra audio`)."
                    ) from exc
                arr = librosa.resample(arr, orig_sr=sr_int, target_sr=_CREPE_SAMPLE_RATE)
            arr = np.asarray(arr, dtype=np.float32)

        return arr

    def _run_crepe_onnx(self, y_16k: Any) -> tuple[Any, str]:
        """Run batched CREPE ONNX inference and 360-bin local weighted decoding."""
        np = _import_numpy()
        session, provider_name = self._get_onnx_session()

        if y_16k.size == 0:
            return np.empty((0, 3), dtype=np.float32), provider_name

        hop_length = self._hop_length()
        padded = np.pad(y_16k, (_CREPE_PAD, _CREPE_PAD), mode="constant")
        windows = np.lib.stride_tricks.sliding_window_view(
            padded,
            _CREPE_FRAME_LENGTH,
        )[::hop_length]
        frames = np.array(windows, dtype=np.float32, copy=True)
        n_frames = int(frames.shape[0])

        rms = np.sqrt(np.mean(frames * frames, axis=1))
        silent_mask = rms < self.silence_rms_threshold
        non_silent = ~silent_mask

        times_sec = np.arange(n_frames, dtype=np.float32) * np.float32(
            hop_length / float(_CREPE_SAMPLE_RATE)
        )
        f0_hz = np.zeros(n_frames, dtype=np.float32)
        confidence = np.zeros(n_frames, dtype=np.float32)

        if np.any(non_silent):
            active_frames = frames[non_silent]
            mean = np.mean(active_frames, axis=1, keepdims=True)
            active_frames = active_frames - mean
            std = np.std(active_frames, axis=1, keepdims=True)
            std = np.maximum(std, 1e-8)
            active_frames = active_frames / std

            input_name = session.get_inputs()[0].name
            output_name = session.get_outputs()[0].name

            salience_batches: list[Any] = []
            num_active = int(active_frames.shape[0])
            for start in range(0, num_active, self.batch_size):
                batch = np.ascontiguousarray(
                    active_frames[start : start + self.batch_size],
                    dtype=np.float32,
                )
                outputs = session.run([output_name], {input_name: batch})
                salience_batches.append(np.asarray(outputs[0], dtype=np.float32))

            salience = np.concatenate(salience_batches, axis=0)
            if salience.ndim != 2 or salience.shape[1] != _CREPE_NUM_BINS:
                raise RuntimeError(
                    f"Unexpected CREPE ONNX output shape {salience.shape}; "
                    f"expected (N, {_CREPE_NUM_BINS})"
                )

            cents_mapping = (
                np.arange(_CREPE_NUM_BINS, dtype=np.float32) * _CREPE_CENTS_PER_BIN
                + _CREPE_CENTS_OFFSET
            )
            peaks = np.argmax(salience, axis=1)
            conf_active = salience[np.arange(num_active), peaks]

            # Local weighted average across [max(0, peak - 4) : min(360, peak + 5)].
            salience_pad = np.pad(salience, ((0, 0), (4, 4)), mode="constant")
            cents_pad = np.pad(cents_mapping, (4, 4), mode="constant")
            offsets = np.arange(9, dtype=np.int64)
            window_indices = peaks[:, None] + offsets[None, :]

            local_weights = np.clip(
                np.take_along_axis(salience_pad, window_indices, axis=1),
                0.0,
                None,
            )
            local_cents = cents_pad[window_indices]
            weight_sum = np.sum(local_weights, axis=1)
            safe_sum = np.where(weight_sum > 0.0, weight_sum, 1.0)
            cents = np.where(
                weight_sum > 0.0,
                np.sum(local_weights * local_cents, axis=1) / safe_sum,
                cents_mapping[peaks],
            )
            f0_active = 10.0 * np.power(2.0, cents / 1200.0)
            f0_active = np.where(
                conf_active >= self.confidence_threshold,
                f0_active,
                0.0,
            )

            f0_hz[non_silent] = f0_active.astype(np.float32)
            confidence[non_silent] = conf_active.astype(np.float32)

        contour = np.column_stack((times_sec, f0_hz, confidence)).astype(np.float32)
        return contour, provider_name

    def _run_pyin(self, y_16k: Any) -> Any:
        """Fallback f0 estimation using `librosa.pyin` over vocal range (C2–C6)."""
        np = _import_numpy()
        try:
            import librosa
        except ImportError as exc:
            raise EngineNotInstalledError(
                "librosa is not installed and CREPE ONNX is unavailable. Install optional "
                "'audio' extra (`uv sync --extra audio`)."
            ) from exc

        if y_16k.size == 0:
            return np.empty((0, 3), dtype=np.float32)

        hop_length = self._hop_length()
        f0, voiced_flag, voiced_prob = librosa.pyin(
            y_16k,
            fmin=_PYIN_FMIN_HZ,
            fmax=_PYIN_FMAX_HZ,
            sr=_CREPE_SAMPLE_RATE,
            frame_length=_PYIN_FRAME_LENGTH,
            hop_length=hop_length,
        )

        f0_arr = np.nan_to_num(
            np.asarray(f0, dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        conf_arr = np.clip(
            np.nan_to_num(
                np.asarray(voiced_prob, dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
            0.0,
            1.0,
        )
        voiced_arr = np.asarray(voiced_flag, dtype=bool)
        n_frames = int(f0_arr.shape[0])

        # Compute aligned centered-frame RMS to gate silent frames consistently.
        half_win = _PYIN_FRAME_LENGTH // 2
        padded = np.pad(y_16k, (half_win, half_win), mode="constant")
        rms_windows = np.lib.stride_tricks.sliding_window_view(
            padded,
            _PYIN_FRAME_LENGTH,
        )[::hop_length][:n_frames]
        rms = np.sqrt(np.mean(rms_windows * rms_windows, axis=1))
        if rms.shape[0] < n_frames:
            rms = np.pad(rms, (0, n_frames - rms.shape[0]), mode="edge")

        silent_mask = rms < self.silence_rms_threshold
        f0_arr[silent_mask] = 0.0
        conf_arr[silent_mask] = 0.0

        unvoiced_mask = (~voiced_arr) | (conf_arr < self.confidence_threshold) | (f0_arr <= 0.0)
        f0_arr[unvoiced_mask] = 0.0

        times_sec = np.arange(n_frames, dtype=np.float32) * np.float32(
            hop_length / float(_CREPE_SAMPLE_RATE)
        )
        return np.column_stack((times_sec, f0_arr, conf_arr)).astype(np.float32)

    def extract_contour(
        self,
        audio_path: Path,
        *,
        backend: PitchBackend = "auto",
    ) -> tuple[Any, str, str, float]:
        """Extract an `(N, 3)` pitch contour `[time_sec, f0_hz, confidence]` from audio.

        Returns `(contour_nx3, engine_name, provider_name, duration_sec)`.
        """
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if backend not in {"auto", "crepe_onnx", "pyin"}:
            raise ValueError(
                f"Unsupported pitch tracking backend '{backend}'. "
                "Expected 'auto', 'crepe_onnx', or 'pyin'."
            )

        y_16k = self._load_mono_16k(path)
        duration_sec = float(y_16k.size) / float(_CREPE_SAMPLE_RATE)

        if backend == "crepe_onnx":
            contour, provider = self._run_crepe_onnx(y_16k)
            return contour, "crepe_onnx", provider, duration_sec
        if backend == "pyin":
            contour = self._run_pyin(y_16k)
            return contour, "pyin", "CPU", duration_sec

        if self._can_use_crepe_onnx():
            try:
                contour, provider = self._run_crepe_onnx(y_16k)
                return contour, "crepe_onnx", provider, duration_sec
            except EngineNotInstalledError:
                pass

        contour = self._run_pyin(y_16k)
        return contour, "pyin", "CPU", duration_sec

    def track(
        self,
        audio_path: Path,
        output_npy_path: Path,
        *,
        backend: PitchBackend = "auto",
    ) -> PitchContourResult:
        """Extract continuous f0 contour, persist as `.npy`, and return summary metadata."""
        contour, engine, provider, duration_sec = self.extract_contour(
            audio_path,
            backend=backend,
        )
        saved_path = save_pitch_contour(output_npy_path, contour)
        frame_count = int(contour.shape[0])
        voiced_frame_count = int((contour[:, 1] > 0.0).sum()) if frame_count > 0 else 0
        return PitchContourResult(
            npy_path=saved_path,
            hop_ms=self.hop_ms,
            frame_count=frame_count,
            voiced_frame_count=voiced_frame_count,
            duration_sec=duration_sec,
            engine=engine,
            provider=provider,
        )
