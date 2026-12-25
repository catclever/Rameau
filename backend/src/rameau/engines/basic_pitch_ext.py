"""Basic Pitch ONNX polyphonic transcription and Skyline melody extraction (docs/design.md §2.3).

Target runtime: lightweight ONNX Runtime (CPU / optional OpenVINO EP) using Spotify's
`basic_pitch_nmp.onnx` model with zero PyTorch/TensorFlow/basic-pitch package dependency.
Heavy imports (`numpy`, `onnxruntime`, `soundfile`, `soxr`, `librosa`) remain lazy inside
methods so API/worker startup stays fast and memory-frugal.
"""

from __future__ import annotations

import gc
import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rameau.engines import EngineInfo, EngineNotInstalledError
from rameau.engines.quantizer import NoteEvent
from rameau.services.audio_io import normalize_to_wav

ENGINE_INFO = EngineInfo(
    name="basic_pitch",
    target_device="CPU / GPU (ONNX Runtime / OpenVINO EP)",
    design_section="docs/design.md §2.3",
    extra_group="openvino",
)

BASIC_PITCH_SAMPLE_RATE = 22050
AUDIO_N_SAMPLES = 43844
FFT_HOP = 256
ANNOT_N_FRAMES = 172
N_OVERLAPPING_FRAMES = 30
OVERLAP_LEN = N_OVERLAPPING_FRAMES * FFT_HOP  # 7680
HOP_SIZE = AUDIO_N_SAMPLES - OVERLAP_LEN  # 36164
MIDI_OFFSET = 21
N_FREQ_BINS_NOTES = 88
FRAME_DURATION_SEC = FFT_HOP / BASIC_PITCH_SAMPLE_RATE

INPUT_NAME = "serving_default_input_2:0"
ONSET_OUTPUT_NAME = "StatefulPartitionedCall:2"
NOTE_OUTPUT_NAME = "StatefulPartitionedCall:1"
CONTOUR_OUTPUT_NAME = "StatefulPartitionedCall:0"

_DEFAULT_BATCH_SIZE = 8
_MAX_DIP_FRAMES = 2
_MIN_ONSET_SPACING_FRAMES = 3
_GHOST_AMP_RATIO = 0.35
_MIN_NOTE_AMP = 0.05
_DECAY_PROMINENCE_RATIO = 0.55
_STUTTER_MAX_GAP_SEC = 0.06
_STUTTER_MAX_DUR_SEC = 0.14
_MIN_SKYLINE_DUR_SEC = 0.09
_MIN_SKYLINE_BEATS = 0.20

QuantizedNote = NoteEvent


@dataclass(frozen=True, slots=True)
class MelodyResult:
    """Output artifact produced by Basic Pitch transcription."""

    midi_path: Path
    note_count: int


@dataclass(frozen=True, slots=True)
class PolyphonicNote:
    """A decoded polyphonic instrumental note event from Basic Pitch posteriors."""

    start_sec: float
    end_sec: float
    midi: int
    amplitude: float


def _import_numpy() -> Any:
    """Lazily import numpy or raise EngineNotInstalledError."""
    try:
        import numpy as np
    except ImportError as exc:
        raise EngineNotInstalledError(
            "numpy is not installed. Install optional 'audio' extra (`uv sync --extra audio`)."
        ) from exc
    return np


def _load_mono_22k(audio_path: Path) -> Any:
    """Load audio as a 1D `float32` mono signal resampled to 22050 Hz."""
    np = _import_numpy()
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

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
                tmp_wav = Path(tmp_dir) / "normalized_22k.wav"
                normalize_to_wav(
                    path,
                    tmp_wav,
                    sample_rate=BASIC_PITCH_SAMPLE_RATE,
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
        y, sr = librosa.load(
            str(path),
            sr=BASIC_PITCH_SAMPLE_RATE,
            mono=True,
            dtype=np.float32,
        )

    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)

    sr_int = int(sr)
    if sr_int != BASIC_PITCH_SAMPLE_RATE:
        try:
            import soxr

            arr = soxr.resample(arr, sr_int, BASIC_PITCH_SAMPLE_RATE)
        except ImportError:
            try:
                import librosa
            except ImportError as exc:
                raise EngineNotInstalledError(
                    "Resampling requires 'soxr' or 'librosa'. Install optional 'audio' "
                    "extra (`uv sync --extra audio`)."
                ) from exc
            arr = librosa.resample(arr, orig_sr=sr_int, target_sr=BASIC_PITCH_SAMPLE_RATE)
        arr = np.asarray(arr, dtype=np.float32)

    return arr


def decode_polyphonic_notes(
    note_probs: Any,
    onset_probs: Any,
    *,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    min_note_len_sec: float = 0.10,
    min_midi: int = 36,
    max_midi: int = 96,
) -> list[PolyphonicNote]:
    """Decode polyphonic notes from Basic Pitch `(note_probs, onset_probs)` posteriors.

    Uses onset local maxima + sustained frame activation with brief 1-2 frame dip tolerance,
    splits on repeated same-pitch onsets, and discards notes shorter than `min_note_len_sec`.
    """
    np = _import_numpy()
    notes_arr = np.asarray(note_probs, dtype=np.float32)
    onsets_arr = np.asarray(onset_probs, dtype=np.float32)

    if notes_arr.ndim != 2 or onsets_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D (T, 88) posterior matrices, got {notes_arr.shape} and {onsets_arr.shape}"
        )
    if notes_arr.shape != onsets_arr.shape or notes_arr.shape[1] != N_FREQ_BINS_NOTES:
        raise ValueError(
            f"Posterior shape mismatch: note={notes_arr.shape}, onset={onsets_arr.shape}"
        )

    n_frames = int(notes_arr.shape[0])
    if n_frames == 0:
        return []

    decoded: list[PolyphonicNote] = []
    min_bin = max(0, int(min_midi) - MIDI_OFFSET)
    max_bin = min(N_FREQ_BINS_NOTES - 1, int(max_midi) - MIDI_OFFSET)

    for pitch_bin in range(min_bin, max_bin + 1):
        midi = MIDI_OFFSET + pitch_bin
        col_onset = onsets_arr[:, pitch_bin]
        col_note = notes_arr[:, pitch_bin]

        # 1. Detect onset local maxima above threshold with a minimum refractory spacing.
        raw_peaks: list[int] = []
        for t in range(n_frames):
            val = float(col_onset[t])
            if val < onset_threshold:
                continue
            left_ok = t == 0 or val >= float(col_onset[t - 1])
            right_ok = t == n_frames - 1 or val >= float(col_onset[t + 1])
            if left_ok and right_ok:
                if raw_peaks and (t - raw_peaks[-1]) < _MIN_ONSET_SPACING_FRAMES:
                    if val > float(col_onset[raw_peaks[-1]]):
                        raw_peaks[-1] = t
                else:
                    raw_peaks.append(t)

        # Keep onset peaks supported by frame activation at or immediately adjacent to the peak.
        onset_peaks: list[int] = []
        for t_on in raw_peaks:
            has_activation = (
                float(col_note[t_on]) >= frame_threshold
                or (t_on + 1 < n_frames and float(col_note[t_on + 1]) >= frame_threshold)
                or (t_on > 0 and float(col_note[t_on - 1]) >= frame_threshold)
            )
            if has_activation:
                onset_peaks.append(t_on)

        if not onset_peaks:
            continue

        # 2. Trace sustained activation from each onset peak, splitting at the next same-pitch onset.
        prev_note_end = 0
        for idx, t_on in enumerate(onset_peaks):
            next_onset = onset_peaks[idx + 1] if idx + 1 < len(onset_peaks) else n_frames

            # Allow up to 2 pre-peak active frames if the note envelope leads the onset peak.
            t_start = t_on
            back_steps = 0
            while (
                t_start > prev_note_end
                and back_steps < 2
                and float(col_note[t_start - 1]) >= frame_threshold
            ):
                t_start -= 1
                back_steps += 1

            last_active = t_on if float(col_note[t_on]) >= frame_threshold else t_start
            if (
                t_on + 1 < next_onset
                and float(col_note[t_on]) < frame_threshold
                and float(col_note[t_on + 1]) >= frame_threshold
            ):
                last_active = t_on + 1

            dip_count = 0
            for t in range(t_on, next_onset):
                if float(col_note[t]) >= frame_threshold:
                    last_active = t
                    dip_count = 0
                elif t > t_on:
                    dip_count += 1
                    if dip_count > _MAX_DIP_FRAMES:
                        break

            t_end = max(t_start + 1, min(next_onset, last_active + 1))
            prev_note_end = t_end

            start_sec = t_start * FRAME_DURATION_SEC
            end_sec = t_end * FRAME_DURATION_SEC
            if (end_sec - start_sec) < min_note_len_sec:
                continue

            amp = float(np.mean(col_note[t_start:t_end]))
            decoded.append(
                PolyphonicNote(
                    start_sec=round(start_sec, 4),
                    end_sec=round(end_sec, 4),
                    midi=midi,
                    amplitude=round(max(0.0, min(1.0, amp)), 4),
                )
            )

    decoded.sort(key=lambda n: (n.start_sec, -n.amplitude, n.midi))
    return decoded


class BasicPitchExtractor:
    """Lazy ONNX Runtime adapter for Spotify's lightweight Basic Pitch transcription model."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        device: str = "CPU",
        intra_op_threads: int = 4,
    ) -> None:
        if intra_op_threads <= 0:
            raise ValueError(f"intra_op_threads must be positive, got {intra_op_threads!r}")

        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.device = device
        self.intra_op_threads = int(intra_op_threads)
        self._session: Any | None = None
        self._provider_name: str | None = None

    def _get_session(self) -> tuple[Any, str]:
        """Lazily initialize and cache the memory-disciplined ONNX Runtime session."""
        if self._session is not None and self._provider_name is not None:
            return self._session, self._provider_name

        if self.model_path is None or not self.model_path.is_file():
            raise EngineNotInstalledError(
                f"Basic Pitch ONNX model file not found: {self.model_path}"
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
        """Release the cached ONNX Runtime session and trigger garbage collection."""
        self._session = None
        self._provider_name = None
        gc.collect()

    def _run_model(self, y_22k: Any) -> tuple[Any, Any, str]:
        """Run windowed Basic Pitch ONNX inference and stitch overlapping frame outputs."""
        np = _import_numpy()
        session, provider_name = self._get_session()

        n_samples = int(y_22k.shape[0])
        if n_samples == 0:
            empty = np.empty((0, N_FREQ_BINS_NOTES), dtype=np.float32)
            return empty, empty, provider_name

        half_overlap = OVERLAP_LEN // 2  # 3840
        n_edge_frames = N_OVERLAPPING_FRAMES // 2  # 15
        y_padded = np.pad(y_22k, (half_overlap, AUDIO_N_SAMPLES), mode="constant")

        windows: list[Any] = []
        pos = 0
        while pos < n_samples + half_overlap:
            win = y_padded[pos : pos + AUDIO_N_SAMPLES]
            if int(win.shape[0]) < AUDIO_N_SAMPLES:
                win = np.pad(win, (0, AUDIO_N_SAMPLES - int(win.shape[0])), mode="constant")
            windows.append(win[:, None])
            pos += HOP_SIZE

        if not windows:
            empty = np.empty((0, N_FREQ_BINS_NOTES), dtype=np.float32)
            return empty, empty, provider_name

        # Always resolve outputs explicitly by name (never positional index).
        output_names = [ONSET_OUTPUT_NAME, NOTE_OUTPUT_NAME, CONTOUR_OUTPUT_NAME]
        note_chunks: list[Any] = []
        onset_chunks: list[Any] = []

        for start in range(0, len(windows), _DEFAULT_BATCH_SIZE):
            batch = np.ascontiguousarray(
                np.stack(windows[start : start + _DEFAULT_BATCH_SIZE], axis=0),
                dtype=np.float32,
            )
            raw_outputs = session.run(output_names, {INPUT_NAME: batch})
            by_name = dict(zip(output_names, raw_outputs, strict=True))
            onset_batch = np.asarray(by_name[ONSET_OUTPUT_NAME], dtype=np.float32)
            note_batch = np.asarray(by_name[NOTE_OUTPUT_NAME], dtype=np.float32)

            onset_trimmed = onset_batch[:, n_edge_frames : ANNOT_N_FRAMES - n_edge_frames, :]
            note_trimmed = note_batch[:, n_edge_frames : ANNOT_N_FRAMES - n_edge_frames, :]
            onset_chunks.append(onset_trimmed.reshape(-1, N_FREQ_BINS_NOTES))
            note_chunks.append(note_trimmed.reshape(-1, N_FREQ_BINS_NOTES))

        n_expected_frames = math.ceil(n_samples / FFT_HOP)
        onset_probs = np.concatenate(onset_chunks, axis=0)[:n_expected_frames]
        note_probs = np.concatenate(note_chunks, axis=0)[:n_expected_frames]
        return note_probs, onset_probs, provider_name

    def transcribe_notes(
        self,
        audio_path: Path,
        *,
        onset_threshold: float = 0.5,
        frame_threshold: float = 0.3,
        min_note_len_sec: float = 0.10,
        min_midi: int = 36,
        max_midi: int = 96,
    ) -> tuple[list[PolyphonicNote], str, str, float]:
        """Transcribe polyphonic notes from an audio file using Basic Pitch ONNX."""
        y_22k = _load_mono_22k(Path(audio_path))
        duration_sec = float(y_22k.shape[0]) / float(BASIC_PITCH_SAMPLE_RATE)
        note_probs, onset_probs, provider_name = self._run_model(y_22k)
        notes = decode_polyphonic_notes(
            note_probs,
            onset_probs,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            min_note_len_sec=min_note_len_sec,
            min_midi=min_midi,
            max_midi=max_midi,
        )
        return notes, "basic_pitch_onnx", provider_name, round(duration_sec, 4)

    def transcribe(self, stem_path: Path, output_midi_path: Path) -> MelodyResult:
        """Legacy compatibility stub for MIDI file export."""
        raise EngineNotInstalledError(
            "Use `BasicPitchExtractor.transcribe_notes()` for ONNX polyphonic transcription."
        )


@dataclass(slots=True)
class _SkylineSegment:
    start_sec: float
    end_sec: float
    midi: int
    amplitude: float
    src_idx: int


def extract_skyline_melody(
    poly_notes: Sequence[PolyphonicNote],
    *,
    tempo_bpm: float,
    beat_offset_sec: float = 0.0,
    grid_subdivision: int = 16,
    min_melody_midi: int = 48,
    max_melody_midi: int = 96,
) -> list[QuantizedNote]:
    """Collapse polyphonic notes into a non-overlapping quantized top-voice lead melody.

    Steps:
    1. Prefer melodic register `[min_melody_midi, max_melody_midi]` (fallback to full range).
    2. Suppress weak harmonic ghosts relative to local simultaneous amplitude.
    3. Resolve overlaps via Skyline top-voice selection, preferring freshly attacked top
       notes over old decaying chord tails.
    4. Merge tiny same-pitch stutters and drop micro-blips (`< 0.09s` or `< 0.20 beats`).
    5. Quantize onto a 16th-note beat grid relative to `beat_offset_sec`.
    """
    if not math.isfinite(tempo_bpm) or tempo_bpm <= 0.0:
        raise ValueError(f"tempo_bpm must be finite and > 0, got {tempo_bpm!r}")
    if grid_subdivision < 1:
        raise ValueError(f"grid_subdivision must be >= 1, got {grid_subdivision!r}")

    valid_notes = [n for n in poly_notes if n.end_sec > n.start_sec + 1e-6]
    if not valid_notes:
        return []

    # 1. Prefer melodic register MIDI 48..96 (fallback full range if empty).
    register_notes = [
        n for n in valid_notes if min_melody_midi <= n.midi <= max_melody_midi
    ]
    candidates = register_notes if register_notes else valid_notes

    # 2. Suppress weak harmonic ghosts relative to simultaneous local maximum amplitude.
    prominent: list[PolyphonicNote] = []
    for n in candidates:
        local_max = max(
            m.amplitude
            for m in candidates
            if m.start_sec < n.end_sec - 1e-6 and m.end_sec > n.start_sec + 1e-6
        )
        if n.amplitude >= _MIN_NOTE_AMP and n.amplitude >= (_GHOST_AMP_RATIO * local_max):
            prominent.append(n)
    if not prominent:
        prominent = candidates

    # 3. Elementary-interval Skyline collapse.
    boundaries = sorted(
        {
            float(t)
            for n in prominent
            for t in (n.start_sec, n.end_sec)
        }
    )
    if len(boundaries) < 2:
        return []

    raw_segments: list[_SkylineSegment] = []
    for b_idx in range(len(boundaries) - 1):
        t0 = boundaries[b_idx]
        t1 = boundaries[b_idx + 1]
        if (t1 - t0) <= 1e-6:
            continue
        t_mid = 0.5 * (t0 + t1)

        active: list[tuple[int, PolyphonicNote, float]] = []
        for idx, n in enumerate(prominent):
            if n.start_sec <= t_mid <= n.end_sec:
                age = max(0.0, t_mid - n.start_sec)
                eff_amp = float(n.amplitude) * math.exp(-0.5 * max(0.0, age - 0.35))
                active.append((idx, n, eff_amp))
        if not active:
            continue

        max_eff = max(item[2] for item in active)
        viable = [item for item in active if item[2] >= (_DECAY_PROMINENCE_RATIO * max_eff)]
        if not viable:
            viable = active

        win_idx, win_note, _win_eff = max(
            viable,
            key=lambda item: (item[1].midi, item[1].start_sec, item[1].amplitude),
        )

        if (
            raw_segments
            and raw_segments[-1].src_idx == win_idx
            and abs(t0 - raw_segments[-1].end_sec) <= 1e-5
        ):
            raw_segments[-1].end_sec = t1
        else:
            raw_segments.append(
                _SkylineSegment(
                    start_sec=t0,
                    end_sec=t1,
                    midi=int(win_note.midi),
                    amplitude=float(win_note.amplitude),
                    src_idx=win_idx,
                )
            )

    if not raw_segments:
        return []

    # 4. Merge tiny same-pitch stutters across small gaps, then drop micro-blips.
    merged: list[_SkylineSegment] = [raw_segments[0]]
    for cur in raw_segments[1:]:
        prev = merged[-1]
        gap = cur.start_sec - prev.end_sec
        prev_dur = prev.end_sec - prev.start_sec
        cur_dur = cur.end_sec - cur.start_sec
        if (
            cur.midi == prev.midi
            and gap <= _STUTTER_MAX_GAP_SEC + 1e-6
            and (
                cur.src_idx == prev.src_idx
                or cur_dur < _STUTTER_MAX_DUR_SEC
                or prev_dur < _STUTTER_MAX_DUR_SEC
            )
        ):
            total_d = max(1e-6, prev_dur + cur_dur)
            prev.amplitude = (prev.amplitude * prev_dur + cur.amplitude * cur_dur) / total_d
            prev.end_sec = max(prev.end_sec, cur.end_sec)
        else:
            merged.append(cur)

    beats_per_sec = float(tempo_bpm) / 60.0
    filtered = [
        seg
        for seg in merged
        if (seg.end_sec - seg.start_sec) >= _MIN_SKYLINE_DUR_SEC
        and ((seg.end_sec - seg.start_sec) * beats_per_sec) >= _MIN_SKYLINE_BEATS
    ]
    if not filtered:
        return []

    # 5. Quantize onto 16th-note grid with tempo_bpm & beat_offset_sec, strictly non-overlapping.
    step_beats = 4.0 / float(grid_subdivision)
    snapped: list[list[Any]] = []
    for seg in filtered:
        start_sec = float(seg.start_sec)
        end_sec = float(seg.end_sec)
        if snapped:
            prev_end_sec = float(snapped[-1][1])
            start_sec = max(start_sec, prev_end_sec)
            if end_sec <= start_sec + 1e-4:
                continue

        rel_start_beat = (start_sec - float(beat_offset_sec)) * beats_per_sec
        raw_dur_beats = max(0.0, (end_sec - start_sec) * beats_per_sec)
        q_start = round(rel_start_beat / step_beats) * step_beats
        q_beats = max(step_beats, round(raw_dur_beats / step_beats) * step_beats)

        if snapped:
            prev = snapped[-1]
            prev_start = float(prev[4])
            prev_beats = float(prev[5])
            prev_end_beat = prev_start + prev_beats

            if q_start <= prev_start + 1e-9:
                if prev_beats > step_beats + 1e-9:
                    prev[5] = step_beats
                q_start = prev_start + float(prev[5])
            elif q_start < prev_end_beat - 1e-9:
                prev[5] = max(step_beats, q_start - prev_start)
                q_start = prev_start + float(prev[5])

        snapped.append([start_sec, end_sec, seg.midi, seg.amplitude, q_start, q_beats])

    return [
        NoteEvent(
            start_sec=round(float(item[0]), 4),
            end_sec=round(float(item[1]), 4),
            midi=int(item[2]),
            raw_midi=round(float(item[2]), 3),
            confidence=round(float(item[3]), 4),
            beats=round(float(item[5]), 4),
            start_beat=round(float(item[4]), 4),
        )
        for item in snapped
    ]


__all__ = [
    "ANNOT_N_FRAMES",
    "AUDIO_N_SAMPLES",
    "BASIC_PITCH_SAMPLE_RATE",
    "CONTOUR_OUTPUT_NAME",
    "ENGINE_INFO",
    "FFT_HOP",
    "FRAME_DURATION_SEC",
    "HOP_SIZE",
    "INPUT_NAME",
    "MIDI_OFFSET",
    "NOTE_OUTPUT_NAME",
    "N_FREQ_BINS_NOTES",
    "N_OVERLAPPING_FRAMES",
    "ONSET_OUTPUT_NAME",
    "OVERLAP_LEN",
    "BasicPitchExtractor",
    "MelodyResult",
    "PolyphonicNote",
    "QuantizedNote",
    "decode_polyphonic_notes",
    "extract_skyline_melody",
]
