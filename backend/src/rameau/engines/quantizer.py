"""Melody pitch-contour segmentation and MIDI rhythm quantization (docs/design.md §2.5).

Target runtime: CPU (pure Python / lazy NumPy + optional librosa onset/beat refinement).
Segments continuous f0 contours into discrete NoteEvents and snaps micro-timed notes
to standard 8th/16th-note grids for readable Jianpu and MIDI/MusicXML export.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rameau.engines import EngineInfo, EngineNotInstalledError

ENGINE_INFO = EngineInfo(
    name="quantizer",
    target_device="CPU",
    design_section="docs/design.md §2.5",
    extra_group="export",
)

_DEFAULT_TEMPO_BPM = 100.0
_MIN_TEMPO_BPM = 65.0
_MAX_TEMPO_BPM = 175.0
_MEDIAN_WINDOW_FRAMES = 5
_BRIDGE_MAX_SEMITONES = 0.6
_ONSET_MIN_NOTE_SEC = 0.30
_ONSET_MIN_AFTER_START_SEC = 0.14
_ONSET_MIN_BEFORE_END_SEC = 0.12
_ONSET_DELTA = 0.08


@dataclass(frozen=True, slots=True)
class QuantizeResult:
    """Paths to the quantized MIDI and MusicXML artifacts."""

    midi_path: Path
    musicxml_path: Path | None = None
    grid_subdivision: int = 16


@dataclass(frozen=True, slots=True)
class NoteEvent:
    """A discrete segmented and rhythmically quantized melody note."""

    start_sec: float
    end_sec: float
    midi: int
    raw_midi: float
    confidence: float
    beats: float | None = None
    start_beat: float | None = None


@dataclass(frozen=True, slots=True)
class MelodyQuantizationResult:
    """Segmented note sequence and rhythmic grid metadata extracted from a pitch contour."""

    notes: list[NoteEvent]
    tempo_bpm: float
    grid_subdivision: int
    duration_sec: float


def _import_numpy() -> Any:
    """Lazily import numpy or raise EngineNotInstalledError."""
    try:
        import numpy as np
    except ImportError as exc:
        raise EngineNotInstalledError(
            "numpy is not installed. Install optional 'audio' extra (`uv sync --extra audio`)."
        ) from exc
    return np


def _median_filter_1d(values: Any, *, window: int = _MEDIAN_WINDOW_FRAMES) -> Any:
    """Apply a pure-NumPy edge-padded 1D sliding median filter to suppress octave spikes."""
    np = _import_numpy()
    n = int(values.shape[0])
    if n < 3 or window <= 1:
        return values.copy()
    k = min(window, n if n % 2 == 1 else n - 1)
    pad = k // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(windows, axis=1)


def _sorted_median(sorted_vals: list[float]) -> float:
    """Compute exact median of a non-empty sorted list in O(1) time."""
    n = len(sorted_vals)
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


def _fold_tempo_bpm(raw_bpm: float) -> float:
    """Fold half-time / double-time tempo estimates gently into [_MIN_TEMPO_BPM, _MAX_TEMPO_BPM]."""
    if not math.isfinite(raw_bpm) or raw_bpm <= 0.0:
        return _DEFAULT_TEMPO_BPM
    bpm = float(raw_bpm)
    while bpm < _MIN_TEMPO_BPM:
        bpm *= 2.0
    while bpm > _MAX_TEMPO_BPM:
        bpm /= 2.0
    return round(bpm, 2)


def _extract_audio_rhythm_cues(
    audio_path: Path | None,
    *,
    need_tempo: bool,
) -> tuple[list[float], float | None]:
    """Lazily extract onset times and optional tempo estimate from audio via librosa."""
    if audio_path is None:
        return [], None
    path = Path(audio_path)
    if not path.is_file():
        return [], None

    try:
        import librosa
    except ImportError:
        return [], None

    np = _import_numpy()
    try:
        y, sr = librosa.load(str(path), sr=22050, mono=True)
    except (OSError, RuntimeError, ValueError):
        return [], None

    if y.size == 0:
        return [], None

    onset_times: list[float] = []
    try:
        raw_onsets = librosa.onset.onset_detect(
            y=y,
            sr=sr,
            units="time",
            backtrack=False,
            delta=_ONSET_DELTA,
        )
        onset_times = sorted(
            float(t)
            for t in np.asarray(raw_onsets, dtype=np.float64).reshape(-1)
            if math.isfinite(float(t)) and float(t) >= 0.0
        )
    except (RuntimeError, ValueError):
        onset_times = []

    estimated_tempo: float | None = None
    if need_tempo:
        try:
            tempo_est, _beats = librosa.beat.beat_track(y=y, sr=sr)
            tempo_arr = np.asarray(tempo_est, dtype=np.float64).reshape(-1)
            if tempo_arr.size > 0 and math.isfinite(float(tempo_arr[0])) and tempo_arr[0] > 0.0:
                estimated_tempo = _fold_tempo_bpm(float(tempo_arr[0]))
        except (RuntimeError, ValueError):
            estimated_tempo = None

    return onset_times, estimated_tempo


def _split_segment_at_onsets(
    seg_indices: list[int],
    times: Any,
    hop_sec: float,
    onset_times: list[float],
) -> list[list[int]]:
    """Split sustained note segments (>= 0.30s) at interior audio onsets for repeated notes."""
    if not onset_times or len(seg_indices) < 2:
        return [seg_indices]

    result: list[list[int]] = []
    pending = seg_indices

    while len(pending) >= 2:
        seg_start = float(times[pending[0]])
        seg_end = float(times[pending[-1]]) + hop_sec
        if (seg_end - seg_start) < _ONSET_MIN_NOTE_SEC:
            result.append(pending)
            break

        min_t = seg_start + _ONSET_MIN_AFTER_START_SEC
        max_t = seg_end - _ONSET_MIN_BEFORE_END_SEC
        chosen_onset: float | None = None
        for t_onset in onset_times:
            if t_onset < min_t:
                continue
            if t_onset > max_t:
                break
            chosen_onset = t_onset
            break

        if chosen_onset is None:
            result.append(pending)
            break

        # Find first frame in `pending` at or after `chosen_onset`.
        split_pos: int | None = None
        for pos in range(1, len(pending)):
            if float(times[pending[pos]]) >= chosen_onset:
                split_pos = pos
                break

        if split_pos is None or split_pos <= 0 or split_pos >= len(pending):
            result.append(pending)
            break

        result.append(pending[:split_pos])
        pending = pending[split_pos:]
    else:
        if pending:
            result.append(pending)

    return result


def _is_stable_pitch_divergence(
    voiced_indices: Any,
    v_pos: int,
    times: Any,
    midi_track: Any,
    hop_sec: float,
    cur_median: float,
    *,
    pitch_change_semitones: float,
    max_gap_sec: float,
    stability_frames: int,
) -> bool:
    """Require `stability_frames` consecutive diverging frames before splitting a note."""
    total_voiced = int(voiced_indices.size)
    first_idx = int(voiced_indices[v_pos])
    first_diff = float(midi_track[first_idx]) - cur_median
    if abs(first_diff) < pitch_change_semitones:
        return False

    direction = 1.0 if first_diff > 0.0 else -1.0
    available = min(stability_frames, total_voiced - v_pos)
    if available < 2:
        return False

    prev_idx = first_idx
    for offset in range(1, available):
        nxt_idx = int(voiced_indices[v_pos + offset])
        gap = max(0.0, float(times[nxt_idx]) - (float(times[prev_idx]) + hop_sec))
        if gap > max_gap_sec:
            return False
        diff = float(midi_track[nxt_idx]) - cur_median
        if abs(diff) < pitch_change_semitones or (diff * direction) <= 0.0:
            return False
        prev_idx = nxt_idx

    return True


def _quantize_note_grid(
    raw_notes: list[tuple[float, float, int, float, float]],
    *,
    tempo_bpm: float,
    grid_subdivision: int,
) -> list[NoteEvent]:
    """Snap segmented notes onto a non-overlapping rhythmic beat grid."""
    beats_per_sec = tempo_bpm / 60.0
    step_beats = 4.0 / float(grid_subdivision)

    snapped: list[list[Any]] = []
    for start_sec, end_sec, midi_int, raw_midi, conf in raw_notes:
        raw_start_beat = max(0.0, start_sec * beats_per_sec)
        raw_dur_beats = max(0.0, (end_sec - start_sec) * beats_per_sec)
        q_start = round(raw_start_beat / step_beats) * step_beats
        q_beats = max(step_beats, round(raw_dur_beats / step_beats) * step_beats)

        if snapped:
            prev = snapped[-1]
            prev_start = float(prev[5])
            prev_beats = float(prev[6])
            prev_end = prev_start + prev_beats

            if q_start <= prev_start + 1e-9:
                # Two notes snapped onto the same beat slot: keep prev >= step and advance curr.
                if prev_beats > step_beats + 1e-9:
                    prev[6] = step_beats
                q_start = prev_start + float(prev[6])
            elif q_start < prev_end - 1e-9:
                # Trim previous note's quantized duration so it meets q_start cleanly.
                prev[6] = max(step_beats, q_start - prev_start)
                q_start = prev_start + float(prev[6])

        snapped.append([start_sec, end_sec, midi_int, raw_midi, conf, q_start, q_beats])

    return [
        NoteEvent(
            start_sec=round(float(item[0]), 4),
            end_sec=round(float(item[1]), 4),
            midi=int(item[2]),
            raw_midi=round(float(item[3]), 3),
            confidence=round(float(item[4]), 4),
            beats=round(float(item[6]), 4),
            start_beat=round(float(item[5]), 4),
        )
        for item in snapped
    ]


def segment_pitch_contour(
    contour: Any,
    *,
    audio_path: Path | None = None,
    min_note_sec: float = 0.08,
    pitch_change_semitones: float = 0.75,
    max_gap_sec: float = 0.06,
    tempo_bpm: float | None = None,
    grid_subdivision: int = 8,
) -> MelodyQuantizationResult:
    """Segment an `(N, 3)` `[time_sec, f0_hz, confidence]` contour into quantized NoteEvents."""
    if not math.isfinite(min_note_sec) or min_note_sec <= 0.0:
        raise ValueError(f"min_note_sec must be finite and > 0, got {min_note_sec!r}")
    if not math.isfinite(pitch_change_semitones) or pitch_change_semitones <= 0.0:
        raise ValueError(
            f"pitch_change_semitones must be finite and > 0, got {pitch_change_semitones!r}"
        )
    if not math.isfinite(max_gap_sec) or max_gap_sec < 0.0:
        raise ValueError(f"max_gap_sec must be finite and >= 0, got {max_gap_sec!r}")
    if grid_subdivision < 1:
        raise ValueError(f"grid_subdivision must be >= 1, got {grid_subdivision!r}")
    if tempo_bpm is not None and (not math.isfinite(tempo_bpm) or tempo_bpm <= 0.0):
        raise ValueError(f"tempo_bpm must be finite and > 0, got {tempo_bpm!r}")

    np = _import_numpy()
    arr = np.asarray(contour, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected pitch contour with 2D shape (N, 3), got shape {arr.shape}")

    n_frames = int(arr.shape[0])
    if n_frames == 0:
        return MelodyQuantizationResult(
            notes=[],
            tempo_bpm=round(float(tempo_bpm), 2) if tempo_bpm is not None else _DEFAULT_TEMPO_BPM,
            grid_subdivision=grid_subdivision,
            duration_sec=0.0,
        )

    times = arr[:, 0]
    freqs = arr[:, 1]
    confs = arr[:, 2]

    if n_frames >= 2 and bool(np.any(np.diff(times) < 0.0)):
        order = np.argsort(times, kind="stable")
        times = times[order]
        freqs = freqs[order]
        confs = confs[order]

    if n_frames >= 2:
        dt = np.diff(times)
        pos_dt = dt[np.isfinite(dt) & (dt > 0.0)]
        hop_sec = float(np.median(pos_dt)) if pos_dt.size > 0 else 0.01
    else:
        hop_sec = 0.01

    finite_times = times[np.isfinite(times)]
    duration_sec = (
        max(0.0, float(finite_times[-1]) + hop_sec) if finite_times.size > 0 else 0.0
    )

    voiced_mask = np.isfinite(times) & np.isfinite(freqs) & (freqs > 0.0)
    voiced_indices = np.flatnonzero(voiced_mask)
    if voiced_indices.size == 0:
        return MelodyQuantizationResult(
            notes=[],
            tempo_bpm=round(float(tempo_bpm), 2) if tempo_bpm is not None else _DEFAULT_TEMPO_BPM,
            grid_subdivision=grid_subdivision,
            duration_sec=round(duration_sec, 4),
        )

    # 1. 5-frame median smoothing on each contiguous voiced run.
    midi_track = np.full(n_frames, np.nan, dtype=np.float64)
    breaks = np.flatnonzero(np.diff(voiced_indices) > 1) + 1
    for run in np.split(voiced_indices, breaks):
        raw_run_midi = 69.0 + 12.0 * np.log2(freqs[run] / 440.0)
        midi_track[run] = _median_filter_1d(raw_run_midi, window=_MEDIAN_WINDOW_FRAMES)

    # 2. Segment voiced frames into candidate notes with gap bridging and stability gating.
    stability_frames = 3 if hop_sec <= 0.015 else 2
    candidate_segments: list[list[int]] = []
    cur_indices: list[int] = [int(voiced_indices[0])]
    cur_sorted_midi: list[float] = [float(midi_track[int(voiced_indices[0])])]

    for v_pos in range(1, int(voiced_indices.size)):
        idx = int(voiced_indices[v_pos])
        prev_idx = cur_indices[-1]
        gap_sec = max(0.0, float(times[idx]) - (float(times[prev_idx]) + hop_sec))
        cur_midi = float(midi_track[idx])
        prev_midi = float(midi_track[prev_idx])
        cur_median = _sorted_median(cur_sorted_midi)

        should_split = False
        if gap_sec > max_gap_sec:
            should_split = True
        elif gap_sec > 0.0:
            # Tiny unvoiced dip: bridge only if pre/post pitch stays within 0.6 semitones.
            if abs(cur_midi - prev_midi) > _BRIDGE_MAX_SEMITONES:
                should_split = True
            elif abs(cur_midi - cur_median) >= pitch_change_semitones:
                should_split = _is_stable_pitch_divergence(
                    voiced_indices,
                    v_pos,
                    times,
                    midi_track,
                    hop_sec,
                    cur_median,
                    pitch_change_semitones=pitch_change_semitones,
                    max_gap_sec=max_gap_sec,
                    stability_frames=stability_frames,
                )
        elif abs(cur_midi - cur_median) >= pitch_change_semitones:
            should_split = _is_stable_pitch_divergence(
                voiced_indices,
                v_pos,
                times,
                midi_track,
                hop_sec,
                cur_median,
                pitch_change_semitones=pitch_change_semitones,
                max_gap_sec=max_gap_sec,
                stability_frames=stability_frames,
            )

        if should_split:
            candidate_segments.append(cur_indices)
            cur_indices = [idx]
            cur_sorted_midi = [cur_midi]
        else:
            cur_indices.append(idx)
            bisect.insort(cur_sorted_midi, cur_midi)

    candidate_segments.append(cur_indices)

    # 3. Optional librosa onset splitting (for repeated notes) and tempo estimation.
    onset_times, est_tempo = _extract_audio_rhythm_cues(
        audio_path,
        need_tempo=(tempo_bpm is None),
    )
    resolved_tempo = (
        round(float(tempo_bpm), 2)
        if tempo_bpm is not None
        else (est_tempo if est_tempo is not None else _DEFAULT_TEMPO_BPM)
    )

    refined_segments: list[list[int]] = []
    for seg in candidate_segments:
        refined_segments.extend(_split_segment_at_onsets(seg, times, hop_sec, onset_times))

    # 4. Filter micro-glitches (< min_note_sec) and compute per-note median pitch & confidence.
    raw_notes: list[tuple[float, float, int, float, float]] = []
    for seg in refined_segments:
        start_sec = float(times[seg[0]])
        end_sec = float(times[seg[-1]]) + hop_sec
        if (end_sec - start_sec) < min_note_sec:
            continue

        seg_midi = midi_track[seg]
        seg_conf_raw = confs[seg]
        seg_conf = np.clip(
            np.where(np.isfinite(seg_conf_raw), seg_conf_raw, 0.0),
            0.0,
            1.0,
        )
        raw_midi = float(np.median(seg_midi))
        midi_int = round(raw_midi)
        conf_val = float(np.median(seg_conf))
        raw_notes.append((start_sec, end_sec, midi_int, raw_midi, conf_val))

    quantized_notes = _quantize_note_grid(
        raw_notes,
        tempo_bpm=resolved_tempo,
        grid_subdivision=grid_subdivision,
    )
    return MelodyQuantizationResult(
        notes=quantized_notes,
        tempo_bpm=resolved_tempo,
        grid_subdivision=grid_subdivision,
        duration_sec=round(duration_sec, 4),
    )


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
