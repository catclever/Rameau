"""Vocal pitch-accuracy and intonation analysis service.

Supports two evaluation modes:
- ``reference_dtw``: compares the user's vocal contour against a reference vocal
  pitch contour aligned via ~20 Hz Subsequence DTW (catching wrong notes even when
  they remain diatonic in the target key).
- ``key_scale``: evaluates a cappella or unaccompanied singing against the nearest
  diatonic scale degrees of the resolved key, with optional global tuning-center
  compensation for singers without a backing track.

Heavy dependencies (``numpy``, ``librosa``) remain lazily imported inside functions
so core backend imports require zero audio extras.
"""

from __future__ import annotations

import itertools
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rameau.engines import EngineNotInstalledError
from rameau.engines.crepe_pitch import (
    CrepePitchTracker,
    PitchBackend,
    load_pitch_contour,
    midi_to_note_name,
)
from rameau.engines.key_align import KeyAligner, MatchedSegment, VocalRange
from rameau.engines.quantizer import NoteEvent, segment_pitch_contour
from rameau.services.jianpu import midi_to_jianpu_token, resolve_jianpu_tonic
from rameau.services.music_theory import format_key_name, parse_key_name

IntonationMode = Literal["reference_dtw", "key_scale"]
NoteIntonationStatus = Literal[
    "in_tune",
    "slightly_sharp",
    "slightly_flat",
    "sharp",
    "flat",
    "wrong_note",
]
PitchTendency = Literal["balanced", "tends_sharp", "tends_flat"]

_MAJOR_SCALE_INTERVALS: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SCALE_INTERVALS: tuple[int, ...] = (0, 2, 3, 5, 7, 8, 10)
_MEDIAN_FILTER_WINDOW = 5
_DTW_TARGET_HOP_SEC = 0.05
_CONTOUR_HOP_SEC = 0.05
_DTW_SUBSEQ_LENGTH_RATIO = 1.15
_DTW_OFF_DIAG_PENALTY = 0.35
_REF_SPLIT_MIN_SUB_SEC = 0.12
_CORE_TRIM_FRACTION = 0.15
_CORE_MIN_FRAMES = 5
_MAX_HIGHLIGHTS = 5


@dataclass(frozen=True, slots=True)
class NoteIntonation:
    """Per-note pitch accuracy, stability, and scale adherence metrics."""

    start_sec: float
    end_sec: float
    sung_midi: float
    sung_note: str
    expected_midi: int
    expected_note: str
    jianpu_degree: str
    cents_error: float
    raw_cents_error: float
    stability_cents: float
    in_scale: bool
    status: NoteIntonationStatus


@dataclass(frozen=True, slots=True)
class IntonationHighlight:
    """Actionable coaching callout for one of the largest intonation deviations."""

    start_sec: float
    end_sec: float
    sung_note: str
    expected_note: str
    jianpu_degree: str
    cents_error: float
    status: NoteIntonationStatus
    message: str


@dataclass(frozen=True, slots=True)
class ContourPoint:
    """Downsampled (~20 Hz) voiced pitch contour point for frontend visualization."""

    time_sec: float
    sung_midi: float
    expected_midi: float | None
    cents_error: float | None


@dataclass(frozen=True, slots=True)
class IntonationReport:
    """Complete vocal intonation evaluation report."""

    mode: IntonationMode
    key: str
    jianpu_key_header: str
    overall_score: float
    in_tune_ratio: float
    scale_adherence_ratio: float
    mean_abs_cents_error: float
    median_stability_cents: float
    tuning_offset_cents: float
    tuning_compensated: bool
    pitch_tendency: PitchTendency
    vocal_range: VocalRange
    semitone_shift: int | None
    octave_offset: int
    matched_segment: MatchedSegment | None
    note_count: int
    notes: list[NoteIntonation]
    highlights: list[IntonationHighlight]
    summary: str
    contour_points: list[ContourPoint]
    pitch_engine: str | None = None


def classify_cents_error(cents_error: float) -> NoteIntonationStatus:
    """Classify a signed cents deviation into a discrete intonation status."""
    if not math.isfinite(cents_error):
        raise ValueError(f"cents_error must be finite, got {cents_error!r}")
    abs_err = abs(cents_error)
    if abs_err <= 25.0:
        return "in_tune"
    if abs_err <= 50.0:
        return "slightly_sharp" if cents_error > 0.0 else "slightly_flat"
    if abs_err < 150.0:
        return "sharp" if cents_error > 0.0 else "flat"
    return "wrong_note"


def get_scale_pitch_classes(key: str) -> frozenset[int]:
    """Return the 7 diatonic pitch classes (0..11) for a major or natural-minor key."""
    root_pc, mode = parse_key_name(key)
    intervals = _MAJOR_SCALE_INTERVALS if mode == "major" else _MINOR_SCALE_INTERVALS
    return frozenset((root_pc + offset) % 12 for offset in intervals)


def nearest_scale_midi(midi_val: float, scale_pcs: frozenset[int] | set[int]) -> int:
    """Return the closest integer MIDI note whose pitch class belongs to ``scale_pcs``."""
    if not math.isfinite(midi_val):
        raise ValueError(f"midi_val must be finite, got {midi_val!r}")
    if not scale_pcs:
        raise ValueError("scale_pcs must not be empty.")

    base = round(midi_val)
    candidates = [m for m in range(base - 3, base + 4) if (m % 12) in scale_pcs]
    if not candidates:
        candidates = [m for m in range(base - 12, base + 13) if (m % 12) in scale_pcs]
    return min(candidates, key=lambda m: (abs(float(m) - midi_val), abs(m - base)))


def _wrap_cents_50(cents: float) -> float:
    """Wrap a cents offset into the half-semitone interval ``[-50.0, +50.0]``."""
    wrapped = ((cents + 50.0) % 100.0) - 50.0
    if wrapped == -50.0 and cents > 0.0:
        return 50.0
    return wrapped


def _estimate_tuning_offset_cents(sung_midis: Sequence[float]) -> float:
    """Estimate global pitch-center offset in ``[-50, +50]`` cents via circular median."""
    if not sung_midis:
        return 0.0

    fracs = [_wrap_cents_50((m - round(m)) * 100.0) for m in sung_midis]
    two_pi_over_100 = (2.0 * math.pi) / 100.0
    sin_sum = sum(math.sin(two_pi_over_100 * val) for val in fracs)
    cos_sum = sum(math.cos(two_pi_over_100 * val) for val in fracs)

    if abs(sin_sum) < 1e-12 and abs(cos_sum) < 1e-12:
        center = 0.0
    else:
        center = math.atan2(sin_sum, cos_sum) / two_pi_over_100

    recentered = [_wrap_cents_50(val - center) for val in fracs]
    offset = _wrap_cents_50(center + float(statistics.median(recentered)))
    return max(-50.0, min(50.0, round(offset, 2)))


def _format_jianpu_degree(degree: str, octave_shift: int) -> str:
    """Format Movable-Do degree with octave dots (e.g. ``'5'``, ``\"1'\"``, ``'6,'``)."""
    if octave_shift > 0:
        dots = "'" * octave_shift
        return f"{degree}{dots}"
    if octave_shift < 0:
        dots = "," * (-octave_shift)
        return f"{degree}{dots}"
    return degree


def _import_numpy() -> Any:
    """Lazily import numpy or raise EngineNotInstalledError."""
    try:
        import numpy as np
    except ImportError as exc:
        raise EngineNotInstalledError(
            "numpy is not installed. Install optional 'audio' extra (`uv sync --extra audio`)."
        ) from exc
    return np


def _coerce_pitch_contour(source: Path | Any) -> Any:
    """Load a `.npy` pitch contour path or validate an in-memory `(N, 3)` numpy array."""
    if isinstance(source, (Path, str)):
        return load_pitch_contour(Path(source))

    np = _import_numpy()
    arr = np.asarray(source, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected pitch contour with 2D shape (N, 3), got shape {arr.shape}")
    return arr


def _median_filter_1d(values: Any, *, window: int = _MEDIAN_FILTER_WINDOW) -> Any:
    """Apply an edge-padded 1D sliding median filter to remove octave spikes."""
    np = _import_numpy()
    n = int(values.shape[0])
    if n < 3 or window <= 1:
        return values.copy()
    k = min(window, n if n % 2 == 1 else n - 1)
    pad = k // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(windows, axis=1)


def _extract_voiced_midi(contour: Any) -> tuple[Any, Any]:
    """Extract sorted, median-cleaned voiced `(times_sec, midi_vals)` from `(N, 3)`."""
    np = _import_numpy()
    if contour.shape[0] == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty

    times = contour[:, 0].astype(np.float64, copy=False)
    freqs = contour[:, 1].astype(np.float64, copy=False)

    if times.size >= 2 and bool(np.any(np.diff(times) < 0.0)):
        order = np.argsort(times, kind="stable")
        times = times[order]
        freqs = freqs[order]

    voiced_mask = np.isfinite(times) & np.isfinite(freqs) & (freqs > 0.0)
    voiced_indices = np.flatnonzero(voiced_mask)
    if voiced_indices.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty

    v_times = times[voiced_indices]
    v_freqs = freqs[voiced_indices]
    v_midi_raw = 69.0 + 12.0 * np.log2(v_freqs / 440.0)
    breaks = np.flatnonzero(np.diff(voiced_indices) > 1) + 1
    segments = np.split(v_midi_raw, breaks)
    v_midi = np.concatenate(
        [_median_filter_1d(seg, window=_MEDIAN_FILTER_WINDOW) for seg in segments]
    )
    return v_times, v_midi


def _downsample_voiced_sequence(
    times: Any,
    midi: Any,
    *,
    target_hop_sec: float = _DTW_TARGET_HOP_SEC,
) -> tuple[Any, Any]:
    """Downsample active voiced frames to ~20 Hz (50ms) median bins."""
    np = _import_numpy()
    if midi.size <= 3:
        return times.copy(), midi.copy()

    t0 = float(times[0])
    bin_ids = np.floor((times - t0) / target_hop_sec).astype(np.int64)
    unique_bins, start_indices = np.unique(bin_ids, return_index=True)
    if unique_bins.size < 4:
        return times.copy(), midi.copy()

    end_indices = np.empty_like(start_indices)
    end_indices[:-1] = start_indices[1:]
    end_indices[-1] = midi.size

    ds_times = np.empty(unique_bins.size, dtype=np.float64)
    ds_midi = np.empty(unique_bins.size, dtype=np.float64)
    for idx in range(unique_bins.size):
        start_i = int(start_indices[idx])
        end_i = int(end_indices[idx])
        ds_times[idx] = float(np.median(times[start_i:end_i]))
        ds_midi[idx] = float(np.median(midi[start_i:end_i]))
    return ds_times, ds_midi


def _build_dtw_ref_midi_map(
    user_times: Any,
    user_midi: Any,
    orig_times: Any,
    orig_midi: Any,
    raw_shift: float,
) -> tuple[Any, Any]:
    """Build a ~20 Hz DTW mapping `(user_ds_times, matched_ref_ds_midi)`."""
    np = _import_numpy()
    try:
        import librosa
    except ImportError as exc:
        raise EngineNotInstalledError(
            "Reference DTW intonation analysis requires optional 'audio' extra ('librosa')."
        ) from exc

    user_ds_times, user_ds_midi = _downsample_voiced_sequence(
        user_times,
        user_midi,
        target_hop_sec=_DTW_TARGET_HOP_SEC,
    )
    _orig_ds_times, orig_ds_midi = _downsample_voiced_sequence(
        orig_times,
        orig_midi,
        target_hop_sec=_DTW_TARGET_HOP_SEC,
    )

    shifted_user = user_ds_midi - float(raw_shift)
    # Bug fix (vocal_intonation_analysis_013):
    # (1) Problem: Using `subseq=True` on equal-length user/reference contours permitted
    #     trimming the reference edges to match a shifted interior slice when a wrong
    #     note occurred.
    # (2) Solution: Match KeyAligner's length-ratio gate (`> 1.15x`) so comparable-length
    #     contours run full start-to-end DTW while genuinely longer references still use
    #     subsequence DTW.
    # (3) Caveats: Keep `_DTW_SUBSEQ_LENGTH_RATIO` aligned with `key_align.py` so both
    #     alignment stages agree on full vs. subsequence warping.
    use_subseq = int(orig_ds_midi.size) > int(user_ds_midi.size) * _DTW_SUBSEQ_LENGTH_RATIO
    step_sizes = np.array([[1, 1], [0, 1], [1, 0]], dtype=np.int64)
    weights_add = np.array(
        [0.0, _DTW_OFF_DIAG_PENALTY, _DTW_OFF_DIAG_PENALTY],
        dtype=np.float64,
    )

    _cost, wp = librosa.sequence.dtw(
        X=shifted_user[None, :],
        Y=orig_ds_midi[None, :],
        metric="euclidean",
        step_sizes_sigma=step_sizes,
        weights_add=weights_add,
        subseq=use_subseq,
    )

    n_user = int(user_ds_times.size)
    grouped: list[list[float]] = [[] for _ in range(n_user)]
    for u_i, o_i in wp:
        grouped[int(u_i)].append(float(orig_ds_midi[int(o_i)]))

    matched_ref = np.empty(n_user, dtype=np.float64)
    last_val = float(orig_ds_midi[0])
    for u_i in range(n_user):
        vals = grouped[u_i]
        if vals:
            last_val = float(statistics.median(vals))
        matched_ref[u_i] = last_val

    return user_ds_times, matched_ref


def _lookup_ref_midi(query_times: Any, ref_map_times: Any, ref_map_midi: Any) -> Any:
    """Look up nearest matched reference MIDI values for each timestamp in ``query_times``."""
    np = _import_numpy()
    idx = np.searchsorted(ref_map_times, query_times, side="left")
    idx = np.clip(idx, 0, int(ref_map_times.size) - 1)
    prev_idx = np.clip(idx - 1, 0, int(ref_map_times.size) - 1)
    use_prev = np.abs(query_times - ref_map_times[prev_idx]) < np.abs(
        ref_map_times[idx] - query_times
    )
    nearest_idx = np.where(use_prev, prev_idx, idx)
    return ref_map_midi[nearest_idx]


def _split_note_by_reference_transitions(
    note: NoteEvent,
    user_times: Any,
    ref_map_times: Any,
    ref_map_midi: Any,
) -> list[tuple[float, float, float]]:
    """Split a long user note if the DTW-aligned reference changes pitch inside it.

    Catches monotone singing (e.g. holding G4 across reference G4-A4-G4) without
    causing spurious splits on brief alignment jitter at note edges.
    """
    if (note.end_sec - note.start_sec) < (2.0 * _REF_SPLIT_MIN_SUB_SEC):
        return [(note.start_sec, note.end_sec, note.raw_midi)]

    np = _import_numpy()
    mask = (user_times >= note.start_sec - 1e-4) & (user_times < note.end_sec - 1e-4)
    seg_times = user_times[mask]
    if seg_times.size < 6:
        return [(note.start_sec, note.end_sec, note.raw_midi)]

    ref_midis = _lookup_ref_midi(seg_times, ref_map_times, ref_map_midi)
    ref_ints = np.rint(ref_midis).astype(np.int64)

    change_idx = np.flatnonzero(np.diff(ref_ints) != 0) + 1
    boundaries = [0, *(int(i) for i in change_idx), int(ref_ints.size)]

    if seg_times.size >= 2:
        dt = np.diff(seg_times)
        pos_dt = dt[dt > 0.0]
        hop_sec = float(np.median(pos_dt)) if pos_dt.size > 0 else 0.01
    else:
        hop_sec = 0.01

    sustained_runs: list[tuple[int, float, float]] = []
    for run_start, run_end in itertools.pairwise(boundaries):
        t_start = float(seg_times[run_start])
        t_end = float(seg_times[run_end - 1]) + hop_sec
        if (t_end - t_start) < _REF_SPLIT_MIN_SUB_SEC:
            continue
        pitch_int = int(ref_ints[run_start])
        if sustained_runs and sustained_runs[-1][0] == pitch_int:
            prev_pitch, prev_start, _prev_end = sustained_runs[-1]
            sustained_runs[-1] = (prev_pitch, prev_start, t_end)
        else:
            sustained_runs.append((pitch_int, t_start, t_end))

    if len(sustained_runs) <= 1:
        return [(note.start_sec, note.end_sec, note.raw_midi)]

    spans: list[tuple[float, float, float]] = []
    cur_start = note.start_sec
    for idx in range(len(sustained_runs)):
        if idx < len(sustained_runs) - 1:
            split_t = 0.5 * (sustained_runs[idx][2] + sustained_runs[idx + 1][1])
            split_t = max(cur_start + 0.01, min(note.end_sec - 0.01, split_t))
        else:
            split_t = note.end_sec
        spans.append((round(cur_start, 4), round(split_t, 4), note.raw_midi))
        cur_start = split_t
    return spans


def _extract_note_core(
    user_times: Any,
    user_midi: Any,
    start_sec: float,
    end_sec: float,
    fallback_midi: float,
) -> tuple[Any, float, float]:
    """Extract a note's middle 70% stable core -> `(core_times, sung_midi, stability_cents)`."""
    np = _import_numpy()
    mask = (user_times >= start_sec - 1e-4) & (user_times < end_sec - 1e-4)
    if not bool(np.any(mask)):
        mask = (user_times >= start_sec - 1e-4) & (user_times <= end_sec + 1e-4)
    if not bool(np.any(mask)):
        mid_t = np.array([0.5 * (start_sec + end_sec)], dtype=np.float64)
        return mid_t, float(fallback_midi), 0.0

    seg_times = user_times[mask]
    seg_midi = user_midi[mask]
    n_frames = int(seg_midi.size)
    if n_frames >= _CORE_MIN_FRAMES:
        trim = max(1, int(n_frames * _CORE_TRIM_FRACTION))
        if (2 * trim) < n_frames:
            seg_times = seg_times[trim : n_frames - trim]
            seg_midi = seg_midi[trim : n_frames - trim]

    sung_midi = float(np.median(seg_midi))
    stability_cents = float(np.std(seg_midi) * 100.0)
    return seg_times, sung_midi, stability_cents


def _build_contour_points(
    user_times: Any,
    user_midi: Any,
    *,
    notes: Sequence[NoteIntonation],
    tuning_offset_semitones: float,
    mode: IntonationMode,
    ref_map_times: Any | None,
    ref_map_midi: Any | None,
    integer_shift: int,
    scale_pcs: frozenset[int],
) -> list[ContourPoint]:
    """Build ~20 Hz (50ms) downsampled contour points for frontend pitch plotting."""
    np = _import_numpy()
    ds_times, ds_midi = _downsample_voiced_sequence(
        user_times,
        user_midi,
        target_hop_sec=_CONTOUR_HOP_SEC,
    )

    points: list[ContourPoint] = []
    note_idx = 0
    n_notes = len(notes)
    for idx in range(int(ds_times.size)):
        t_sec = float(ds_times[idx])
        s_midi = float(ds_midi[idx])

        while note_idx < n_notes and notes[note_idx].end_sec <= t_sec - 1e-4:
            note_idx += 1

        exp_midi: float | None = None
        if (
            note_idx < n_notes
            and (notes[note_idx].start_sec - 1e-4) <= t_sec < (notes[note_idx].end_sec + 1e-4)
        ):
            exp_midi = float(notes[note_idx].expected_midi)
        elif mode == "reference_dtw" and ref_map_times is not None and ref_map_midi is not None:
            ref_val = float(
                _lookup_ref_midi(
                    np.array([t_sec], dtype=np.float64),
                    ref_map_times,
                    ref_map_midi,
                )[0]
            )
            exp_midi = float(round(ref_val + integer_shift))
        else:
            adj_m = s_midi - tuning_offset_semitones
            exp_midi = float(nearest_scale_midi(adj_m, scale_pcs))

        adj_s_midi = s_midi - tuning_offset_semitones
        cents_err = (
            round((adj_s_midi - exp_midi) * 100.0, 1)
            if exp_midi is not None
            else None
        )
        points.append(
            ContourPoint(
                time_sec=round(t_sec, 3),
                sung_midi=round(s_midi, 3),
                expected_midi=round(exp_midi, 2) if exp_midi is not None else None,
                cents_error=cents_err,
            )
        )
    return points


def _build_coaching_summary(
    *,
    mode: IntonationMode,
    canonical_key: str,
    jianpu_key_header: str,
    overall_score: float,
    in_tune_ratio: float,
    note_count: int,
    mean_abs_cents_error: float,
    pitch_tendency: PitchTendency,
    tuning_offset_cents: float,
    tuning_compensated: bool,
) -> str:
    """Compose a concise human-readable intonation coaching summary."""
    mode_desc = "reference-aligned" if mode == "reference_dtw" else "key-scale"
    in_tune_pct = round(in_tune_ratio * 100.0)
    parts = [
        (
            f"Score {overall_score:.1f}/100 ({mode_desc}, {canonical_key} / {jianpu_key_header}): "
            f"{in_tune_pct}% of {note_count} notes in tune "
            f"(avg error {mean_abs_cents_error:.1f} cents)."
        )
    ]
    if pitch_tendency == "tends_sharp":
        parts.append("Overall pitch tends sharp.")
    elif pitch_tendency == "tends_flat":
        parts.append("Overall pitch tends flat.")
    else:
        parts.append("Overall pitch center is balanced.")

    if abs(tuning_offset_cents) >= 10.0:
        comp_state = "compensated" if tuning_compensated else "uncompensated"
        parts.append(f"Global tuning offset {tuning_offset_cents:+.1f} cents ({comp_state}).")
    return " ".join(parts)


def analyze_intonation_from_contour(
    user_contour: Any,
    *,
    key: str | None = None,
    orig_contour: Any | None = None,
    original_key: str | None = None,
    compensate_tuning: bool | None = None,
    audio_path: Path | None = None,
    include_contour: bool = True,
    pitch_engine: str | None = None,
    min_voiced_frames: int = 15,
) -> IntonationReport:
    """Analyze vocal intonation from a `(N, 3)` pitch contour (or `.npy` path)."""
    cleaned_key = key.strip() if key and key.strip() else None
    if cleaned_key is not None:
        parse_key_name(cleaned_key)

    cleaned_orig_key = original_key.strip() if original_key and original_key.strip() else None
    if cleaned_orig_key is not None:
        parse_key_name(cleaned_orig_key)

    np = _import_numpy()
    user_arr = _coerce_pitch_contour(user_contour)
    orig_arr = _coerce_pitch_contour(orig_contour) if orig_contour is not None else None

    align_res = KeyAligner().align_user_vocal(
        user_arr,
        orig_arr,
        original_key=cleaned_orig_key,
        pitch_engine=pitch_engine,
        min_voiced_frames=min_voiced_frames,
    )

    quantized = segment_pitch_contour(user_arr, audio_path=audio_path)
    if not quantized.notes:
        raise ValueError("No sustained vocal notes detected for intonation analysis.")

    user_times, user_midi = _extract_voiced_midi(user_arr)
    use_dtw = orig_arr is not None and align_res.mode == "dtw"
    mode: IntonationMode = "reference_dtw" if use_dtw else "key_scale"
    effective_compensate = (
        (mode == "reference_dtw") if compensate_tuning is None else bool(compensate_tuning)
    )

    raw_resolved_key = cleaned_key or align_res.target_key or "C Major"
    resolved_pc, resolved_mode = parse_key_name(raw_resolved_key)
    canonical_key = format_key_name(resolved_pc, resolved_mode)
    scale_pcs = get_scale_pitch_classes(canonical_key)
    tonic_pc, jianpu_key_header, prefer_flats = resolve_jianpu_tonic(canonical_key)

    ref_map_times: Any | None = None
    ref_map_midi: Any | None = None
    integer_shift = 0

    if mode == "reference_dtw":
        orig_times, orig_midi = _extract_voiced_midi(orig_arr)
        raw_shift = (
            float(align_res.raw_semitone_diff)
            if align_res.raw_semitone_diff is not None
            else 0.0
        )
        integer_shift = round(raw_shift)
        raw_offset = round((raw_shift - float(integer_shift)) * 100.0, 2)
        tuning_offset_cents = max(-50.0, min(50.0, raw_offset))

        ref_map_times, ref_map_midi = _build_dtw_ref_midi_map(
            user_times,
            user_midi,
            orig_times,
            orig_midi,
            raw_shift,
        )

        note_spans: list[tuple[float, float, float]] = []
        for q_note in quantized.notes:
            note_spans.extend(
                _split_note_by_reference_transitions(
                    q_note,
                    user_times,
                    ref_map_times,
                    ref_map_midi,
                )
            )
    else:
        note_spans = [(n.start_sec, n.end_sec, n.raw_midi) for n in quantized.notes]

    extracted_cores: list[tuple[float, float, Any, float, float]] = []
    for start_sec, end_sec, fallback_midi in note_spans:
        core_times, sung_midi, stability_cents = _extract_note_core(
            user_times,
            user_midi,
            start_sec,
            end_sec,
            fallback_midi,
        )
        extracted_cores.append((start_sec, end_sec, core_times, sung_midi, stability_cents))

    if mode == "key_scale":
        tuning_offset_cents = _estimate_tuning_offset_cents(
            [item[3] for item in extracted_cores]
        )

    tuning_offset_semitones = (
        tuning_offset_cents / 100.0 if effective_compensate else 0.0
    )

    preliminary_notes: list[
        tuple[float, float, float, int, float, float, float, bool, NoteIntonationStatus]
    ] = []
    for start_sec, end_sec, core_times, sung_midi, stability_cents in extracted_cores:
        adj_sung_midi = sung_midi - tuning_offset_semitones
        if mode == "reference_dtw" and ref_map_times is not None and ref_map_midi is not None:
            matched_ref_midis = _lookup_ref_midi(core_times, ref_map_times, ref_map_midi)
            expected_midi = round(float(np.median(matched_ref_midis)) + float(integer_shift))
        else:
            expected_midi = nearest_scale_midi(adj_sung_midi, scale_pcs)

        cents_error = round((adj_sung_midi - float(expected_midi)) * 100.0, 1)
        raw_cents_error = round((sung_midi - float(expected_midi)) * 100.0, 1)
        in_scale = (round(adj_sung_midi) % 12) in scale_pcs
        note_status = classify_cents_error(cents_error)
        preliminary_notes.append(
            (
                start_sec,
                end_sec,
                sung_midi,
                expected_midi,
                cents_error,
                raw_cents_error,
                stability_cents,
                in_scale,
                note_status,
            )
        )

    median_expected = float(statistics.median(item[3] for item in preliminary_notes))
    octave_floor = math.floor((median_expected - float(tonic_pc)) / 12.0)
    base_tonic_midi = octave_floor * 12 + (tonic_pc % 12)

    note_results: list[NoteIntonation] = []
    for (
        start_sec,
        end_sec,
        sung_midi,
        expected_midi,
        cents_error,
        raw_cents_error,
        stability_cents,
        in_scale,
        note_status,
    ) in preliminary_notes:
        degree, oct_shift = midi_to_jianpu_token(
            expected_midi,
            base_tonic_midi=base_tonic_midi,
            prefer_flats=prefer_flats,
        )
        jianpu_degree = _format_jianpu_degree(degree, oct_shift)
        note_results.append(
            NoteIntonation(
                start_sec=round(start_sec, 4),
                end_sec=round(end_sec, 4),
                sung_midi=round(sung_midi, 3),
                sung_note=midi_to_note_name(sung_midi),
                expected_midi=expected_midi,
                expected_note=midi_to_note_name(float(expected_midi)),
                jianpu_degree=jianpu_degree,
                cents_error=cents_error,
                raw_cents_error=raw_cents_error,
                stability_cents=round(stability_cents, 2),
                in_scale=in_scale,
                status=note_status,
            )
        )

    note_count = len(note_results)
    in_tune_ratio = round(
        sum(1 for item in note_results if item.status == "in_tune") / float(note_count),
        4,
    )
    scale_adherence_ratio = round(
        sum(1 for item in note_results if item.in_scale) / float(note_count),
        4,
    )
    mean_abs_cents_error = round(
        sum(abs(item.cents_error) for item in note_results) / float(note_count),
        2,
    )
    mean_signed = sum(item.cents_error for item in note_results) / float(note_count)
    if mean_signed > 10.0:
        pitch_tendency: PitchTendency = "tends_sharp"
    elif mean_signed < -10.0:
        pitch_tendency = "tends_flat"
    else:
        pitch_tendency = "balanced"

    median_stability_cents = round(
        float(statistics.median(item.stability_cents for item in note_results)),
        2,
    )

    acc_component = max(0.0, 100.0 - mean_abs_cents_error * 1.25)
    in_tune_component = in_tune_ratio * 100.0
    if mode == "key_scale":
        third_component = scale_adherence_ratio * 100.0
    else:
        third_component = max(0.0, 100.0 - median_stability_cents * 1.0)
    raw_score = 0.55 * acc_component + 0.30 * in_tune_component + 0.15 * third_component
    overall_score = round(max(0.0, min(100.0, raw_score)), 1)

    deviations = sorted(
        (item for item in note_results if item.status != "in_tune"),
        key=lambda item: (-abs(item.cents_error), item.start_sec),
    )
    highlights = [
        IntonationHighlight(
            start_sec=item.start_sec,
            end_sec=item.end_sec,
            sung_note=item.sung_note,
            expected_note=item.expected_note,
            jianpu_degree=item.jianpu_degree,
            cents_error=item.cents_error,
            status=item.status,
            message=(
                f"At {item.start_sec:.1f}s ({item.expected_note} / {item.jianpu_degree}): "
                f"{item.status.replace('_', ' ')} ({item.cents_error:+.0f} cents)"
            ),
        )
        for item in deviations[:_MAX_HIGHLIGHTS]
    ]

    summary = _build_coaching_summary(
        mode=mode,
        canonical_key=canonical_key,
        jianpu_key_header=jianpu_key_header,
        overall_score=overall_score,
        in_tune_ratio=in_tune_ratio,
        note_count=note_count,
        mean_abs_cents_error=mean_abs_cents_error,
        pitch_tendency=pitch_tendency,
        tuning_offset_cents=tuning_offset_cents,
        tuning_compensated=effective_compensate,
    )

    contour_points: list[ContourPoint] = []
    if include_contour:
        contour_points = _build_contour_points(
            user_times,
            user_midi,
            notes=note_results,
            tuning_offset_semitones=tuning_offset_semitones,
            mode=mode,
            ref_map_times=ref_map_times,
            ref_map_midi=ref_map_midi,
            integer_shift=integer_shift,
            scale_pcs=scale_pcs,
        )

    return IntonationReport(
        mode=mode,
        key=canonical_key,
        jianpu_key_header=jianpu_key_header,
        overall_score=overall_score,
        in_tune_ratio=in_tune_ratio,
        scale_adherence_ratio=scale_adherence_ratio,
        mean_abs_cents_error=mean_abs_cents_error,
        median_stability_cents=median_stability_cents,
        tuning_offset_cents=tuning_offset_cents,
        tuning_compensated=effective_compensate,
        pitch_tendency=pitch_tendency,
        vocal_range=align_res.vocal_range,
        semitone_shift=align_res.semitone_shift,
        octave_offset=align_res.octave_offset,
        matched_segment=align_res.matched_segment if mode == "reference_dtw" else None,
        note_count=note_count,
        notes=note_results,
        highlights=highlights,
        summary=summary,
        contour_points=contour_points,
        pitch_engine=pitch_engine or align_res.pitch_engine,
    )


def analyze_intonation_audio(
    user_audio_path: Path,
    *,
    tracker: CrepePitchTracker,
    key: str | None = None,
    orig_pitch_npy: Path | None = None,
    orig_audio_path: Path | None = None,
    original_key: str | None = None,
    compensate_tuning: bool | None = None,
    include_contour: bool = True,
    backend: PitchBackend = "auto",
) -> IntonationReport:
    """Extract pitch contours from audio files and evaluate user vocal intonation."""
    if key is not None and key.strip():
        parse_key_name(key)
    if original_key is not None and original_key.strip():
        parse_key_name(original_key)

    user_path = Path(user_audio_path)
    user_contour, engine_name, _provider, _dur = tracker.extract_contour(
        user_path,
        backend=backend,
    )

    orig_contour: Any | None = None
    if orig_pitch_npy is not None and Path(orig_pitch_npy).is_file():
        orig_contour = load_pitch_contour(Path(orig_pitch_npy))
    elif orig_audio_path is not None and Path(orig_audio_path).is_file():
        orig_contour, _ref_engine, _ref_provider, _ref_dur = tracker.extract_contour(
            Path(orig_audio_path),
            backend=backend,
        )

    return analyze_intonation_from_contour(
        user_contour,
        key=key,
        orig_contour=orig_contour,
        original_key=original_key,
        compensate_tuning=compensate_tuning,
        audio_path=user_path,
        include_contour=include_contour,
        pitch_engine=engine_name,
    )
