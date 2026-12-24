"""Key inference and 'sing a phrase' vocal alignment adapter (docs/design.md §2.6).

Target runtime: CPU (Krumhansl-Schmuckler key estimation + Subsequence DTW over
interval-difference contours produced by the shared CREPE engine).
Heavy imports (`librosa`, `numpy`) remain lazy inside methods.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rameau.engines import EngineInfo, EngineNotInstalledError
from rameau.engines.chordino import ChordSegment
from rameau.engines.crepe_pitch import (
    CrepePitchTracker,
    PitchBackend,
    load_pitch_contour,
    midi_to_note_name,
)
from rameau.services.music_theory import (
    build_chord_pitch_profile,
    estimate_key_from_profile,
    fold_semitone_shift,
    parse_key_name,
    rank_keys_from_profile,
    transpose_key,
)

ENGINE_INFO = EngineInfo(
    name="key_align",
    target_device="CPU (librosa / Essentia + reused CREPE)",
    design_section="docs/design.md §2.6",
    extra_group="audio",
)

AlignmentMode = Literal["dtw", "chroma_fallback"]

_CHORD_BLEND_WEIGHT = 0.65
_AUDIO_BLEND_WEIGHT = 0.35
_MEDIAN_FILTER_WINDOW = 5
_CHROMA_SIGMA_SEMITONES = 0.25
_DTW_TARGET_HOP_SEC = 0.05
_DTW_MAX_INTERVAL_SEMITONES = 12.0
_DTW_SUBSEQ_LENGTH_RATIO = 1.15
_DTW_OFF_DIAG_PENALTY = 0.1
_DTW_CONFIDENCE_DECAY = 0.35
_DTW_IQR_WEIGHT = 0.5
_TOP_CANDIDATE_KEYS = 3


@dataclass(frozen=True, slots=True)
class KeyEstimate:
    """Detected song key with confidence score."""

    key: str
    confidence: float


@dataclass(frozen=True, slots=True)
class VocalRange:
    """Outlier-resistant vocal pitch range summary across voiced frames."""

    min_midi: float
    max_midi: float
    median_midi: float
    min_note: str
    max_note: str
    median_note: str
    voiced_duration_sec: float


@dataclass(frozen=True, slots=True)
class CandidateKey:
    """Candidate target key with confidence and optional folded shift from original key."""

    key: str
    confidence: float
    suggested_shift: int | None = None


@dataclass(frozen=True, slots=True)
class MatchedSegment:
    """Matched subsequence time span and mean interval distance in the reference contour."""

    start_sec: float
    end_sec: float
    distance: float


@dataclass(frozen=True, slots=True)
class VocalAlignmentResult:
    """Estimated key and semitone shift aligning a user's sung phrase to the song."""

    mode: AlignmentMode
    semitone_shift: int | None
    raw_semitone_diff: float | None
    octave_offset: int
    original_key: str | None
    target_key: str | None
    confidence: float
    vocal_range: VocalRange
    matched_segment: MatchedSegment | None
    candidate_keys: list[CandidateKey]
    pitch_engine: str | None = None


def _import_numpy() -> Any:
    """Lazily import numpy or raise EngineNotInstalledError."""
    try:
        import numpy as np
    except ImportError as exc:
        raise EngineNotInstalledError(
            "numpy is not installed. Install optional 'audio' extra (`uv sync --extra audio`)."
        ) from exc
    return np


def _normalize_l1(vec: Sequence[float]) -> list[float]:
    total = sum(vec)
    if total <= 0.0:
        return [0.0] * len(vec)
    return [float(v) / total for v in vec]


def _extract_audio_chroma_profile(audio_path: Path) -> list[float] | None:
    """Lazily compute a 12-bin mean CQT chroma vector using librosa, or None if unavailable."""
    if not audio_path.is_file():
        return None
    try:
        import librosa
    except ImportError:
        return None

    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    if y.size == 0:
        return None

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    if chroma.size == 0:
        return None

    mean_chroma = chroma.mean(axis=1)
    profile = [max(0.0, float(v)) for v in mean_chroma]
    if len(profile) != 12 or sum(profile) <= 0.0:
        return None
    return profile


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
    """Apply a pure-numpy edge-padded 1D sliding median filter to remove octave spikes."""
    np = _import_numpy()
    n = int(values.shape[0])
    if n < 3 or window <= 1:
        return values.copy()
    k = min(window, n if n % 2 == 1 else n - 1)
    pad = k // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(windows, axis=1)


def _extract_voiced_midi(contour: Any) -> tuple[Any, Any, Any, float]:
    """Extract cleaned voiced `(times, midi, confidences, voiced_duration_sec)` from `(N, 3)`."""
    np = _import_numpy()
    if contour.shape[0] == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, 0.0

    times = contour[:, 0].astype(np.float64, copy=False)
    freqs = contour[:, 1].astype(np.float64, copy=False)
    confs = contour[:, 2].astype(np.float64, copy=False)

    if times.size >= 2 and bool(np.any(np.diff(times) < 0.0)):
        order = np.argsort(times, kind="stable")
        times = times[order]
        freqs = freqs[order]
        confs = confs[order]

    voiced_mask = np.isfinite(times) & np.isfinite(freqs) & (freqs > 0.0)
    voiced_indices = np.flatnonzero(voiced_mask)
    if voiced_indices.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, 0.0

    v_times = times[voiced_indices]
    v_freqs = freqs[voiced_indices]
    raw_confs = confs[voiced_indices]
    v_confs = np.where(np.isfinite(raw_confs) & (raw_confs > 0.0), raw_confs, 1.0)

    if times.size >= 2:
        dt = np.diff(times)
        pos_dt = dt[np.isfinite(dt) & (dt > 0.0)]
        hop_sec = float(np.median(pos_dt)) if pos_dt.size > 0 else 0.01
    else:
        hop_sec = 0.01
    voiced_duration_sec = round(float(v_freqs.size) * hop_sec, 3)

    v_midi_raw = 69.0 + 12.0 * np.log2(v_freqs / 440.0)
    breaks = np.flatnonzero(np.diff(voiced_indices) > 1) + 1
    segments = np.split(v_midi_raw, breaks)
    v_midi = np.concatenate(
        [_median_filter_1d(seg, window=_MEDIAN_FILTER_WINDOW) for seg in segments]
    )
    return v_times, v_midi, v_confs, voiced_duration_sec


def _compute_soft_chroma_profile(v_midi: Any, v_confs: Any) -> list[float]:
    """Compute a 12-bin confidence-weighted soft Gaussian pitch-class histogram."""
    np = _import_numpy()
    pc_float = np.mod(v_midi, 12.0)
    bins = np.arange(12, dtype=np.float64)
    raw_dist = np.abs(pc_float[:, None] - bins[None, :])
    circ_dist = np.minimum(raw_dist, 12.0 - raw_dist)
    kernel = np.exp(-0.5 * np.square(circ_dist / _CHROMA_SIGMA_SEMITONES))
    chroma = np.sum(v_confs[:, None] * kernel, axis=0)
    return [float(val) for val in chroma]


def _downsample_voiced_sequence(
    times: Any,
    midi: Any,
    *,
    target_hop_sec: float = _DTW_TARGET_HOP_SEC,
) -> tuple[Any, Any]:
    """Downsample active voiced frames to a uniform ~20 Hz (50ms) median sequence."""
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


def _suggested_shift_between_keys(candidate_key: str, orig_key_pc: int | None) -> int | None:
    if orig_key_pc is None:
        return None
    cand_pc, _cand_mode = parse_key_name(candidate_key)
    raw_diff = float((cand_pc - orig_key_pc) % 12)
    folded, _oct = fold_semitone_shift(raw_diff)
    return folded


class KeyAligner:
    """Lazy adapter for original key detection and DTW-based semitone shift estimation."""

    def estimate_key(
        self,
        audio_path: Path | None = None,
        chords: Sequence[ChordSegment] | None = None,
    ) -> KeyEstimate:
        """Estimate the original musical key from chords and/or audio CQT chroma profile."""
        if audio_path is None and not chords:
            raise ValueError("At least one of 'audio_path' or 'chords' must be provided.")

        chord_profile: list[float] | None = None
        if chords:
            tuples = [(seg.start_sec, seg.end_sec, seg.chord) for seg in chords]
            candidate = build_chord_pitch_profile(tuples)
            if sum(candidate) > 0.0:
                chord_profile = _normalize_l1(candidate)

        audio_profile: list[float] | None = None
        if audio_path is not None:
            path = Path(audio_path)
            if not path.is_file() and not chords:
                raise ValueError(f"Audio file not found: {path}")
            raw_audio = _extract_audio_chroma_profile(path)
            if raw_audio is not None:
                audio_profile = _normalize_l1(raw_audio)

        if chord_profile is not None and audio_profile is not None:
            blended = [
                (_CHORD_BLEND_WEIGHT * c) + (_AUDIO_BLEND_WEIGHT * a)
                for c, a in zip(chord_profile, audio_profile, strict=True)
            ]
        elif chord_profile is not None:
            blended = chord_profile
        elif audio_profile is not None:
            blended = audio_profile
        elif chords:
            return KeyEstimate(key="C Major", confidence=0.0)
        else:
            raise EngineNotInstalledError(
                "Audio-only key estimation requires optional 'audio' extra ('librosa')."
            )

        key, confidence = estimate_key_from_profile(blended)
        return KeyEstimate(key=key, confidence=confidence)

    def align_user_vocal(
        self,
        user_pitch: Path | Any,
        orig_pitch: Path | Any | None = None,
        *,
        original_key: str | None = None,
        pitch_engine: str | None = None,
        min_voiced_frames: int = 15,
    ) -> VocalAlignmentResult:
        """Align a user's vocal contour via Subsequence DTW or pitch-class chroma fallback."""
        if min_voiced_frames <= 0:
            raise ValueError(f"min_voiced_frames must be positive, got {min_voiced_frames!r}")

        cleaned_original_key = (
            original_key.strip() if original_key and original_key.strip() else None
        )
        orig_key_pc: int | None = None
        if cleaned_original_key is not None:
            orig_key_pc, _orig_mode = parse_key_name(cleaned_original_key)

        np = _import_numpy()
        user_contour = _coerce_pitch_contour(user_pitch)
        user_times, user_midi, user_confs, voiced_duration_sec = _extract_voiced_midi(
            user_contour
        )
        if user_midi.size < min_voiced_frames:
            raise ValueError(
                f"Insufficient voiced singing detected ({int(user_midi.size)} frames; "
                f"need at least {min_voiced_frames})."
            )

        p5, p50, p95 = (float(val) for val in np.percentile(user_midi, [5.0, 50.0, 95.0]))
        vocal_range = VocalRange(
            min_midi=round(p5, 2),
            max_midi=round(p95, 2),
            median_midi=round(p50, 2),
            min_note=midi_to_note_name(p5),
            max_note=midi_to_note_name(p95),
            median_note=midi_to_note_name(p50),
            voiced_duration_sec=voiced_duration_sec,
        )

        chroma_12 = _compute_soft_chroma_profile(user_midi, user_confs)
        ranked_keys = rank_keys_from_profile(chroma_12, top_k=_TOP_CANDIDATE_KEYS)
        candidate_keys = [
            CandidateKey(
                key=cand_key,
                confidence=round(score, 4),
                suggested_shift=_suggested_shift_between_keys(cand_key, orig_key_pc),
            )
            for cand_key, score in ranked_keys
        ]

        orig_times: Any | None = None
        orig_midi: Any | None = None
        if orig_pitch is not None:
            orig_contour = _coerce_pitch_contour(orig_pitch)
            ref_times, ref_midi, _ref_confs, _ref_dur = _extract_voiced_midi(orig_contour)
            if ref_midi.size >= min_voiced_frames:
                orig_times = ref_times
                orig_midi = ref_midi

        if orig_times is not None and orig_midi is not None:
            _user_ds_times, user_ds_midi = _downsample_voiced_sequence(user_times, user_midi)
            orig_ds_times, orig_ds_midi = _downsample_voiced_sequence(orig_times, orig_midi)
            if user_ds_midi.size >= 2 and orig_ds_midi.size >= 2:
                try:
                    import librosa
                except ImportError as exc:
                    raise EngineNotInstalledError(
                        "Vocal Subsequence DTW alignment requires optional 'audio' extra "
                        "('librosa')."
                    ) from exc

                user_diff = np.clip(
                    np.diff(user_ds_midi),
                    -_DTW_MAX_INTERVAL_SEMITONES,
                    _DTW_MAX_INTERVAL_SEMITONES,
                )
                orig_diff = np.clip(
                    np.diff(orig_ds_midi),
                    -_DTW_MAX_INTERVAL_SEMITONES,
                    _DTW_MAX_INTERVAL_SEMITONES,
                )

                # Bug fix (vocal_intonation_analysis_013):
                # (1) Problem: On equal- or near-equal-length contours containing a wrong
                #     note, running `subseq=True` with zero off-diagonal penalty allowed a
                #     shifted interior slice (stretching a short note across a monotone
                #     wrong-note span) to tie on L1 interval cost with the true full-length
                #     alignment; `argmin` then selected the earlier shifted slice and
                #     returned a biased semitone shift (e.g. -2 / Bb Major instead of 0).
                # (2) Solution: Only enable subsequence DTW when `orig_diff` is genuinely
                #     longer than `user_diff` (> 1.15x), and apply a mild additive penalty
                #     (`_DTW_OFF_DIAG_PENALTY = 0.1`) to off-diagonal steps so diagonal
                #     alignments strictly beat plateau-stretching ties even in subseq mode.
                # (3) Caveats: Keep `_DTW_OFF_DIAG_PENALTY` small (<= 0.15) so genuine
                #     1-2 semitone note transitions under moderate tempo stretch still align;
                #     `mean_step_dist` stays computed from raw interval differences so
                #     confidence calibration is unaffected.
                use_subseq = int(orig_diff.size) > int(user_diff.size) * _DTW_SUBSEQ_LENGTH_RATIO
                step_sizes = np.array([[1, 1], [0, 1], [1, 0]], dtype=np.int64)
                weights_add = np.array(
                    [0.0, _DTW_OFF_DIAG_PENALTY, _DTW_OFF_DIAG_PENALTY],
                    dtype=np.float64,
                )
                _cost, wp = librosa.sequence.dtw(
                    X=user_diff[None, :],
                    Y=orig_diff[None, :],
                    metric="euclidean",
                    step_sizes_sigma=step_sizes,
                    weights_add=weights_add,
                    subseq=use_subseq,
                )

                u_idx = wp[:, 0]
                o_idx = wp[:, 1]
                deltas = np.concatenate(
                    (
                        user_ds_midi[u_idx] - orig_ds_midi[o_idx],
                        user_ds_midi[u_idx + 1] - orig_ds_midi[o_idx + 1],
                    )
                )

                raw_diff = float(np.median(deltas))
                semitone_shift, octave_offset = fold_semitone_shift(raw_diff)

                q75, q25 = (float(val) for val in np.percentile(deltas, [75.0, 25.0]))
                iqr = q75 - q25
                mean_step_dist = float(np.mean(np.abs(user_diff[u_idx] - orig_diff[o_idx])))
                confidence = round(
                    max(
                        0.0,
                        min(
                            1.0,
                            math.exp(
                                -_DTW_CONFIDENCE_DECAY
                                * (mean_step_dist + _DTW_IQR_WEIGHT * iqr)
                            ),
                        ),
                    ),
                    4,
                )

                orig_start_i = int(np.min(o_idx))
                orig_end_i = min(int(np.max(o_idx)) + 1, int(orig_ds_times.size) - 1)
                matched_segment = MatchedSegment(
                    start_sec=round(float(orig_ds_times[orig_start_i]), 3),
                    end_sec=round(float(orig_ds_times[orig_end_i]), 3),
                    distance=round(mean_step_dist, 4),
                )

                if cleaned_original_key is not None:
                    target_key: str | None = transpose_key(cleaned_original_key, semitone_shift)
                    merged_candidates = [
                        CandidateKey(
                            key=target_key,
                            confidence=confidence,
                            suggested_shift=semitone_shift,
                        )
                    ]
                    for cand in candidate_keys:
                        if cand.key != target_key:
                            merged_candidates.append(cand)
                    candidate_keys = merged_candidates[:_TOP_CANDIDATE_KEYS]
                else:
                    target_key = candidate_keys[0].key if candidate_keys else None

                return VocalAlignmentResult(
                    mode="dtw",
                    semitone_shift=semitone_shift,
                    raw_semitone_diff=round(raw_diff, 3),
                    octave_offset=octave_offset,
                    original_key=cleaned_original_key,
                    target_key=target_key,
                    confidence=confidence,
                    vocal_range=vocal_range,
                    matched_segment=matched_segment,
                    candidate_keys=candidate_keys,
                    pitch_engine=pitch_engine,
                )

        # Mode B: Chroma fallback when reference vocal pitch is unavailable or unvoiced.
        top_candidate = candidate_keys[0] if candidate_keys else None
        fallback_target_key = top_candidate.key if top_candidate is not None else None
        fallback_confidence = top_candidate.confidence if top_candidate is not None else 0.0
        fallback_shift = (
            top_candidate.suggested_shift
            if (cleaned_original_key is not None and top_candidate is not None)
            else None
        )
        return VocalAlignmentResult(
            mode="chroma_fallback",
            semitone_shift=fallback_shift,
            raw_semitone_diff=None,
            octave_offset=0,
            original_key=cleaned_original_key,
            target_key=fallback_target_key,
            confidence=fallback_confidence,
            vocal_range=vocal_range,
            matched_segment=None,
            candidate_keys=candidate_keys,
            pitch_engine=pitch_engine,
        )

    def align_vocal_audio(
        self,
        user_audio_path: Path,
        *,
        tracker: CrepePitchTracker,
        orig_pitch_npy: Path | None = None,
        orig_audio_path: Path | None = None,
        original_key: str | None = None,
        backend: PitchBackend = "auto",
    ) -> VocalAlignmentResult:
        """Extract pitch contours from audio files and align the user's vocal clip."""
        if original_key is not None and original_key.strip():
            parse_key_name(original_key)

        user_contour, engine_name, _provider, _dur = tracker.extract_contour(
            Path(user_audio_path),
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

        return self.align_user_vocal(
            user_contour,
            orig_contour,
            original_key=original_key,
            pitch_engine=engine_name,
        )
