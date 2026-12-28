"""Melody pitch-contour segmentation and MIDI rhythm quantization (docs/design.md §2.5).

Target runtime: CPU (pure Python / lazy NumPy + optional librosa onset/beat refinement).
Segments continuous f0 contours into discrete NoteEvents and snaps micro-timed notes
to standard 8th/16th-note grids for readable Jianpu and MIDI/MusicXML export.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rameau.engines import EngineInfo, EngineNotInstalledError

DetailLevel = Literal["clean", "detailed"]

ENGINE_INFO = EngineInfo(
    name="quantizer",
    target_device="CPU",
    design_section="docs/design.md §2.5",
    extra_group="export",
)

_DEFAULT_TEMPO_BPM = 100.0
_MIN_TEMPO_BPM = 65.0
_MAX_TEMPO_BPM = 175.0
_MEDIAN_WINDOW_CLEAN = 7
_MEDIAN_WINDOW_DETAILED = 5
_BRIDGE_MAX_SEMITONES = 0.6
_ONSET_MIN_NOTE_SEC = 0.30
_ONSET_MIN_AFTER_START_SEC = 0.14
_ONSET_MIN_BEFORE_END_SEC = 0.12
_ONSET_DELTA_CLEAN = 0.14
_ONSET_DELTA_DETAILED = 0.08
_RMS_GATE_RATIO_CLEAN = 0.08
_RMS_GATE_RATIO_DETAILED = 0.04
_RMS_FRAME_LENGTH = 1024
_RMS_HOP_LENGTH = 256
_OCTAVE_SPIKE_MAX_SEC = 0.105
_SAME_PITCH_MERGE_MAX_GAP_SEC = 0.08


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
    beat_offset_sec: float = 0.0


def _import_numpy() -> Any:
    """Lazily import numpy or raise EngineNotInstalledError."""
    try:
        import numpy as np
    except ImportError as exc:
        raise EngineNotInstalledError(
            "numpy is not installed. Install optional 'audio' extra (`uv sync --extra audio`)."
        ) from exc
    return np


def _median_filter_1d(values: Any, *, window: int = _MEDIAN_WINDOW_DETAILED) -> Any:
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


def _compute_beat_offset(
    beat_times: list[float],
    tempo_bpm: float,
    *,
    beats_per_bar: int = 4,
) -> float:
    """Return first beat timestamp normalized into `[0, bar_sec)`."""
    bar_sec = float(beats_per_bar) * 60.0 / float(tempo_bpm)
    if not beat_times or not math.isfinite(bar_sec) or bar_sec <= 0.0:
        return 0.0
    first_beat = float(beat_times[0])
    if not math.isfinite(first_beat) or first_beat < 0.0:
        return 0.0
    offset = first_beat % bar_sec
    if abs(offset - bar_sec) < 1e-6:
        offset = 0.0
    return round(offset, 4)


def align_bar_phase_to_chords(
    tempo_bpm: float,
    raw_beat_offset_sec: float,
    chords: Sequence[Any],
    *,
    beats_per_bar: int = 4,
) -> float:
    """Snap downbeat bar phase among beat-grid candidates to align with musical chord changes."""
    if not math.isfinite(tempo_bpm) or tempo_bpm <= 0.0 or beats_per_bar < 1:
        return 0.0

    beat_sec = 60.0 / float(tempo_bpm)
    bar_sec = float(beats_per_bar) * beat_sec
    if not math.isfinite(bar_sec) or bar_sec <= 0.0:
        return 0.0

    raw_offset = (
        float(raw_beat_offset_sec) if math.isfinite(raw_beat_offset_sec) else 0.0
    )
    raw_phase = raw_offset % bar_sec
    if abs(raw_phase - bar_sec) < 1e-6:
        raw_phase = 0.0

    chord_starts: list[float] = []
    for item in chords:
        if isinstance(item, dict):
            label = str(item.get("chord", "")).strip()
            start_val = item.get("start_sec")
            end_val = item.get("end_sec")
        else:
            label = str(getattr(item, "chord", "")).strip()
            start_val = getattr(item, "start_sec", None)
            end_val = getattr(item, "end_sec", None)
        if not label or label == "N" or start_val is None:
            continue
        start_sec = float(start_val)
        if not math.isfinite(start_sec) or start_sec < 0.0:
            continue
        if end_val is not None:
            end_sec = float(end_val)
            if math.isfinite(end_sec) and end_sec <= start_sec:
                continue
        chord_starts.append(start_sec)

    if not chord_starts:
        return round(raw_phase, 4)

    chord_starts.sort()
    b0 = raw_offset % beat_sec
    if abs(b0 - beat_sec) < 1e-6:
        b0 = 0.0

    sigma = 0.22 * beat_sec
    inv_2var = 0.5 / (sigma * sigma)

    def _score_candidate(cand: float) -> float:
        total = 0.0
        for idx, t in enumerate(chord_starts):
            diff = (t - cand) % bar_sec
            circ_dist = min(diff, bar_sec - diff)
            weight = 1.5 if idx == 0 else 1.0
            total += weight * math.exp(-inv_2var * circ_dist * circ_dist)
        return total

    best_cand = raw_phase
    best_score = _score_candidate(raw_phase)
    for k in range(beats_per_bar):
        cand_k = (b0 + k * beat_sec) % bar_sec
        if abs(cand_k - bar_sec) < 1e-6:
            cand_k = 0.0
        score = _score_candidate(cand_k)
        if score > best_score + 1e-9:
            best_score = score
            best_cand = cand_k

    aligned = best_cand % bar_sec
    if abs(aligned - bar_sec) < 1e-6:
        aligned = 0.0
    return round(aligned, 4)


def estimate_tempo_and_beat_offset(
    audio_path: Path,
    *,
    beats_per_bar: int = 4,
) -> tuple[float, float] | None:
    """Lazily estimate `(tempo_bpm, beat_offset_sec)` from an audio file via librosa."""
    path = Path(audio_path)
    if not path.is_file():
        return None

    try:
        import librosa
    except ImportError:
        return None

    np = _import_numpy()
    try:
        y, sr = librosa.load(str(path), sr=22050, mono=True, dtype=np.float32)
    except (OSError, RuntimeError, ValueError):
        return None

    if y.size == 0:
        return None

    try:
        tempo_est, raw_beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
        tempo_arr = np.asarray(tempo_est, dtype=np.float64).reshape(-1)
        if tempo_arr.size == 0 or not math.isfinite(float(tempo_arr[0])) or tempo_arr[0] <= 0.0:
            return None
        tempo_bpm = _fold_tempo_bpm(float(tempo_arr[0]))
        beat_times = [
            float(t)
            for t in np.asarray(raw_beats, dtype=np.float64).reshape(-1)
            if math.isfinite(float(t)) and float(t) >= 0.0
        ]
        beat_offset_sec = _compute_beat_offset(
            beat_times,
            tempo_bpm,
            beats_per_bar=beats_per_bar,
        )
        return tempo_bpm, beat_offset_sec
    except (RuntimeError, ValueError):
        return None


def _extract_audio_rhythm_cues(
    audio_path: Path | None,
    *,
    need_tempo: bool,
    onset_delta: float = _ONSET_DELTA_CLEAN,
) -> tuple[list[float], float | None, list[float], Any | None, Any | None]:
    """Lazily extract onsets, tempo, beat times, and framewise RMS from audio via librosa."""
    if audio_path is None:
        return [], None, [], None, None
    path = Path(audio_path)
    if not path.is_file():
        return [], None, [], None, None

    try:
        import librosa
    except ImportError:
        return [], None, [], None, None

    np = _import_numpy()
    try:
        y, sr = librosa.load(str(path), sr=22050, mono=True, dtype=np.float32)
    except (OSError, RuntimeError, ValueError):
        return [], None, [], None, None

    if y.size == 0:
        return [], None, [], None, None

    rms_vals: Any | None = None
    rms_times: Any | None = None
    try:
        rms_matrix = librosa.feature.rms(
            y=y,
            frame_length=_RMS_FRAME_LENGTH,
            hop_length=_RMS_HOP_LENGTH,
        )
        if rms_matrix.size > 0:
            rms_vals = np.asarray(rms_matrix[0], dtype=np.float32)
            rms_times = np.asarray(
                librosa.frames_to_time(
                    np.arange(rms_vals.size),
                    sr=sr,
                    hop_length=_RMS_HOP_LENGTH,
                ),
                dtype=np.float32,
            )
    except (RuntimeError, ValueError):
        rms_vals = None
        rms_times = None

    onset_times: list[float] = []
    try:
        raw_onsets = librosa.onset.onset_detect(
            y=y,
            sr=sr,
            units="time",
            backtrack=False,
            delta=onset_delta,
        )
        onset_times = sorted(
            float(t)
            for t in np.asarray(raw_onsets, dtype=np.float64).reshape(-1)
            if math.isfinite(float(t)) and float(t) >= 0.0
        )
    except (RuntimeError, ValueError):
        onset_times = []

    estimated_tempo: float | None = None
    beat_times: list[float] = []
    try:
        tempo_est, raw_beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
        beat_times = [
            float(t)
            for t in np.asarray(raw_beats, dtype=np.float64).reshape(-1)
            if math.isfinite(float(t)) and float(t) >= 0.0
        ]
        if need_tempo:
            tempo_arr = np.asarray(tempo_est, dtype=np.float64).reshape(-1)
            if tempo_arr.size > 0 and math.isfinite(float(tempo_arr[0])) and tempo_arr[0] > 0.0:
                estimated_tempo = _fold_tempo_bpm(float(tempo_arr[0]))
    except (RuntimeError, ValueError):
        estimated_tempo = None
        beat_times = []

    return onset_times, estimated_tempo, beat_times, rms_vals, rms_times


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


def _split_segment_at_rms_valleys(
    seg_indices: list[int],
    times: Any,
    hop_sec: float,
    local_rms: Any | None,
) -> tuple[list[list[int]], list[float]]:
    """Split a sustained same-pitch segment (>=0.34s) at deep vocal syllable RMS valleys.

    Smooth sonorant repeated syllables on the same pitch (e.g. "can you" on G3-G3) often
    lack a sharp percussive spectral onset, but exhibit a clear amplitude dip (<=60% of
    the preceding syllable peak) followed by a distinct vowel rebound (>=1.18x the valley).
    """
    if local_rms is None or len(seg_indices) < 6:
        return [seg_indices], []

    np = _import_numpy()
    min_seg_dur = 0.34
    min_side_dur = 0.14
    max_valley_to_left_peak = 0.60
    min_right_peak_to_valley = 1.18

    result: list[list[int]] = []
    split_times: list[float] = []
    pending = seg_indices

    while len(pending) >= 6:
        seg_start = float(times[pending[0]])
        seg_end = float(times[pending[-1]]) + hop_sec
        if (seg_end - seg_start) < min_seg_dur:
            result.append(pending)
            break

        seg_t = np.asarray(times[pending], dtype=np.float64)
        seg_r = np.asarray(local_rms[pending], dtype=np.float64)
        if not bool(np.all(np.isfinite(seg_r))):
            result.append(pending)
            break

        # Light 3-frame moving average to ignore single-frame jitter.
        if seg_r.size >= 5:
            kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
            smooth_r = np.convolve(np.pad(seg_r, (1, 1), mode="edge"), kernel, mode="valid")
        else:
            smooth_r = seg_r

        best_pos: int | None = None
        best_depth = 0.0
        for pos in range(2, len(pending) - 2):
            t_cur = float(seg_t[pos])
            if (t_cur - seg_start) < min_side_dur or (seg_end - t_cur) < min_side_dur:
                continue
            v = float(smooth_r[pos])
            if v <= 1e-6:
                continue
            # Local minimum check within +-2 frames.
            if v > float(smooth_r[pos - 1]) or v > float(smooth_r[pos + 1]):
                continue
            left_peak = float(np.max(smooth_r[:pos]))
            right_peak = float(np.max(smooth_r[pos + 1 :]))
            if (
                left_peak > 1e-6
                and v <= (max_valley_to_left_peak * left_peak)
                and right_peak >= (min_right_peak_to_valley * v)
            ):
                depth = (left_peak - v) / left_peak
                if depth > best_depth:
                    best_depth = depth
                    best_pos = pos

        if best_pos is None:
            result.append(pending)
            break

        split_times.append(float(seg_t[best_pos]))
        result.append(pending[:best_pos])
        pending = pending[best_pos:]
    else:
        if pending:
            result.append(pending)

    return result, split_times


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
    beat_sec = 60.0 / tempo_bpm
    step_beats = 4.0 / float(grid_subdivision)
    max_consonant_gap_sec = min(0.12, 0.30 * beat_sec)

    snapped: list[list[Any]] = []
    n_notes = len(raw_notes)
    for idx, (start_sec, end_sec, midi_int, raw_midi, conf) in enumerate(raw_notes):
        raw_start_beat = max(0.0, start_sec * beats_per_sec)
        raw_dur_beats = max(0.0, (end_sec - start_sec) * beats_per_sec)
        eff_dur_beats = raw_dur_beats

        # On 16th-note grids, brief unvoiced consonant closures (<=120ms) between
        # consecutive syllables shorten 8th-note vowels right onto the 0.375b rounding
        # boundary, causing identical phrases to jitter between 16th and 8th notes.
        # Credit the short consonant gap ONLY for borderline [0.25b, 0.50b) notes,
        # capped strictly at 0.50b so real 16ths (<0.25b) and >=8th notes stay untouched.
        if (
            step_beats <= 0.25 + 1e-9
            and 0.25 <= raw_dur_beats < 0.50
            and idx + 1 < n_notes
        ):
            next_start_sec = raw_notes[idx + 1][0]
            gap_sec = next_start_sec - end_sec
            if 0.0 < gap_sec <= max_consonant_gap_sec:
                ioi_beats = (next_start_sec - start_sec) * beats_per_sec
                if ioi_beats >= 0.375:
                    eff_dur_beats = min(0.50, ioi_beats)

        q_start = round(raw_start_beat / step_beats) * step_beats
        q_beats = max(step_beats, round(eff_dur_beats / step_beats) * step_beats)

        if snapped:
            prev = snapped[-1]
            prev_start = float(prev[5])
            prev_beats = float(prev[6])
            prev_end = prev_start + prev_beats
            raw_ioi_beats = (start_sec - float(prev[0])) * beats_per_sec

            if q_start <= prev_start + 1e-9:
                # Two notes snapped onto the same beat slot: keep prev >= step and advance curr.
                if prev_beats > step_beats + 1e-9:
                    prev[6] = step_beats
                q_start = prev_start + float(prev[6])
            elif q_start < prev_end - 1e-9:
                # If prev is an 8th note (0.50b) backed by a genuine >=0.375b IOI and
                # opposite-direction rounding pinched the gap by one 16th step, advance
                # q_start instead of crushing prev down to a 16th note.
                if (
                    step_beats <= 0.25 + 1e-9
                    and abs(prev_beats - 0.50) < 1e-6
                    and raw_ioi_beats >= 0.375
                    and (prev_end - q_start) <= step_beats + 1e-9
                ):
                    q_start = prev_end
                else:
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


def _suppress_octave_jump_segments(
    segments: list[list[int]],
    times: Any,
    midi_track: Any,
    hop_sec: float,
    *,
    pitch_change_semitones: float,
    confs: Any | None = None,
    local_rms: Any | None = None,
    p90_rms: float | None = None,
) -> list[list[int]]:
    """Heal or suppress harmonic-lock jumps (+-12st 2nd harmonic, +19st 3rd harmonic).

    Brief <=100ms octave spikes or silence-floor noise frames between differing or
    gap-separated neighbors are dropped rather than welded across silence; sustained
    high-energy <=450ms harmonic locks (e.g. CREPE jumping to 3*f0 = +19.02st on a
    bright vowel while both neighbors stay on f0) are folded back to the fundamental.
    """
    if len(segments) < 3:
        return segments
    np = _import_numpy()
    segs = [list(s) for s in segments]
    harmonic_lock_max_sec = 0.45
    changed = True
    while changed and len(segs) >= 3:
        changed = False
        out: list[list[int]] = []
        i = 0
        while i < len(segs):
            if 0 < i < len(segs) - 1 and out:
                prev_seg = out[-1]
                cur_seg = segs[i]
                next_seg = segs[i + 1]
                dur_cur = (float(times[cur_seg[-1]]) + hop_sec) - float(times[cur_seg[0]])
                if dur_cur <= harmonic_lock_max_sec:
                    m_prev = float(np.median(midi_track[prev_seg]))
                    m_cur = float(np.median(midi_track[cur_seg]))
                    m_next = float(np.median(midi_track[next_seg]))
                    d_prev = m_cur - m_prev
                    d_next = m_cur - m_next
                    is_octave_jump = (
                        abs(m_prev - m_next) <= 3.5
                        and 10.5 <= abs(d_prev) <= 13.5
                        and 10.5 <= abs(d_next) <= 13.5
                        and (d_prev * d_next) > 0.0
                    )
                    is_third_harmonic_jump = (
                        abs(m_prev - m_next) <= 3.5
                        and 17.5 <= d_prev <= 20.5
                        and 17.5 <= d_next <= 20.5
                    )
                    if is_octave_jump or is_third_harmonic_jump:
                        gap_left = max(
                            0.0, float(times[cur_seg[0]]) - (float(times[prev_seg[-1]]) + hop_sec)
                        )
                        gap_right = max(
                            0.0, float(times[next_seg[0]]) - (float(times[cur_seg[-1]]) + hop_sec)
                        )
                        # Guard against welding two distinct words across a silent consonant gap
                        # via brief, low-confidence, or silence-floor +19st noise frames.
                        if is_third_harmonic_jump:
                            cur_conf = (
                                float(np.median(confs[cur_seg])) if confs is not None else 0.8
                            )
                            cur_rms_ok = True
                            if (
                                local_rms is not None
                                and p90_rms is not None
                                and p90_rms > 1e-6
                            ):
                                cur_rms_ok = float(np.max(local_rms[cur_seg])) >= 0.20 * p90_rms
                            if dur_cur < 0.06 or cur_conf < 0.60 or not cur_rms_ok:
                                i += 1
                                changed = True
                                continue

                        target_mid = 0.5 * (m_prev + m_next)
                        shift = (
                            -19.01955
                            if is_third_harmonic_jump
                            else round((target_mid - m_cur) / 12.0) * 12.0
                        )
                        if (
                            abs(m_prev - m_next) < pitch_change_semitones
                            and gap_left <= 0.12
                            and gap_right <= 0.12
                        ):
                            midi_track[cur_seg] = midi_track[cur_seg] + shift
                            out[-1] = prev_seg + cur_seg + next_seg
                            i += 2
                            changed = True
                            continue
                        if dur_cur <= _OCTAVE_SPIKE_MAX_SEC and is_octave_jump:
                            # Brief octave spike between differing notes: drop as before.
                            i += 1
                            changed = True
                            continue
                        # Longer harmonic lock on a real sung vowel: fold back to fundamental!
                        midi_track[cur_seg] = midi_track[cur_seg] + shift
                        out.append(cur_seg)
                        i += 1
                        changed = True
                        continue
            out.append(segs[i])
            i += 1
        segs = out
    return segs


def _coalesce_vibrato_segments(
    segments: list[list[int]],
    times: Any,
    midi_track: Any,
    hop_sec: float,
    onset_times: list[float],
) -> list[list[int]]:
    """Merge contiguous short segments oscillating periodically (vocal vibrato).

    Supports both standard singing vibrato (>=3 short segments within <=1.35st,
    >=1 reversal) and wide theatrical/operatic vibrato (>=4 short segments within
    <=2.40st with >=2 alternating direction reversals), while leaving monotonic
    scale passages and distinct words separated by onsets untouched.
    """
    if len(segments) < 2:
        return segments
    np = _import_numpy()
    medians = [float(np.median(midi_track[s])) for s in segments]
    starts = [float(times[s[0]]) for s in segments]
    ends = [float(times[s[-1]]) + hop_sec for s in segments]
    durs = [e - st for st, e in zip(starts, ends, strict=True)]

    max_vib_seg_dur = 0.16
    max_narrow_seg_dur = 0.14
    max_vib_gap = 0.06
    max_narrow_span_st = 1.35
    max_wide_span_st = 2.40

    out: list[list[int]] = []
    i = 0
    n = len(segments)
    while i < n:
        if durs[i] <= max_vib_seg_dur:
            j = i + 1
            run_min = medians[i]
            run_max = medians[i]
            while j < n:
                gap = max(0.0, starts[j] - ends[j - 1])
                if gap > max_vib_gap or durs[j] > max_vib_seg_dur:
                    break
                # Never merge two separately articulated syllables across an unvoiced break
                # with a fresh vocal onset (e.g. "I" -> "am").
                if gap >= 0.03 and _has_onset_near(
                    onset_times, ends[j - 1] - 0.03, starts[j] + 0.04
                ):
                    break
                cand_min = min(run_min, medians[j])
                cand_max = max(run_max, medians[j])
                if (cand_max - cand_min) > max_wide_span_st:
                    break
                # Stop at a genuine strong audio onset if the pitch jumps noticeably.
                if (
                    abs(medians[j] - medians[j - 1]) >= 0.9
                    and _has_onset_near(onset_times, ends[j - 1] - 0.03, starts[j] + 0.03)
                ):
                    break
                run_min = cand_min
                run_max = cand_max
                j += 1

            run_len = j - i
            span_st = run_max - run_min
            if run_len >= 3:
                diffs = [medians[k + 1] - medians[k] for k in range(i, j - 1)]
                reversals = sum(
                    1 for k in range(len(diffs) - 1) if diffs[k] * diffs[k + 1] < -1e-4
                )
                is_narrow_vib = (
                    span_st <= max_narrow_span_st
                    and all(durs[k] <= max_narrow_seg_dur for k in range(i, j))
                    and (reversals >= 1 or span_st <= 1.0)
                )
                is_wide_periodic_vib = run_len >= 4 and span_st <= max_wide_span_st and reversals >= 2
                if is_narrow_vib or is_wide_periodic_vib:
                    merged_idx: list[int] = []
                    for k in range(i, j):
                        merged_idx.extend(segments[k])
                    out.append(merged_idx)
                    i = j
                    continue
        out.append(segments[i])
        i += 1
    return out


def _coalesce_shattered_short_syllables(
    segments: list[list[int]],
    times: Any,
    midi_track: Any,
    hop_sec: float,
    onset_times: list[float],
    *,
    min_note_sec: float,
    confs: Any | None = None,
    local_rms: Any | None = None,
    p90_rms: float | None = None,
) -> list[list[int]]:
    """Re-merge contiguous sub-threshold micro-fragments of a single short gliding syllable.

    Only touches runs where EVERY fragment is strictly shorter than `min_note_sec` (so
    already-surviving notes are never altered), separated by <=0.02s, spanning <=1.65st,
    totaling [min(0.09, min_note_sec), 0.16s], with strong confidence (>=0.72), audible
    vocal energy (>=0.35 * p90_rms), and no two distinct audio onsets >=0.06s apart.
    """
    if len(segments) < 2:
        return segments
    np = _import_numpy()
    frag_ceil = min(0.095, float(min_note_sec))
    out: list[list[int]] = []
    i = 0
    n = len(segments)
    while i < n:
        s_i = segments[i]
        t_start = float(times[s_i[0]])
        t_end = float(times[s_i[-1]]) + hop_sec
        if (t_end - t_start) < frag_ceil:
            j = i + 1
            m_first = float(np.median(midi_track[s_i]))
            run_min = m_first
            run_max = m_first
            while j < n:
                s_j = segments[j]
                t_js = float(times[s_j[0]])
                t_je = float(times[s_j[-1]]) + hop_sec
                d_j = t_je - t_js
                gap = max(0.0, t_js - t_end)
                if d_j >= frag_ceil or gap > 0.02 or (t_je - t_start) > 0.16:
                    break
                m_j = float(np.median(midi_track[s_j]))
                cand_min = min(run_min, m_j)
                cand_max = max(run_max, m_j)
                if (cand_max - cand_min) > 1.65:
                    break
                if onset_times:
                    lo = bisect.bisect_left(onset_times, t_start - 0.02)
                    hi = bisect.bisect_right(onset_times, t_je + 0.02)
                    if (hi - lo) >= 2 and (onset_times[hi - 1] - onset_times[lo]) >= 0.06:
                        break
                run_min = cand_min
                run_max = cand_max
                t_end = t_je
                j += 1

            total_dur = t_end - t_start
            if j - i >= 2 and total_dur >= min(0.09, float(min_note_sec)):
                merged_idx: list[int] = []
                for k in range(i, j):
                    merged_idx.extend(segments[k])
                conf_ok = True
                if confs is not None:
                    c_arr = np.asarray(confs[merged_idx], dtype=np.float64)
                    c_arr = np.clip(np.where(np.isfinite(c_arr), c_arr, 0.0), 0.0, 1.0)
                    conf_ok = float(np.median(c_arr)) >= 0.72
                rms_ok = True
                if local_rms is not None and p90_rms is not None and p90_rms > 1e-6:
                    rms_ok = float(np.max(local_rms[merged_idx])) >= 0.35 * p90_rms
                if conf_ok and rms_ok:
                    out.append(merged_idx)
                    i = j
                    continue
        out.append(segments[i])
        i += 1
    return out


def _has_onset_near(onset_times: list[float], window_start: float, window_end: float) -> bool:
    """Return True if any audio onset lies in `[window_start, window_end]`."""
    if not onset_times:
        return False
    pos = bisect.bisect_left(onset_times, window_start)
    return pos < len(onset_times) and onset_times[pos] <= window_end


def _absorb_clean_ornaments(
    raw_notes: list[tuple[float, float, int, float, float]],
) -> list[tuple[float, float, int, float, float]]:
    """Drop <0.14s chromatic passing blips between longer notes or <0.12s adjacent grace blips."""
    if len(raw_notes) < 2:
        return raw_notes

    notes = list(raw_notes)
    for _pass in range(2):
        kept: list[tuple[float, float, int, float, float]] = []
        changed = False
        n = len(notes)
        i = 0
        while i < n:
            cur = notes[i]
            cur_dur = cur[1] - cur[0]
            prev_n = kept[-1] if kept else None
            next_n = notes[i + 1] if i + 1 < n else None

            # 1. Passing-ornament drop: <0.14s legato blip smoothly bridging two >=0.18s notes.
            #    Tight <=0.04s gap ensures freshly articulated syllables after a real consonant
            #    silence (e.g. /p/ stop before F4 in "I play piano") are never deleted!
            if prev_n is not None and next_n is not None and cur_dur < 0.14:
                prev_dur = prev_n[1] - prev_n[0]
                next_dur = next_n[1] - next_n[0]
                gap_left = cur[0] - prev_n[1]
                gap_right = next_n[0] - cur[1]
                if (
                    prev_dur >= 0.18
                    and next_dur >= 0.18
                    and gap_left <= 0.04
                    and gap_right <= 0.04
                ):
                    m_p, m_c, m_n = prev_n[2], cur[2], next_n[2]
                    is_monotonic_step = (
                        (m_p < m_c < m_n or m_p > m_c > m_n)
                        and abs(m_n - m_p) <= 4
                        and abs(m_c - m_p) <= 2
                        and abs(m_n - m_c) <= 2
                    )
                    is_chromatic_neighbor = m_p == m_n and abs(m_c - m_p) == 1
                    if is_monotonic_step or is_chromatic_neighbor:
                        changed = True
                        i += 1
                        continue

            # 2. Grace-blip & contiguous <=0.08s scoop-fragment absorption.
            if cur_dur < 0.12:
                absorbed = False
                is_contiguous_scoop = cur_dur <= 0.08
                if (
                    prev_n is not None
                    and abs(cur[2] - prev_n[2]) <= 2
                    and (
                        ((prev_n[1] - prev_n[0]) >= 0.25 and (cur[0] - prev_n[1]) <= 0.06)
                        or (
                            is_contiguous_scoop
                            and (prev_n[1] - prev_n[0]) >= 0.16
                            and (cur[0] - prev_n[1]) <= 0.015
                        )
                    )
                ):
                    if cur[2] == prev_n[2]:
                        kept[-1] = (prev_n[0], cur[1], prev_n[2], prev_n[3], prev_n[4])
                    absorbed = True
                elif (
                    next_n is not None
                    and abs(cur[2] - next_n[2]) <= 2
                    and (
                        ((next_n[1] - next_n[0]) >= 0.25 and (next_n[0] - cur[1]) <= 0.06)
                        or (
                            is_contiguous_scoop
                            and (next_n[1] - next_n[0]) >= 0.16
                            and (next_n[0] - cur[1]) <= 0.015
                        )
                    )
                ):
                    absorbed = True
                if absorbed:
                    changed = True
                    i += 1
                    continue

            kept.append(cur)
            i += 1
        notes = kept
        if not changed:
            break
    return notes


def _is_rearticulated_same_midi(
    prev: tuple[float, float, int, float, float],
    cur: tuple[float, float, int, float, float],
    times: Any | None,
    local_rms: Any | None,
) -> bool:
    """Detect two separately articulated syllables that rounded to the same MIDI integer.

    Requires BOTH a noticeable continuous pitch re-intonation (>=0.65st between raw_midi
    medians) AND a genuine vocal RMS valley (<=60% of prev peak with >=1.15x rebound)
    near the syllable junction, so steady sustained/vibrato vowels still merge cleanly.
    """
    if abs(cur[3] - prev[3]) < 0.65:
        return False
    if times is None or local_rms is None or len(times) == 0:
        return False
    np = _import_numpy()
    junc = 0.5 * (prev[1] + cur[0])
    prev_mask = (times >= prev[0]) & (times <= prev[1])
    cur_mask = (times >= cur[0]) & (times <= cur[1])
    junc_mask = (times >= junc - 0.12) & (times <= junc + 0.06)
    if not (bool(np.any(prev_mask)) and bool(np.any(cur_mask)) and bool(np.any(junc_mask))):
        return False
    prev_peak = float(np.max(local_rms[prev_mask]))
    cur_peak = float(np.max(local_rms[cur_mask]))
    junc_min = float(np.min(local_rms[junc_mask]))
    if prev_peak <= 1e-6 or junc_min <= 1e-6:
        return False
    return junc_min <= 0.60 * prev_peak and cur_peak >= 1.15 * junc_min


def _merge_same_pitch_micro_gaps(
    raw_notes: list[tuple[float, float, int, float, float]],
    onset_times: list[float],
    *,
    times: Any | None = None,
    local_rms: Any | None = None,
) -> list[tuple[float, float, int, float, float]]:
    """Merge adjacent identical-MIDI notes separated by <=0.08s gap without a strong onset."""
    if len(raw_notes) < 2:
        return raw_notes

    merged: list[tuple[float, float, int, float, float]] = [raw_notes[0]]
    for cur in raw_notes[1:]:
        prev = merged[-1]
        gap_sec = cur[0] - prev[1]
        raw_diff = abs(prev[3] - cur[3])
        # Keep strongly snapped onset notes (e.g. raw_midi=66.22 -> 67) distinct from steady
        # target neighbors, while allowing contiguous/micro-gap drifting vocal tails (<=0.90st)
        # on normal in-key notes to merge cleanly.
        is_strongly_snapped_onset = (
            abs(prev[3] - prev[2]) >= 0.55 and raw_diff > 0.35
        )
        if (
            cur[2] == prev[2]
            and gap_sec <= _SAME_PITCH_MERGE_MAX_GAP_SEC + 1e-4
            and not is_strongly_snapped_onset
            and raw_diff <= 0.90
            and not _has_onset_near(onset_times, prev[1] - 0.04, cur[0] + 0.06)
            and not _is_rearticulated_same_midi(prev, cur, times, local_rms)
        ):
            d1 = max(0.01, prev[1] - prev[0])
            d2 = max(0.01, cur[1] - cur[0])
            total_d = d1 + d2
            avg_raw = (prev[3] * d1 + cur[3] * d2) / total_d
            avg_conf = (prev[4] * d1 + cur[4] * d2) / total_d
            merged[-1] = (prev[0], max(prev[1], cur[1]), prev[2], avg_raw, avg_conf)
        else:
            merged.append(cur)
    return merged


_MAJOR_SCALE_INTERVALS: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SCALE_INTERVALS: tuple[int, ...] = (0, 2, 3, 5, 7, 8, 10)


def _resolve_diatonic_scale_pcs(key_name: str | None) -> frozenset[int] | None:
    """Resolve the 7 diatonic pitch classes for a key name (e.g. 'C Major' -> {0,2,4,5,7,9,11})."""
    if not key_name or not str(key_name).strip():
        return None
    try:
        from rameau.services.music_theory import parse_key_name

        tonic_pc, mode = parse_key_name(str(key_name))
    except (ImportError, ValueError):
        return None
    intervals = _MINOR_SCALE_INTERVALS if mode == "minor" else _MAJOR_SCALE_INTERVALS
    return frozenset((tonic_pc + iv) % 12 for iv in intervals)


def _snap_midi_to_key_scale(
    raw_midi: float,
    scale_pcs: frozenset[int] | None,
    *,
    accidental_tol: float = 0.18,
    chord_pcs: frozenset[int] | None = None,
) -> int:
    """Round continuous MIDI with gentle magnetic pull toward in-key diatonic scale degrees.

    If `round(raw_midi)` is already in-key or belongs to the active chord (`chord_pcs`),
    keep it. If it lands on an out-of-key non-chord accidental, preserve the accidental
    ONLY when `abs(raw_midi - nearest) <= accidental_tol` (dead-center intentional
    chromatic pitch); otherwise snap toward the adjacent in-key scale degree in the
    direction of `raw_midi - nearest` (eliminating flat-attack scoop artifacts like
    `63.26 -> #2` instead of `64 = 3` in C Major).
    """
    nearest = round(raw_midi)
    if scale_pcs is None or (nearest % 12) in scale_pcs:
        return nearest
    if chord_pcs is not None and (nearest % 12) in chord_pcs:
        return nearest
    err = raw_midi - float(nearest)
    if abs(err) <= accidental_tol:
        return nearest
    step = 1 if err > 0.0 else -1
    cand = nearest + step
    if (cand % 12) in scale_pcs:
        return cand
    return nearest


def _extract_chord_pc_intervals(
    timed_chords: Sequence[Any] | None,
) -> list[tuple[float, float, frozenset[int]]]:
    """Resolve `(start_sec, end_sec, chord_pcs)` intervals from timed chords."""
    if not timed_chords:
        return []
    from rameau.services.music_theory import chord_pitch_class_weights

    intervals: list[tuple[float, float, frozenset[int]]] = []
    for item in timed_chords:
        if isinstance(item, dict):
            raw_label = item.get("original_chord") or item.get("chord") or ""
            start_val = item.get("start_sec")
            end_val = item.get("end_sec")
        else:
            raw_label = getattr(item, "original_chord", None) or getattr(item, "chord", "")
            start_val = getattr(item, "start_sec", None)
            end_val = getattr(item, "end_sec", None)
        label = str(raw_label).strip()
        if not label or label == "N" or start_val is None or end_val is None:
            continue
        try:
            start_sec = float(start_val)
            end_sec = float(end_val)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start_sec) and math.isfinite(end_sec)) or end_sec <= start_sec:
            continue
        weights = chord_pitch_class_weights(label)
        pcs = frozenset(pc for pc, w in weights.items() if w > 0.0)
        if pcs:
            intervals.append((start_sec, end_sec, pcs))
    intervals.sort(key=lambda entry: (entry[0], entry[1]))
    return intervals


def _resolve_chord_pcs_at(
    midpoint_sec: float,
    chord_intervals: Sequence[tuple[float, float, frozenset[int]]],
) -> frozenset[int] | None:
    """Return active chord pitch classes covering `midpoint_sec`, or `None`."""
    for c_start, c_end, pcs in chord_intervals:
        if c_start <= midpoint_sec < c_end:
            return pcs
        if c_start > midpoint_sec:
            break
    return None


def segment_pitch_contour(
    contour: Any,
    *,
    audio_path: Path | None = None,
    min_note_sec: float | None = None,
    pitch_change_semitones: float = 0.75,
    max_gap_sec: float = 0.06,
    tempo_bpm: float | None = None,
    grid_subdivision: int = 8,
    detail_level: DetailLevel = "clean",
    key_name: str | None = None,
    timed_chords: Sequence[Any] | None = None,
) -> MelodyQuantizationResult:
    """Segment an `(N, 3)` `[time_sec, f0_hz, confidence]` contour into quantized NoteEvents."""
    if detail_level not in {"clean", "detailed"}:
        raise ValueError(
            f"detail_level must be 'clean' or 'detailed', got {detail_level!r}"
        )
    effective_min_note_sec = (
        float(min_note_sec)
        if min_note_sec is not None
        else (0.12 if detail_level == "clean" else 0.08)
    )
    if not math.isfinite(effective_min_note_sec) or effective_min_note_sec <= 0.0:
        raise ValueError(
            f"min_note_sec must be finite and > 0, got {effective_min_note_sec!r}"
        )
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

    onset_delta = _ONSET_DELTA_CLEAN if detail_level == "clean" else _ONSET_DELTA_DETAILED
    onset_times, est_tempo, beat_times, rms_vals, rms_times = _extract_audio_rhythm_cues(
        audio_path,
        need_tempo=(tempo_bpm is None),
        onset_delta=onset_delta,
    )
    resolved_tempo = (
        round(float(tempo_bpm), 2)
        if tempo_bpm is not None
        else (est_tempo if est_tempo is not None else _DEFAULT_TEMPO_BPM)
    )
    if min_note_sec is None and detail_level == "clean":
        # Gentle BPM-adaptive floor for fast tempos (>115 BPM): 0.12s at <=108 BPM,
        # ~0.116s at 112 BPM, ~0.10s at 129 BPM so fast songs keep clean 8th-note vowels
        # without re-introducing short sub-segments on moderate-tempo songs.
        effective_min_note_sec = min(0.12, max(0.09, 12.6 / float(resolved_tempo)))
    beat_offset_sec = _compute_beat_offset(beat_times, resolved_tempo)

    n_frames = int(arr.shape[0])
    if n_frames == 0:
        return MelodyQuantizationResult(
            notes=[],
            tempo_bpm=resolved_tempo,
            grid_subdivision=grid_subdivision,
            duration_sec=0.0,
            beat_offset_sec=beat_offset_sec,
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

    # Relative vocal RMS energy gate when audio_path is readable (silences intro/interlude bleed).
    local_rms: Any | None = None
    p90_rms: float | None = None
    if rms_vals is not None and rms_times is not None and rms_vals.size > 0:
        finite_time_mask = np.isfinite(times)
        local_rms = np.zeros(n_frames, dtype=np.float32)
        if bool(np.any(finite_time_mask)):
            local_rms[finite_time_mask] = np.interp(
                times[finite_time_mask],
                rms_times,
                rms_vals,
            ).astype(np.float32, copy=False)
        active_rms = local_rms[voiced_mask & np.isfinite(local_rms) & (local_rms > 1e-6)]
        if active_rms.size == 0:
            active_rms = rms_vals[np.isfinite(rms_vals) & (rms_vals > 1e-6)]
        if active_rms.size > 0:
            p90_rms = float(np.percentile(active_rms, 90.0))
            rms_ratio = (
                _RMS_GATE_RATIO_CLEAN if detail_level == "clean" else _RMS_GATE_RATIO_DETAILED
            )
            voiced_mask = voiced_mask & (local_rms >= (rms_ratio * p90_rms))
        else:
            voiced_mask[:] = False

    voiced_indices = np.flatnonzero(voiced_mask)
    if voiced_indices.size == 0:
        return MelodyQuantizationResult(
            notes=[],
            tempo_bpm=resolved_tempo,
            grid_subdivision=grid_subdivision,
            duration_sec=round(duration_sec, 4),
            beat_offset_sec=beat_offset_sec,
        )

    # 1. Median smoothing on each contiguous voiced run (7 frames clean / 5 frames detailed).
    median_window = _MEDIAN_WINDOW_CLEAN if detail_level == "clean" else _MEDIAN_WINDOW_DETAILED
    midi_track = np.full(n_frames, np.nan, dtype=np.float64)
    breaks = np.flatnonzero(np.diff(voiced_indices) > 1) + 1
    for run in np.split(voiced_indices, breaks):
        raw_run_midi = 69.0 + 12.0 * np.log2(freqs[run] / 440.0)
        midi_track[run] = _median_filter_1d(raw_run_midi, window=median_window)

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

    # 3. Suppress brief <=100ms octave-jump spikes, coalesce vocal vibrato runs,
    #    and split sustained notes at audio onsets.
    candidate_segments = _suppress_octave_jump_segments(
        candidate_segments,
        times,
        midi_track,
        hop_sec,
        pitch_change_semitones=pitch_change_semitones,
        confs=confs,
        local_rms=local_rms,
        p90_rms=p90_rms,
    )
    candidate_segments = _coalesce_vibrato_segments(
        candidate_segments,
        times,
        midi_track,
        hop_sec,
        onset_times,
    )
    if detail_level == "clean":
        candidate_segments = _coalesce_shattered_short_syllables(
            candidate_segments,
            times,
            midi_track,
            hop_sec,
            onset_times,
            min_note_sec=effective_min_note_sec,
            confs=confs,
            local_rms=local_rms,
            p90_rms=p90_rms,
        )

    refined_segments: list[list[int]] = []
    rms_valley_splits: list[float] = []
    for seg in candidate_segments:
        onset_parts = _split_segment_at_onsets(seg, times, hop_sec, onset_times)
        for part in onset_parts:
            valley_parts, v_splits = _split_segment_at_rms_valleys(
                part, times, hop_sec, local_rms
            )
            refined_segments.extend(valley_parts)
            rms_valley_splits.extend(v_splits)

    # 4. Filter micro-glitches (< effective_min_note_sec), rescuing loud, high-confidence,
    #    gap-isolated staccato syllables (e.g. "What" with crisp /t/ stop >= 0.07s).
    scale_pcs = _resolve_diatonic_scale_pcs(key_name)
    chord_intervals = (
        _extract_chord_pc_intervals(timed_chords) if scale_pcs is not None else []
    )
    raw_notes: list[tuple[float, float, int, float, float]] = []
    seg_bounds = [
        (float(times[s[0]]), float(times[s[-1]]) + hop_sec) for s in refined_segments
    ]
    for seg_i, seg in enumerate(refined_segments):
        start_sec, end_sec = seg_bounds[seg_i]
        dur_sec = end_sec - start_sec

        seg_conf_raw = confs[seg]
        seg_conf = np.clip(
            np.where(np.isfinite(seg_conf_raw), seg_conf_raw, 0.0),
            0.0,
            1.0,
        )
        conf_val = float(np.median(seg_conf))

        if dur_sec < effective_min_note_sec:
            keep_staccato = False
            if (
                detail_level == "clean"
                and dur_sec >= 0.065
                and conf_val >= 0.70
                and local_rms is not None
                and p90_rms is not None
                and p90_rms > 1e-6
            ):
                seg_peak_rms = float(np.max(local_rms[seg]))
                gap_prev = (
                    (start_sec - seg_bounds[seg_i - 1][1]) if seg_i > 0 else 1.0
                )
                gap_next = (
                    (seg_bounds[seg_i + 1][0] - end_sec)
                    if seg_i + 1 < len(seg_bounds)
                    else 1.0
                )
                is_isolated_staccato = (
                    dur_sec >= 0.07
                    and seg_peak_rms >= 0.40 * p90_rms
                    and (gap_prev >= 0.05 or gap_next >= 0.05)
                )
                # Also rescue very loud, high-confidence syllables (>=0.075s, >=0.75*p90_rms)
                # that are NOT adjacent same-pitch sub-fragments of a sustained note.
                cur_midi_est = round(float(np.median(midi_track[seg])))
                same_pitch_sustained_neighbor = (
                    (
                        seg_i > 0
                        and gap_prev <= 0.03
                        and (seg_bounds[seg_i - 1][1] - seg_bounds[seg_i - 1][0]) >= 0.18
                        and round(float(np.median(midi_track[refined_segments[seg_i - 1]])))
                        == cur_midi_est
                    )
                    or (
                        seg_i + 1 < len(refined_segments)
                        and gap_next <= 0.03
                        and (seg_bounds[seg_i + 1][1] - seg_bounds[seg_i + 1][0]) >= 0.18
                        and round(float(np.median(midi_track[refined_segments[seg_i + 1]])))
                        == cur_midi_est
                    )
                )
                is_loud_peak_syllable = (
                    dur_sec >= 0.075
                    and conf_val >= 0.80
                    and seg_peak_rms >= 0.75 * p90_rms
                    and not same_pitch_sustained_neighbor
                )
                if is_isolated_staccato or is_loud_peak_syllable:
                    keep_staccato = True
            if not keep_staccato:
                continue

        seg_midi = midi_track[seg]
        # For wide-vibrato sustained notes (span >= 1.5st), weight by vocal RMS energy so
        # the target pitch center isn't pulled flat by quieter vibrato troughs.
        if (
            local_rms is not None
            and seg_midi.size >= 8
            and (float(np.max(seg_midi)) - float(np.min(seg_midi))) >= 1.5
        ):
            seg_w = np.clip(np.asarray(local_rms[seg], dtype=np.float64), 0.0, None)
            w_sum = float(np.sum(seg_w))
            raw_midi = (
                float(np.sum(seg_midi * seg_w) / w_sum)
                if w_sum > 1e-6
                else float(np.median(seg_midi))
            )
        else:
            raw_midi = float(np.median(seg_midi))
        chord_pcs = (
            _resolve_chord_pcs_at(0.5 * (start_sec + end_sec), chord_intervals)
            if chord_intervals
            else None
        )
        midi_int = _snap_midi_to_key_scale(raw_midi, scale_pcs, chord_pcs=chord_pcs)
        raw_notes.append((start_sec, end_sec, midi_int, raw_midi, conf_val))

    if detail_level == "clean":
        merge_guard_onsets = (
            sorted(onset_times + rms_valley_splits) if rms_valley_splits else onset_times
        )
        raw_notes = _merge_same_pitch_micro_gaps(
            raw_notes,
            merge_guard_onsets,
            times=times,
            local_rms=local_rms,
        )
        raw_notes = _absorb_clean_ornaments(raw_notes)
        raw_notes = _merge_same_pitch_micro_gaps(
            raw_notes,
            merge_guard_onsets,
            times=times,
            local_rms=local_rms,
        )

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
        beat_offset_sec=beat_offset_sec,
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
