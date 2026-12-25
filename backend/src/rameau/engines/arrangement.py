"""Pure-Python + NumPy arrangement intelligence: bassline, chord texture, and vocal-gap fills.

Operates directly on cached `instrumental_notes.json` (`polyphonic_notes`, `skyline_notes`)
and `melody_notes.json` (`vocal_notes`) with zero ML inference and <20ms runtime per song.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from rameau.engines.basic_pitch_ext import PolyphonicNote, QuantizedNote
from rameau.engines.quantizer import NoteEvent
from rameau.services.jianpu import JianpuNote, format_jianpu_note_text
from rameau.services.music_theory import parse_chord_root_and_bass

_BASS_MIN_MIDI = 28
_BASS_PRIMARY_MAX_MIDI = 55
_BASS_FALLBACK_MAX_MIDI = 60
_BASS_MIN_PRIMARY_NOTES = 4
_BASS_MIN_AMP = 0.05
_BASS_GHOST_AMP_RATIO = 0.30
_BASS_DECAY_PROMINENCE_RATIO = 0.45
_BASS_MERGE_MAX_GAP_SEC = 0.08
_BASS_MIN_DUR_SEC = 0.12
_BASS_MIN_BEATS = 0.25

_TEXTURE_ONSET_CLUSTER_SEC = 0.045
_TEXTURE_OOM_PAH_SPLIT_MIDI = 55


@dataclass(frozen=True, slots=True)
class ChordTexture:
    """Classified accompaniment texture for a chord span."""

    kind: str
    label: str
    detail: str


_TEXTURES: dict[str, ChordTexture] = {
    "sustain": ChordTexture("sustain", "铺底", "长音铺底 · 延音垫底"),
    "oom_pah": ChordTexture("oom_pah", "低音交替", "低音交替 · 强拍低音 + 弱拍和弦"),
    "block": ChordTexture("block", "柱式", "柱式和弦 · 正拍齐奏"),
    "arpeggio": ChordTexture("arpeggio", "分解", "分解琶音 · 错拍展开"),
    "syncopated": ChordTexture("syncopated", "切分", "切分律动 · 反拍扫弦"),
}


@dataclass(frozen=True, slots=True)
class _PolyItem:
    start_sec: float
    end_sec: float
    midi: int
    amplitude: float


@dataclass(frozen=True, slots=True)
class _ChordRootSpan:
    start_sec: float
    end_sec: float
    root_pc: int | None
    bass_pc: int | None


@dataclass(slots=True)
class _VoiceSegment:
    start_sec: float
    end_sec: float
    midi: int
    amplitude: float
    src_idx: int


def _normalize_poly_notes(
    polyphonic_notes: Sequence[PolyphonicNote | _PolyItem | dict[str, Any]] | None,
) -> list[_PolyItem]:
    if not polyphonic_notes:
        return []
    if isinstance(polyphonic_notes, list) and isinstance(polyphonic_notes[0], _PolyItem):
        return polyphonic_notes  # already normalized & sorted
    items: list[_PolyItem] = []
    for raw in polyphonic_notes:
        if isinstance(raw, dict):
            start_sec = float(raw["start_sec"])
            end_sec = float(raw["end_sec"])
            midi = int(raw["midi"])
            amp = float(raw.get("amplitude", 0.8))
        else:
            start_sec = float(raw.start_sec)
            end_sec = float(raw.end_sec)
            midi = int(raw.midi)
            amp = float(getattr(raw, "amplitude", 0.8))
        if (
            math.isfinite(start_sec)
            and math.isfinite(end_sec)
            and end_sec > start_sec + 1e-6
        ):
            items.append(
                _PolyItem(
                    start_sec=start_sec,
                    end_sec=end_sec,
                    midi=midi,
                    amplitude=max(0.0, min(1.0, amp if math.isfinite(amp) else 0.8)),
                )
            )
    items.sort(key=lambda n: (n.start_sec, n.midi, -n.amplitude))
    return items


def _normalize_chord_spans(chords: Sequence[Any] | None) -> list[_ChordRootSpan]:
    if not chords:
        return []
    spans: list[_ChordRootSpan] = []
    for item in chords:
        if isinstance(item, dict):
            start_val = item.get("start_sec", item.get("timestamp_sec"))
            end_val = item.get("end_sec")
            label = str(item.get("original_chord") or item.get("chord") or "").strip()
        else:
            start_val = getattr(item, "start_sec", getattr(item, "timestamp_sec", None))
            end_val = getattr(item, "end_sec", None)
            label = str(
                getattr(item, "original_chord", None) or getattr(item, "chord", "")
            ).strip()
        if start_val is None or not label:
            continue
        start_sec = float(start_val)
        end_sec = float(end_val) if end_val is not None else start_sec + 4.0
        if not math.isfinite(start_sec) or not math.isfinite(end_sec):
            continue
        root_pc, bass_pc = parse_chord_root_and_bass(label)
        if root_pc is None:
            continue
        spans.append(
            _ChordRootSpan(
                start_sec=start_sec,
                end_sec=max(start_sec + 0.05, end_sec),
                root_pc=root_pc,
                bass_pc=bass_pc,
            )
        )
    spans.sort(key=lambda s: s.start_sec)
    return spans


def _active_chord_pcs(
    chord_spans: Sequence[_ChordRootSpan],
    t_mid: float,
) -> tuple[int | None, int | None]:
    if not chord_spans:
        return None, None
    best: _ChordRootSpan | None = None
    for span in chord_spans:
        if span.start_sec <= t_mid + 1e-6:
            best = span
            if t_mid < span.end_sec:
                return span.root_pc, span.bass_pc
        else:
            break
    if best is not None and t_mid <= best.end_sec + 1.0:
        return best.root_pc, best.bass_pc
    return None, None


def _bass_rank_key(
    item: tuple[int, _PolyItem, float],
    *,
    root_pc: int | None,
    bass_pc: int | None,
) -> tuple[float, int, float]:
    _idx, note, eff_amp = item
    pc = note.midi % 12
    chord_bonus = 0.0
    if bass_pc is not None:
        if pc == bass_pc:
            chord_bonus = 6.0
        elif root_pc is not None and pc == root_pc:
            chord_bonus = 1.5
    elif root_pc is not None and pc == root_pc:
        chord_bonus = 4.5
    amp_bonus = min(2.0, 2.0 * eff_amp)
    # Lower rank score wins: prefers lowest pitch, boosted for chord root/slash-bass.
    return (float(note.midi) - chord_bonus - amp_bonus, note.midi, -note.start_sec)


def extract_bassline_notes(
    polyphonic_notes: Sequence[PolyphonicNote | dict[str, Any]],
    chords: Sequence[Any],
    *,
    tempo_bpm: float,
    beat_offset_sec: float = 0.0,
    grid_subdivision: int = 16,
) -> list[QuantizedNote]:
    """Extract a clean monophonic bassline via chord-aware inverse-skyline + 16th quantization."""
    if not math.isfinite(tempo_bpm) or tempo_bpm <= 0.0:
        raise ValueError(f"tempo_bpm must be finite and > 0, got {tempo_bpm!r}")
    if grid_subdivision < 1:
        raise ValueError(f"grid_subdivision must be >= 1, got {grid_subdivision!r}")

    valid_notes = _normalize_poly_notes(polyphonic_notes)
    if not valid_notes:
        return []

    # 1. Bass register MIDI 28..55 (fallback 28..60 when fewer than 4 notes).
    primary = [n for n in valid_notes if _BASS_MIN_MIDI <= n.midi <= _BASS_PRIMARY_MAX_MIDI]
    if len(primary) >= _BASS_MIN_PRIMARY_NOTES:
        candidates = primary
    else:
        candidates = [
            n for n in valid_notes if _BASS_MIN_MIDI <= n.midi <= _BASS_FALLBACK_MAX_MIDI
        ]
    if not candidates:
        return []

    # 2. Suppress weak harmonic ghosts relative to local simultaneous maximum amplitude.
    prominent: list[_PolyItem] = []
    for n in candidates:
        local_max = max(
            m.amplitude
            for m in candidates
            if m.start_sec < n.end_sec - 1e-6 and m.end_sec > n.start_sec + 1e-6
        )
        if n.amplitude >= _BASS_MIN_AMP and n.amplitude >= (_BASS_GHOST_AMP_RATIO * local_max):
            prominent.append(n)
    if not prominent:
        prominent = candidates

    chord_spans = _normalize_chord_spans(chords)

    # 3. Elementary-interval inverse-skyline bottom-voice collapse.
    boundaries = sorted({t for n in prominent for t in (n.start_sec, n.end_sec)})
    if len(boundaries) < 2:
        return []

    raw_segments: list[_VoiceSegment] = []
    for b_idx in range(len(boundaries) - 1):
        t0 = boundaries[b_idx]
        t1 = boundaries[b_idx + 1]
        if (t1 - t0) <= 1e-6:
            continue
        t_mid = 0.5 * (t0 + t1)

        active: list[tuple[int, _PolyItem, float]] = []
        for idx, n in enumerate(prominent):
            if n.start_sec <= t_mid <= n.end_sec:
                age = max(0.0, t_mid - n.start_sec)
                eff_amp = n.amplitude * math.exp(-0.5 * max(0.0, age - 0.35))
                active.append((idx, n, eff_amp))
        if not active:
            continue

        max_eff = max(item[2] for item in active)
        viable = [item for item in active if item[2] >= (_BASS_DECAY_PROMINENCE_RATIO * max_eff)]
        if not viable:
            viable = active

        root_pc, bass_pc = _active_chord_pcs(chord_spans, t_mid)
        win_idx, win_note, _win_eff = min(
            viable,
            key=lambda item, r=root_pc, b=bass_pc: _bass_rank_key(
                item, root_pc=r, bass_pc=b
            ),
        )

        if (
            raw_segments
            and raw_segments[-1].src_idx == win_idx
            and abs(t0 - raw_segments[-1].end_sec) <= 1e-5
        ):
            raw_segments[-1].end_sec = t1
        else:
            raw_segments.append(
                _VoiceSegment(
                    start_sec=t0,
                    end_sec=t1,
                    midi=win_note.midi,
                    amplitude=win_note.amplitude,
                    src_idx=win_idx,
                )
            )

    if not raw_segments:
        return []

    # 4. Merge consecutive same-pitch fragments & discard micro-blips (< 0.12s or < 0.25 beats).
    merged: list[_VoiceSegment] = [raw_segments[0]]
    for cur in raw_segments[1:]:
        prev = merged[-1]
        gap = cur.start_sec - prev.end_sec
        prev_dur = prev.end_sec - prev.start_sec
        cur_dur = cur.end_sec - cur.start_sec
        if cur.midi == prev.midi and gap <= _BASS_MERGE_MAX_GAP_SEC + 1e-6:
            total_d = max(1e-6, prev_dur + cur_dur)
            prev.amplitude = (prev.amplitude * prev_dur + cur.amplitude * cur_dur) / total_d
            prev.end_sec = max(prev.end_sec, cur.end_sec)
        else:
            merged.append(cur)

    beats_per_sec = float(tempo_bpm) / 60.0
    filtered = [
        seg
        for seg in merged
        if (seg.end_sec - seg.start_sec) >= _BASS_MIN_DUR_SEC
        and ((seg.end_sec - seg.start_sec) * beats_per_sec) >= _BASS_MIN_BEATS
    ]
    if not filtered:
        return []

    # 5. Quantize onto 16th-note grid relative to beat_offset_sec, strictly non-overlapping.
    step_beats = 4.0 / float(grid_subdivision)
    snapped: list[list[Any]] = []
    for seg in filtered:
        start_sec = seg.start_sec
        end_sec = seg.end_sec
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


@dataclass(slots=True)
class _OnsetCluster:
    time_sec: float
    midis: list[int]
    dur_beats: list[float]

    @property
    def size(self) -> int:
        return len(set(self.midis))


def _cluster_tag(cluster: _OnsetCluster) -> str:
    low_count = sum(1 for m in cluster.midis if m < _TEXTURE_OOM_PAH_SPLIT_MIDI)
    high_count = sum(1 for m in cluster.midis if m >= _TEXTURE_OOM_PAH_SPLIT_MIDI)
    if low_count > 0 and high_count == 0:
        return "bass"
    if high_count > 0 and low_count == 0:
        return "upper"
    med_midi = float(np.median(cluster.midis))
    if low_count > 0 and med_midi < (_TEXTURE_OOM_PAH_SPLIT_MIDI + 2):
        return "bass"
    if high_count >= 2 and med_midi >= (_TEXTURE_OOM_PAH_SPLIT_MIDI + 5):
        return "upper"
    return "mixed"


def prepare_polyphonic_notes(
    polyphonic_notes: Sequence[PolyphonicNote | dict[str, Any]] | None,
) -> list[_PolyItem]:
    """Pre-normalize and sort polyphonic notes once for fast repeated chord texture queries."""
    return _normalize_poly_notes(polyphonic_notes)


def classify_chord_texture(
    polyphonic_notes: Sequence[PolyphonicNote | _PolyItem | dict[str, Any]],
    start_sec: float,
    end_sec: float,
    *,
    tempo_bpm: float,
    beat_offset_sec: float = 0.0,
) -> ChordTexture | None:
    """Classify a chord span's accompaniment pattern into 5 musical textures or None."""
    if not math.isfinite(tempo_bpm) or tempo_bpm <= 0.0:
        return None
    span_sec = float(end_sec) - float(start_sec)
    if span_sec <= 0.0:
        return None

    beats_per_sec = float(tempo_bpm) / 60.0
    span_beats = span_sec * beats_per_sec
    if span_beats < 0.5:
        return None

    valid_notes = _normalize_poly_notes(polyphonic_notes)
    if not valid_notes:
        return None

    min_overlap = min(0.08, 0.25 * span_sec)
    overlapping: list[_PolyItem] = []
    for n in valid_notes:
        ov = min(n.end_sec, end_sec) - max(n.start_sec, start_sec)
        if ov >= min_overlap:
            overlapping.append(n)

    if not overlapping:
        return None

    if len(overlapping) < 2:
        single = overlapping[0]
        ov_beats = (min(single.end_sec, end_sec) - max(single.start_sec, start_sec)) * beats_per_sec
        note_beats = (single.end_sec - single.start_sec) * beats_per_sec
        if ov_beats >= 2.0 or (note_beats >= 2.0 and ov_beats >= 1.75):
            return _TEXTURES["sustain"]
        return None

    # Notes whose attack begins inside this chord span (with slight 50ms pickup tolerance).
    onset_notes = [
        n
        for n in overlapping
        if (start_sec - 0.05) <= n.start_sec < (end_sec - 0.03)
    ]
    if not onset_notes:
        mean_ov_beats = float(
            np.mean(
                [
                    (min(n.end_sec, end_sec) - max(n.start_sec, start_sec)) * beats_per_sec
                    for n in overlapping
                ]
            )
        )
        return _TEXTURES["sustain"] if mean_ov_beats >= 1.0 else None

    if len(onset_notes) < 2:
        # Check whether prior sustained notes accompany a single note, or single long note >= 2 beats.
        max_ov_beats = max(
            (min(n.end_sec, end_sec) - max(n.start_sec, start_sec)) * beats_per_sec
            for n in overlapping
        )
        if max_ov_beats >= 2.0:
            return _TEXTURES["sustain"]
        return None

    onset_notes.sort(key=lambda n: n.start_sec)

    # Group note onsets within 45ms of the cluster anchor into onset clusters.
    clusters: list[_OnsetCluster] = []
    for n in onset_notes:
        ov_dur = max(0.05, min(n.end_sec, end_sec) - max(n.start_sec, start_sec))
        dur_b = ov_dur * beats_per_sec
        if not clusters or (n.start_sec - clusters[-1].time_sec) > _TEXTURE_ONSET_CLUSTER_SEC:
            clusters.append(_OnsetCluster(time_sec=n.start_sec, midis=[n.midi], dur_beats=[dur_b]))
        else:
            clusters[-1].midis.append(n.midi)
            clusters[-1].dur_beats.append(dur_b)

    n_clusters = len(clusters)
    if n_clusters == 0:
        return None

    cluster_sizes = np.array([c.size for c in clusters], dtype=np.float64)
    mean_polyphony = float(np.mean(cluster_sizes))
    max_polyphony = int(np.max(cluster_sizes))
    onset_density = float(n_clusters) / max(span_beats, 0.5)

    all_durs = [d for c in clusters for d in c.dur_beats]
    mean_note_beats = float(np.mean(all_durs)) if all_durs else 0.0

    cluster_times = np.array([c.time_sec for c in clusters], dtype=np.float64)
    beat_positions = (cluster_times - float(beat_offset_sec)) * beats_per_sec
    beat_dists = np.abs(beat_positions - np.round(beat_positions))
    offbeat_ratio = float(np.mean(beat_dists > 0.22))

    # Measure true integer-beat coverage & 16th-note syncopation so straight 8th-note
    # accompaniment (0.0, 0.5, 1.0, 1.5, ...) is NOT misclassified as syncopated.
    span_start_beat = (float(start_sec) - float(beat_offset_sec)) * beats_per_sec
    span_end_beat = (float(end_sec) - float(beat_offset_sec)) * beats_per_sec
    first_int_beat = math.ceil(span_start_beat - 0.15)
    last_int_beat = math.floor(span_end_beat - 0.15)
    int_beats = list(range(first_int_beat, last_int_beat + 1))
    if int_beats:
        hit_int_beats = sum(
            1 for b in int_beats if float(np.min(np.abs(beat_positions - b))) <= 0.24
        )
        onbeat_coverage = float(hit_int_beats) / float(len(int_beats))
    else:
        onbeat_coverage = 1.0 - offbeat_ratio

    half_beat_dists = np.abs(beat_positions * 2.0 - np.round(beat_positions * 2.0)) * 0.5
    sixteenth_offbeat_ratio = float(np.mean(half_beat_dists > 0.14))

    # 1. Bass-vs-upper alternation ('oom_pah')
    tags = [_cluster_tag(c) for c in clusters]
    has_bass = "bass" in tags
    has_upper = "upper" in tags
    if n_clusters >= 2 and has_bass and has_upper:
        alt_transitions = 0
        for idx in range(n_clusters - 1):
            pair = {tags[idx], tags[idx + 1]}
            dt_beats = float(beat_positions[idx + 1] - beat_positions[idx])
            if pair == {"bass", "upper"} and 0.30 <= dt_beats <= 1.75:
                alt_transitions += 1
        alt_ratio = float(alt_transitions) / float(n_clusters - 1)
        upper_chord_present = any(
            c.size >= 2 for c, tag in zip(clusters, tags, strict=True) if tag == "upper"
        )
        # Distinguish genuine bass <-> upper bounce from simple monotonic ascending arpeggios.
        is_monotonic_asc = (
            n_clusters >= 3
            and all(
                min(clusters[i].midis) <= min(clusters[i + 1].midis)
                for i in range(n_clusters - 1)
            )
            and not upper_chord_present
        )
        if (
            (n_clusters >= 3 and alt_transitions >= 2 and alt_ratio >= 0.45)
            or (
                n_clusters >= 2
                and alt_transitions >= 1
                and upper_chord_present
                and alt_ratio >= 0.55
                and not is_monotonic_asc
            )
        ):
            return _TEXTURES["oom_pah"]

    # 2. Sustain ('sustain')
    if n_clusters == 1 and (mean_note_beats >= 1.75 or span_beats >= 2.0):
        return _TEXTURES["sustain"]
    if onset_density <= 0.80 and mean_note_beats >= 1.60:
        return _TEXTURES["sustain"]

    # 3. Genuine Syncopation ('syncopated'): off-beat hits skipping strong integer beats,
    #    or heavy 16th-note syncopated triggers.
    distinct_pcs = len({n.midi % 12 for n in onset_notes})
    distinct_pitches = len({n.midi for n in onset_notes})
    rep_pitches = [float(np.median(c.midis)) for c in clusters]
    pitch_motion_ratio = (
        sum(1 for i in range(n_clusters - 1) if abs(rep_pitches[i + 1] - rep_pitches[i]) >= 1.0)
        / float(max(1, n_clusters - 1))
    )

    is_genuine_syncopation = (
        (offbeat_ratio >= 0.60 and onbeat_coverage <= 0.55)
        or (
            offbeat_ratio >= 0.55
            and sixteenth_offbeat_ratio >= 0.35
            and onbeat_coverage <= 0.65
        )
    )
    if is_genuine_syncopation and (
        mean_polyphony >= 1.45 or pitch_motion_ratio < 0.50 or distinct_pitches <= 2
    ):
        return _TEXTURES["syncopated"]

    # 4. Arpeggio ('arpeggio'): staggered predominantly single-note chord motion
    if (
        mean_polyphony <= 1.55
        and n_clusters >= 3
        and (distinct_pcs >= 2 or distinct_pitches >= 3)
        and (pitch_motion_ratio >= 0.45 or distinct_pitches >= 3)
    ):
        return _TEXTURES["arpeggio"]

    # 5. Block ('block'): simultaneous chord clusters on beat/8th pulses
    if max_polyphony >= 2 and onset_density >= 0.75:
        return _TEXTURES["block"]

    if is_genuine_syncopation:
        return _TEXTURES["syncopated"]

    if mean_note_beats >= 1.25:
        return _TEXTURES["sustain"]
    if n_clusters >= 3 and distinct_pitches >= 2:
        return _TEXTURES["arpeggio"]
    if max_polyphony >= 2:
        return _TEXTURES["block"]
    return _TEXTURES["sustain"]


def extract_vocal_gap_fills(
    line_start_sec: float,
    line_end_sec: float,
    vocal_notes: Sequence[JianpuNote],
    instrumental_notes: Sequence[JianpuNote],
    *,
    tempo_bpm: float,
    min_gap_sec: float = 0.55,
    min_gap_beats: float = 1.0,
    guard_sec: float = 0.15,
) -> list[JianpuNote]:
    """Extract instrumental fills strictly inside clean vocal silence gaps on a lyric line."""
    if not math.isfinite(tempo_bpm) or tempo_bpm <= 0.0:
        raise ValueError(f"tempo_bpm must be finite and > 0, got {tempo_bpm!r}")
    if line_end_sec <= line_start_sec or not vocal_notes or not instrumental_notes:
        return []

    vocal_intervals: list[list[float]] = []
    for vn in vocal_notes:
        v_start = max(float(line_start_sec), float(vn.start_sec))
        v_end = min(float(line_end_sec), float(vn.end_sec))
        if v_end > v_start + 1e-4:
            vocal_intervals.append([v_start, v_end])

    if not vocal_intervals:
        return []

    vocal_intervals.sort(key=lambda iv: (iv[0], iv[1]))
    merged_vocal: list[list[float]] = [vocal_intervals[0]]
    for cur_start, cur_end in vocal_intervals[1:]:
        if cur_start <= merged_vocal[-1][1] + 1e-6:
            merged_vocal[-1][1] = max(merged_vocal[-1][1], cur_end)
        else:
            merged_vocal.append([cur_start, cur_end])

    min_window_sec = max(float(min_gap_sec), float(min_gap_beats) * 60.0 / float(tempo_bpm))
    guard = max(0.0, float(guard_sec))

    # Build clean silence windows shrunk inward by guard_sec from any adjacent vocal note.
    candidate_windows: list[tuple[float, float]] = []
    first_v_start = merged_vocal[0][0]
    if first_v_start - guard > line_start_sec:
        candidate_windows.append((float(line_start_sec), first_v_start - guard))

    for idx in range(len(merged_vocal) - 1):
        w_start = merged_vocal[idx][1] + guard
        w_end = merged_vocal[idx + 1][0] - guard
        if w_end > w_start:
            candidate_windows.append((w_start, w_end))

    last_v_end = merged_vocal[-1][1]
    if float(line_end_sec) > last_v_end + guard:
        candidate_windows.append((last_v_end + guard, float(line_end_sec)))

    valid_windows = [
        (w_start, w_end)
        for w_start, w_end in candidate_windows
        if (w_end - w_start) >= min_window_sec - 1e-6
    ]
    if not valid_windows:
        return []

    beats_per_sec = float(tempo_bpm) / 60.0
    fills: list[JianpuNote] = []

    for w_start, w_end in valid_windows:
        gap_notes: list[JianpuNote] = []
        for inst in instrumental_notes:
            if w_start - 1e-6 <= inst.start_sec < w_end - 0.04:
                clipped_start = max(w_start, float(inst.start_sec))
                clipped_end = min(w_end, float(inst.end_sec))
                if clipped_end <= clipped_start + 0.04:
                    continue
                if clipped_end < float(inst.end_sec) - 0.02 or clipped_start > float(inst.start_sec) + 0.02:
                    new_beats = round(max(0.25, (clipped_end - clipped_start) * beats_per_sec), 4)
                    new_token = format_jianpu_note_text(
                        inst.degree, inst.octave_shift, new_beats
                    )
                    tagged = replace(
                        inst,
                        start_sec=round(clipped_start, 4),
                        end_sec=round(clipped_end, 4),
                        beats=new_beats,
                        text_token=new_token,
                        source="fill",
                    )
                else:
                    tagged = replace(inst, source="fill")
                gap_notes.append(tagged)

        if len(gap_notes) >= 2 or any(n.beats >= 0.45 for n in gap_notes):
            fills.extend(gap_notes)

    fills.sort(key=lambda n: (n.start_sec, n.midi))
    return fills


__all__ = [
    "ChordTexture",
    "classify_chord_texture",
    "extract_bassline_notes",
    "extract_vocal_gap_fills",
]
