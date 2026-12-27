"""Chord-to-lyric alignment, LRC parsing, and multi-format sheet renderers.

Pure Python standard library implementation (zero external dependencies).
"""

from __future__ import annotations

import html
import json
import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from rameau.engines.arrangement import (
    classify_chord_texture,
    extract_bassline_notes,
    extract_vocal_gap_fills,
    prepare_polyphonic_notes,
)
from rameau.engines.basic_pitch_ext import PolyphonicNote
from rameau.engines.chordino import ChordSegment
from rameau.engines.quantizer import NoteEvent, align_bar_phase_to_chords
from rameau.services.chordpro import parse_chordpro_header
from rameau.services.jianpu import (
    JianpuNote,
    annotate_vocal_jianpu_notes,
    filter_line_jianpu_notes,
    notes_to_jianpu,
    resolve_jianpu_tonic,
)
from rameau.services.music_theory import (
    CapoRecommendation,
    KeySignature,
    get_key_signature,
    key_prefers_flats,
    normalize_chord_label,
    recommend_capo,
    transpose_chord,
    transpose_key,
)

SheetLineKind = Literal["lyric", "instrumental"]

_LRC_HEADER_RE = re.compile(r"^\s*\[(ti|ar|al|by|offset)\s*:\s*(.*?)\s*\]\s*$", re.IGNORECASE)
_LRC_GENERIC_TAG_RE = re.compile(r"^\s*\[[a-zA-Z_][a-zA-Z0-9_-]*\s*:[^\]]*\]\s*$")
_LRC_LEADING_TS_BLOCK_RE = re.compile(r"^(\s*\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\])+")
_LRC_TS_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_INLINE_WORD_TS_RE = re.compile(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_JIANPU_TOKEN_RE = re.compile(r"^([#b]?)([1-7])('+|,+)?([._=])?$")
_CHORDPRO_DIRECTIVE_LINE_RE = re.compile(
    r"^\s*\{([a-zA-Z_][a-zA-Z0-9_-]*)(?:\s*:\s*(.*?))?\s*\}\s*$"
)
_CHORDPRO_INLINE_CHORD_RE = re.compile(r"\[([^\]]+)\]")
_CHORDPRO_META_DIRECTIVES = frozenset(
    {"t", "title", "st", "subtitle", "a", "artist", "k", "key", "tempo", "time", "capo"}
)
_CHORDPRO_COMMENT_DIRECTIVES = frozenset(
    {"c", "comment", "ci", "comment_italic", "cb", "comment_box"}
)
_CHORDPRO_SECTION_START_DEFAULTS: dict[str, str] = {
    "soc": "Chorus",
    "start_of_chorus": "Chorus",
    "sov": "Verse",
    "start_of_verse": "Verse",
    "sob": "Bridge",
    "start_of_bridge": "Bridge",
    "soi": "Intro",
    "start_of_intro": "Intro",
}
_CHORDPRO_SECTION_END_DIRECTIVES = frozenset(
    {
        "eoc",
        "end_of_chorus",
        "eov",
        "end_of_verse",
        "eob",
        "end_of_bridge",
        "eoi",
        "end_of_intro",
    }
)

_ZH_CREDIT_RE = re.compile(
    r"^(词|曲|作词|作曲|编曲|制作人|吉他|混音|母带|录音|演唱|原唱|词曲)\s*[:：]"
)
_EN_CREDIT_BY_RE = re.compile(
    r"^(composed|written|arranged|produced|lyrics|music)\s+by\s*[:：]?",
    re.IGNORECASE,
)
_EN_CREDIT_COLON_RE = re.compile(
    r"^(lyrics|music|composer|arranger|producer|vocals?|guitar|mixing|mastering)\s*[:：]",
    re.IGNORECASE,
)

_INTERLUDE_MIN_GAP_SEC = 4.0
_IMPLICIT_INTERLUDE_MIN_SPAN_SEC = 10.0
_IMPLICIT_OUTRO_MIN_SPAN_SEC = 8.0
_END_GUARD_SEC = 0.05


@dataclass(frozen=True, slots=True)
class LrcLine:
    """A parsed timestamped LRC lyric or credit line."""

    start_sec: float
    end_sec: float | None
    text: str
    is_metadata: bool = False


@dataclass(frozen=True, slots=True)
class InlineChord:
    """A chord anchored to a character position within a sheet line."""

    char_index: int
    chord: str
    original_chord: str
    timestamp_sec: float
    texture: str | None = None
    texture_label: str | None = None
    texture_detail: str | None = None


@dataclass(frozen=True, slots=True)
class Barline:
    """Standard musical barline timestamp and 1-based measure number within a line."""

    time_sec: float
    bar_number: int


@dataclass(frozen=True, slots=True)
class SheetLine:
    """A single rendered row in an aligned chord sheet (lyric or instrumental)."""

    kind: SheetLineKind
    label: str | None
    start_sec: float
    end_sec: float
    text: str
    chords: list[InlineChord]
    jianpu_text: str | None = None
    jianpu_notes: list[JianpuNote] = field(default_factory=list)
    instrumental_jianpu_text: str | None = None
    instrumental_jianpu_notes: list[JianpuNote] = field(default_factory=list)
    lead_jianpu_notes: list[JianpuNote] = field(default_factory=list)
    fill_jianpu_notes: list[JianpuNote] = field(default_factory=list)
    bass_jianpu_notes: list[JianpuNote] = field(default_factory=list)
    barlines: list[Barline] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class AlignedChordSheet:
    """Complete aligned chord-and-lyric sheet model with transposition and capo metadata."""

    title: str
    artist: str | None
    original_key: str | None
    target_key: str | None
    semitone_shift: int
    capo: int
    play_key: str | None
    key_signature: KeySignature | None
    capo_recommendations: list[CapoRecommendation]
    credits: list[str]
    lines: list[SheetLine]
    has_lyrics: bool
    jianpu_key_header: str | None = None
    has_jianpu: bool = False
    has_instrumental_jianpu: bool = False
    has_bass_jianpu: bool = False
    has_fill_jianpu: bool = False
    has_chord_textures: bool = False
    instrumental_note_count: int = 0
    tempo_bpm: float | None = None
    time_signature: str | None = None
    beat_offset_sec: float | None = None
    jianpu_detail_level: str | None = None
    lyric_offset_sec: float = 0.0


@dataclass(frozen=True, slots=True)
class _TimedChord:
    start_sec: float
    end_sec: float
    chord: str
    original_chord: str
    target_chord: str


def _is_metadata_line(text: str, start_sec: float) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if _ZH_CREDIT_RE.match(stripped):
        return True
    if _EN_CREDIT_BY_RE.match(stripped):
        return True
    if _EN_CREDIT_COLON_RE.match(stripped):
        return True
    if start_sec <= 0.5 and " - " in stripped:
        left, right = stripped.split(" - ", 1)
        if left.strip() and right.strip():
            return True
    return False


def _parse_timestamp_match(match: re.Match[str]) -> float:
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    frac = match.group(3)
    sub_sec = float(f"0.{frac}") if frac else 0.0
    return (minutes * 60.0) + seconds + sub_sec


def parse_lrc(
    lrc_text: str,
    *,
    duration_sec: float | None = None,
) -> tuple[dict[str, str], list[LrcLine]]:
    """Parse LRC text into header tags and chronologically sorted LrcLine entries."""
    headers: dict[str, str] = {}
    raw_entries: list[tuple[float, str]] = []

    for raw_line in lrc_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        header_match = _LRC_HEADER_RE.match(line)
        if header_match:
            tag_name = header_match.group(1).lower()
            tag_val = header_match.group(2).strip()
            if tag_val:
                headers.setdefault(tag_name, tag_val)
            continue

        ts_block_match = _LRC_LEADING_TS_BLOCK_RE.match(line)
        if not ts_block_match:
            if _LRC_GENERIC_TAG_RE.match(line):
                continue
            continue

        ts_block = ts_block_match.group(0)
        remainder = line[ts_block_match.end() :]
        remainder = _INLINE_WORD_TS_RE.sub("", remainder).strip()

        for ts_match in _LRC_TS_RE.finditer(ts_block):
            raw_entries.append((_parse_timestamp_match(ts_match), remainder))

    offset_sec = 0.0
    if "offset" in headers:
        try:
            offset_sec = float(headers["offset"]) / 1000.0
        except ValueError:
            offset_sec = 0.0

    adjusted: list[tuple[float, str]] = [
        (round(max(0.0, ts + offset_sec), 4), text) for ts, text in raw_entries
    ]
    adjusted.sort(key=lambda item: item[0])

    parsed_lines: list[LrcLine] = []
    total = len(adjusted)
    for idx, (start_sec, text) in enumerate(adjusted):
        if not text:
            continue

        end_sec: float | None = None
        for nxt_idx in range(idx + 1, total):
            nxt_ts = adjusted[nxt_idx][0]
            if nxt_ts > start_sec:
                end_sec = nxt_ts
                break

        if end_sec is None:
            if duration_sec is not None:
                end_sec = round(max(start_sec, float(duration_sec)), 4)
            else:
                end_sec = round(start_sec + 4.0, 4)

        parsed_lines.append(
            LrcLine(
                start_sec=start_sec,
                end_sec=end_sec,
                text=text,
                is_metadata=_is_metadata_line(text, start_sec),
            )
        )

    return headers, parsed_lines


def _build_vocal_activity_envelope(
    *,
    vocals_audio_path: Path | None,
    vocal_pitch_npy: Path | None,
    dt: float,
) -> Any | None:
    """Build a 20Hz (`dt=0.05s`) float32 vocal activity envelope in `[0, 1]` lazily."""
    try:
        import numpy as np
    except ImportError:
        return None

    if vocals_audio_path is not None:
        audio_path = Path(vocals_audio_path)
        if audio_path.is_file():
            rms_vals: list[float] = []
            loaded = False
            try:
                import soundfile as sf

                with sf.SoundFile(str(audio_path)) as sf_handle:
                    sr = int(sf_handle.samplerate)
                    if sr > 0:
                        hop = max(1, round(sr * dt))
                        for block in sf_handle.blocks(
                            blocksize=hop, dtype="float32", always_2d=True
                        ):
                            if block.size == 0:
                                continue
                            mono = (
                                block.mean(axis=1, dtype=np.float32)
                                if block.shape[1] > 1
                                else block[:, 0]
                            )
                            rms_vals.append(float(np.sqrt(np.mean(mono * mono))))
                        loaded = True
            except (ImportError, OSError, RuntimeError, ValueError):
                loaded = False

            if not loaded:
                try:
                    import librosa

                    y, sr = librosa.load(
                        str(audio_path), sr=16000, mono=True, dtype=np.float32
                    )
                    if y.size > 0 and sr > 0:
                        hop = max(1, round(sr * dt))
                        n_frames = (int(y.size) + hop - 1) // hop
                        for i in range(n_frames):
                            seg = y[i * hop : (i + 1) * hop]
                            if seg.size > 0:
                                rms_vals.append(float(np.sqrt(np.mean(seg * seg))))
                except (ImportError, OSError, RuntimeError, ValueError):
                    rms_vals = []

            if rms_vals:
                rms_arr = np.asarray(rms_vals, dtype=np.float32)
                active_rms = rms_arr[np.isfinite(rms_arr) & (rms_arr > 1e-4)]
                if active_rms.size > 0:
                    p90_active = float(np.percentile(active_rms, 90.0))
                    thresh = 0.10 * p90_active
                    return (rms_arr > thresh).astype(np.float32)

    if vocal_pitch_npy is not None:
        pitch_path = Path(vocal_pitch_npy)
        if pitch_path.is_file():
            try:
                contour = np.load(pitch_path, allow_pickle=False)
            except (OSError, ValueError):
                return None
            if (
                hasattr(contour, "ndim")
                and contour.ndim == 2
                and contour.shape[1] >= 2
                and contour.shape[0] > 0
            ):
                times = contour[:, 0]
                freqs = contour[:, 1]
                voiced = (
                    np.isfinite(times)
                    & np.isfinite(freqs)
                    & (times >= 0.0)
                    & (freqs > 0.0)
                )
                if bool(np.any(voiced)):
                    voiced_times = times[voiced]
                    max_t = float(np.max(voiced_times))
                    n_bins = max(1, math.ceil(max_t / dt) + 1)
                    v_env = np.zeros(n_bins, dtype=np.float32)
                    indices = np.clip((voiced_times / dt).astype(np.int64), 0, n_bins - 1)
                    v_env[indices] = 1.0
                    return v_env

    return None


def estimate_lrc_vocal_offset(
    lrc_text: str,
    *,
    vocals_audio_path: Path | None = None,
    vocal_pitch_npy: Path | None = None,
    max_shift_sec: float = 5.0,
    step_sec: float = 0.05,
) -> float:
    """Estimate global LRC timestamp drift against vocal activity in `[-max_shift_sec, +max_shift_sec]`."""
    if not lrc_text or not lrc_text.strip():
        return 0.0
    if not math.isfinite(max_shift_sec) or max_shift_sec <= 0.0:
        return 0.0
    if not math.isfinite(step_sec) or step_sec <= 0.0:
        return 0.0

    _headers, lrc_lines = parse_lrc(lrc_text)
    sung_lines = [
        line for line in lrc_lines if not line.is_metadata and line.text.strip()
    ]
    if len(sung_lines) < 2:
        return 0.0

    dt = 0.05
    v_raw = _build_vocal_activity_envelope(
        vocals_audio_path=vocals_audio_path,
        vocal_pitch_npy=vocal_pitch_npy,
        dt=dt,
    )
    if v_raw is None or int(v_raw.size) == 0 or float(v_raw.sum()) <= 0.0:
        return 0.0

    import numpy as np

    last_lrc_end = max(
        (line.end_sec if line.end_sec is not None else line.start_sec + 3.0)
        for line in sung_lines
    )
    max_t = max(float(v_raw.size) * dt, last_lrc_end + max_shift_sec + 1.0)
    n_bins = max(int(v_raw.size), math.ceil(max_t / dt) + 1)

    if int(v_raw.size) < n_bins:
        v_env = np.zeros(n_bins, dtype=np.float32)
        v_env[: int(v_raw.size)] = v_raw
    else:
        v_env = v_raw[:n_bins]

    l_env = np.zeros(n_bins, dtype=np.float32)
    for idx, line in enumerate(sung_lines):
        t_start = line.start_sec
        t_next = (
            sung_lines[idx + 1].start_sec
            if idx + 1 < len(sung_lines)
            else (line.end_sec if line.end_sec is not None else t_start + 3.0)
        )
        t_span_end = min(t_next, t_start + 3.0)
        b0 = max(0, min(n_bins, round(t_start / dt)))
        b1 = max(b0, min(n_bins, round(t_span_end / dt)))
        if b1 > b0:
            l_env[b0:b1] = np.maximum(l_env[b0:b1], 1.0)

        if idx == 0:
            is_after_silence = True
        else:
            prev = sung_lines[idx - 1]
            prev_eff_end = (
                prev.end_sec
                if (prev.end_sec is not None and prev.end_sec < t_start)
                else min(t_start, prev.start_sec + 3.0)
            )
            is_after_silence = (t_start - prev_eff_end) >= 2.0

        if is_after_silence:
            anchor_end = min(t_span_end, t_start + 0.5)
            ab1 = max(b0, min(n_bins, round(anchor_end / dt)))
            if ab1 > b0:
                l_env[b0:ab1] += 2.0

    if float(l_env.sum()) <= 0.0:
        return 0.0

    sustained_v = v_env * (
        np.convolve(v_env, np.ones(4, dtype=np.float32), mode="same") >= 3.0
    ).astype(np.float32)
    sustained_cumsum = np.concatenate(
        (np.zeros(1, dtype=np.float32), np.cumsum(sustained_v, dtype=np.float32))
    )
    first_sung_start = sung_lines[0].start_sec

    # Mean-center both envelopes (Pearson correlation) so continuously sung tracks
    # with high duty cycle are not drowned by a constant DC overlap baseline.
    v_centered = v_env - float(v_env.mean())
    l_centered = l_env - float(l_env.mean())
    norm_denom = float(np.linalg.norm(v_centered) * np.linalg.norm(l_centered))
    if norm_denom <= 1e-9:
        return 0.0
    total_sustained = max(20.0, float(sustained_cumsum[-1]))

    def _score_delta(delta: float) -> float:
        shift_bins = round(delta / dt)
        if shift_bins == 0:
            corr = float(np.dot(v_centered, l_centered)) / norm_denom
        elif shift_bins > 0:
            if shift_bins >= n_bins:
                corr = 0.0
            else:
                corr = (
                    float(np.dot(v_centered[shift_bins:], l_centered[: n_bins - shift_bins]))
                    / norm_denom
                )
        else:
            neg = -shift_bins
            if neg >= n_bins:
                corr = 0.0
            else:
                corr = (
                    float(np.dot(v_centered[: n_bins - neg], l_centered[neg:]))
                    / norm_denom
                )

        first_shifted = max(0.0, first_sung_start + delta)
        first_bin = max(0, min(n_bins, round(first_shifted / dt)))
        pre_vocal_ratio = float(sustained_cumsum[first_bin]) / total_sustained
        return corr - 1.5 * pre_vocal_ratio

    score_zero = _score_delta(0.0)
    best_delta = 0.0
    best_score = score_zero

    num_steps = max(1, round((2.0 * max_shift_sec) / step_sec))
    for step_idx in range(num_steps + 1):
        cand_delta = round(-max_shift_sec + step_idx * step_sec, 4)
        if cand_delta > max_shift_sec + 1e-6:
            break
        score = _score_delta(cand_delta)
        if score > best_score + 1e-9:
            best_score = score
            best_delta = cand_delta

    best_rounded = round(best_delta, 2)
    if abs(best_rounded) < 0.20:
        return 0.0
    if score_zero <= 0.0:
        if best_score > score_zero + 0.08 and best_score > 0.10:
            return best_rounded
        return 0.0
    if best_score >= score_zero * 1.12 and (best_score - score_zero) >= 0.05:
        return best_rounded
    return 0.0


def _extract_raw_chords(
    chords: Sequence[ChordSegment | dict[str, Any]],
) -> list[tuple[float, float, str]]:
    extracted: list[tuple[float, float, str]] = []
    for item in chords:
        if isinstance(item, dict):
            start_sec = float(item["start_sec"])
            end_sec = float(item["end_sec"])
            label = str(item["chord"])
        else:
            start_sec = float(item.start_sec)
            end_sec = float(item.end_sec)
            label = str(item.chord)
        if end_sec <= start_sec:
            continue
        extracted.append((start_sec, end_sec, label))
    extracted.sort(key=lambda entry: (entry[0], entry[1]))
    return extracted


def _prepare_timed_chords(
    chords: Sequence[ChordSegment | dict[str, Any]],
    *,
    semitone_shift: int,
    capo: int,
    prefer_flats_target: bool,
    prefer_flats_display: bool,
    min_chord_duration_sec: float,
) -> list[_TimedChord]:
    raw_items = _extract_raw_chords(chords)
    if not raw_items:
        return []

    if len(raw_items) > 1 and min_chord_duration_sec > 0.0:
        filtered = [
            item for item in raw_items if (item[1] - item[0]) >= min_chord_duration_sec
        ]
        if not filtered:
            filtered = [max(raw_items, key=lambda item: item[1] - item[0])]
    else:
        filtered = raw_items

    display_shift = semitone_shift - capo
    coalesced: list[_TimedChord] = []
    for start_sec, end_sec, raw_label in filtered:
        original = normalize_chord_label(raw_label)
        target_c = transpose_chord(
            original,
            semitone_shift,
            prefer_flats=prefer_flats_target,
        )
        display_c = transpose_chord(
            original,
            display_shift,
            prefer_flats=prefer_flats_display,
        )
        if coalesced and coalesced[-1].chord == display_c:
            prev = coalesced[-1]
            coalesced[-1] = _TimedChord(
                start_sec=prev.start_sec,
                end_sec=max(prev.end_sec, end_sec),
                chord=prev.chord,
                original_chord=prev.original_chord,
                target_chord=prev.target_chord,
            )
        else:
            coalesced.append(
                _TimedChord(
                    start_sec=start_sec,
                    end_sec=end_sec,
                    chord=display_c,
                    original_chord=original,
                    target_chord=target_c,
                )
            )
    return coalesced


def _is_cjk_wide(ch: str) -> bool:
    return unicodedata.east_asian_width(ch) in ("W", "F")


def _is_latin_word_char(ch: str) -> bool:
    if ch.isspace() or _is_cjk_wide(ch):
        return False
    return ch.isalnum() or ch in {"'", "\u2019"}


def _snap_to_word_boundary(text: str, raw_idx: int) -> int:
    text_len = len(text)
    if text_len == 0:
        return 0

    idx = max(0, min(raw_idx, text_len - 1))

    if text[idx].isspace():
        nxt = idx
        while nxt < text_len and text[nxt].isspace():
            nxt += 1
        if nxt < text_len:
            return nxt
        prev = idx
        while prev > 0 and text[prev].isspace():
            prev -= 1
        idx = prev

    if idx > 0 and _is_latin_word_char(text[idx - 1]) and _is_latin_word_char(text[idx]):
        word_start = idx
        while word_start > 0 and _is_latin_word_char(text[word_start - 1]):
            word_start -= 1

        word_end = idx
        while word_end < text_len and _is_latin_word_char(text[word_end]):
            word_end += 1

        next_word = word_end
        while next_word < text_len and text[next_word].isspace():
            next_word += 1

        dist_left = idx - word_start
        if next_word < text_len and (next_word - idx) < dist_left:
            return next_word
        return word_start

    return idx


def _advance_past_collision(text: str, min_idx: int) -> int:
    text_len = len(text)
    if min_idx >= text_len:
        return min_idx

    cand = min_idx
    if cand > 0 and _is_latin_word_char(text[cand - 1]) and _is_latin_word_char(text[cand]):
        while cand < text_len and _is_latin_word_char(text[cand]):
            cand += 1
    while cand < text_len and text[cand].isspace():
        cand += 1
    return cand if cand < text_len else min(text_len, min_idx)


def _find_active_chord(
    timed_chords: Sequence[_TimedChord],
    timestamp_sec: float,
) -> tuple[int, _TimedChord] | None:
    for idx, chord in enumerate(timed_chords):
        if chord.start_sec <= timestamp_sec < chord.end_sec:
            return idx, chord
    return None


def _slice_jianpu_for_span(
    notes: Sequence[JianpuNote] | None,
    start_sec: float,
    end_sec: float,
) -> tuple[list[JianpuNote], str | None]:
    """Slice timed JianpuNote items for `[start_sec, end_sec)` and format space-joined text."""
    if notes is None:
        return [], None
    line_notes = filter_line_jianpu_notes(notes, start_sec, end_sec)
    line_text = " ".join(n.text_token for n in line_notes) if line_notes else None
    return line_notes, line_text


def _make_instrumental_line(
    label: str,
    chords: Sequence[_TimedChord],
    *,
    end_cap: float | None = None,
    jianpu_notes: Sequence[JianpuNote] | None = None,
    instrumental_jianpu_notes: Sequence[JianpuNote] | None = None,
) -> SheetLine:
    start_sec = chords[0].start_sec
    raw_end = chords[-1].end_sec
    end_sec = min(raw_end, end_cap) if end_cap is not None else raw_end
    end_sec = max(start_sec, end_sec)
    inline = [
        InlineChord(
            char_index=idx,
            chord=c.chord,
            original_chord=c.original_chord,
            timestamp_sec=round(c.start_sec, 3),
        )
        for idx, c in enumerate(chords)
    ]
    line_notes, jianpu_text = _slice_jianpu_for_span(jianpu_notes, start_sec, end_sec)
    inst_notes, inst_text = _slice_jianpu_for_span(
        instrumental_jianpu_notes, start_sec, end_sec
    )
    return SheetLine(
        kind="instrumental",
        label=label,
        start_sec=round(start_sec, 3),
        end_sec=round(end_sec, 3),
        text="",
        chords=inline,
        jianpu_text=jianpu_text,
        jianpu_notes=line_notes,
        instrumental_jianpu_text=inst_text,
        instrumental_jianpu_notes=inst_notes,
    )


def _prepare_sheet_jianpu(
    melody_notes: Sequence[NoteEvent | JianpuNote] | None,
    *,
    original_key: str | None,
    target_key: str | None,
    tempo_bpm: float | None,
    timed_chords: Sequence[Any] | None = None,
    annotate_vocal: bool = False,
) -> tuple[list[JianpuNote] | None, str | None, bool]:
    """Convert optional melody notes to Movable-Do Jianpu notes and transposed header."""
    if not melody_notes:
        return None, None, False

    jianpu_notes: list[JianpuNote] = []
    if isinstance(melody_notes[0], JianpuNote):
        jianpu_notes = [n for n in melody_notes if isinstance(n, JianpuNote)]
        if annotate_vocal and jianpu_notes:
            jianpu_notes = annotate_vocal_jianpu_notes(
                jianpu_notes,
                timed_chords=timed_chords,
            )
    else:
        note_events = [n for n in melody_notes if isinstance(n, NoteEvent)]
        if note_events:
            resolved_tempo = tempo_bpm if tempo_bpm is not None else 100.0
            score_key = original_key or "C Major"
            try:
                jscore = notes_to_jianpu(
                    note_events,
                    key=score_key,
                    tempo_bpm=resolved_tempo,
                    timed_chords=timed_chords if annotate_vocal else None,
                    annotate_style=annotate_vocal,
                )
            except ValueError:
                jscore = notes_to_jianpu(
                    note_events,
                    key="C Major",
                    tempo_bpm=resolved_tempo,
                    timed_chords=timed_chords if annotate_vocal else None,
                    annotate_style=annotate_vocal,
                )
            jianpu_notes = jscore.notes

    if not jianpu_notes:
        return None, None, False

    header_key = target_key or original_key or "C Major"
    try:
        _pc, jianpu_key_header, _flats = resolve_jianpu_tonic(header_key)
    except ValueError:
        jianpu_key_header = "1=C"

    return jianpu_notes, jianpu_key_header, True


def _parse_beats_per_bar(time_signature: str | None) -> int:
    if not time_signature:
        return 4
    parts = time_signature.strip().split("/", 1)
    try:
        num = int(parts[0])
        return num if 1 <= num <= 12 else 4
    except ValueError:
        return 4


def _compute_line_barlines(
    start_sec: float,
    end_sec: float,
    *,
    tempo_bpm: float | None,
    beat_offset_sec: float | None,
    time_signature: str | None,
) -> list[Barline]:
    """Compute standard musical barline timestamps falling inside `[start_sec, end_sec]`."""
    if tempo_bpm is None or not math.isfinite(tempo_bpm) or tempo_bpm <= 0.0:
        return []
    if end_sec <= start_sec:
        return []
    beats_per_bar = _parse_beats_per_bar(time_signature)
    bar_sec = float(beats_per_bar) * 60.0 / float(tempo_bpm)
    if not math.isfinite(bar_sec) or bar_sec <= 0.0:
        return []

    raw_phase = (
        float(beat_offset_sec)
        if beat_offset_sec is not None and math.isfinite(beat_offset_sec)
        else 0.0
    )
    phase = raw_phase % bar_sec
    if abs(phase - bar_sec) < 1e-6:
        phase = 0.0

    k_min = max(0, math.ceil((start_sec - 1e-6 - phase) / bar_sec))
    k_max = math.floor((end_sec + 1e-6 - phase) / bar_sec)
    if k_max < k_min:
        return []

    bars: list[Barline] = []
    for k in range(k_min, k_max + 1):
        t = phase + k * bar_sec
        if t < start_sec - 1e-6 or t > end_sec + 1e-6:
            continue
        clamped_t = round(max(start_sec, min(end_sec, t)), 3)
        bars.append(Barline(time_sec=clamped_t, bar_number=k + 1))
    return bars


def _attach_barlines(
    lines: Sequence[SheetLine],
    *,
    tempo_bpm: float | None,
    beat_offset_sec: float | None,
    time_signature: str | None,
) -> list[SheetLine]:
    if tempo_bpm is None or not math.isfinite(tempo_bpm) or tempo_bpm <= 0.0:
        return list(lines)
    out: list[SheetLine] = []
    for line in lines:
        barlines = _compute_line_barlines(
            line.start_sec,
            line.end_sec,
            tempo_bpm=tempo_bpm,
            beat_offset_sec=beat_offset_sec,
            time_signature=time_signature,
        )
        out.append(
            SheetLine(
                kind=line.kind,
                label=line.label,
                start_sec=line.start_sec,
                end_sec=line.end_sec,
                text=line.text,
                chords=line.chords,
                jianpu_text=line.jianpu_text,
                jianpu_notes=line.jianpu_notes,
                instrumental_jianpu_text=line.instrumental_jianpu_text,
                instrumental_jianpu_notes=line.instrumental_jianpu_notes,
                lead_jianpu_notes=line.lead_jianpu_notes,
                fill_jianpu_notes=line.fill_jianpu_notes,
                bass_jianpu_notes=line.bass_jianpu_notes,
                barlines=barlines,
            )
        )
    return out


def _resolve_inline_chord_span(
    ic: InlineChord,
    line_end_sec: float,
    timed_chords: Sequence[_TimedChord],
) -> tuple[float, float]:
    for tc in timed_chords:
        if tc.chord == "N":
            continue
        if abs(tc.start_sec - ic.timestamp_sec) <= 0.05:
            return tc.start_sec, max(tc.start_sec + 0.05, tc.end_sec)
    active = _find_active_chord(timed_chords, ic.timestamp_sec)
    if active is not None and active[1].chord != "N":
        tc = active[1]
        start = max(tc.start_sec, ic.timestamp_sec)
        return start, max(start + 0.05, tc.end_sec)
    return ic.timestamp_sec, max(ic.timestamp_sec + 0.05, line_end_sec)


def _enrich_lines_with_arrangement(
    lines: Sequence[SheetLine],
    *,
    timed_chords: Sequence[_TimedChord],
    inst_jianpu_notes: Sequence[JianpuNote] | None,
    bass_jianpu_notes: Sequence[JianpuNote] | None,
    polyphonic_notes: Sequence[PolyphonicNote | dict[str, Any]] | None,
    tempo_bpm: float | None,
    beat_offset_sec: float | None,
) -> tuple[list[SheetLine], bool, bool, bool]:
    eff_tempo = tempo_bpm if tempo_bpm is not None and tempo_bpm > 0.0 else 100.0
    eff_offset = (
        float(beat_offset_sec)
        if beat_offset_sec is not None and math.isfinite(beat_offset_sec)
        else 0.0
    )
    prepared_poly = prepare_polyphonic_notes(polyphonic_notes) if polyphonic_notes else []
    texture_cache: dict[tuple[float, float], Any] = {}
    enriched: list[SheetLine] = []

    for line in lines:
        updated_chords: list[InlineChord] = []
        for ic in line.chords:
            if prepared_poly and ic.chord != "N":
                span_start, span_end = _resolve_inline_chord_span(
                    ic, line.end_sec, timed_chords
                )
                cache_key = (round(span_start, 3), round(span_end, 3))
                if cache_key not in texture_cache:
                    texture_cache[cache_key] = classify_chord_texture(
                        prepared_poly,
                        span_start,
                        span_end,
                        tempo_bpm=eff_tempo,
                        beat_offset_sec=eff_offset,
                    )
                tex = texture_cache[cache_key]
                if tex is not None:
                    updated_chords.append(
                        replace(
                            ic,
                            texture=tex.kind,
                            texture_label=tex.label,
                            texture_detail=tex.detail,
                        )
                    )
                else:
                    updated_chords.append(ic)
            else:
                updated_chords.append(ic)

        if line.kind == "lyric":
            lead_notes = [replace(n, source="vocal") for n in line.jianpu_notes]
            fill_notes = (
                extract_vocal_gap_fills(
                    line.start_sec,
                    line.end_sec,
                    line.jianpu_notes,
                    inst_jianpu_notes,
                    tempo_bpm=eff_tempo,
                )
                if line.jianpu_notes and inst_jianpu_notes
                else []
            )
        else:
            lead_notes = [
                replace(n, source="instrumental") for n in line.instrumental_jianpu_notes
            ]
            fill_notes = []

        if bass_jianpu_notes:
            sliced_bass, _ = _slice_jianpu_for_span(
                bass_jianpu_notes, line.start_sec, line.end_sec
            )
            bass_notes = [replace(n, source="bass") for n in sliced_bass]
        else:
            bass_notes = []

        enriched.append(
            replace(
                line,
                chords=updated_chords,
                lead_jianpu_notes=lead_notes,
                fill_jianpu_notes=fill_notes,
                bass_jianpu_notes=bass_notes,
            )
        )

    has_bass = any(bool(ln.bass_jianpu_notes) for ln in enriched)
    has_fill = any(bool(ln.fill_jianpu_notes) for ln in enriched)
    has_textures = any(
        ic.texture is not None for ln in enriched for ic in ln.chords
    )
    return enriched, has_bass, has_fill, has_textures


def align_chords_and_lyrics(
    chords: Sequence[ChordSegment | dict[str, Any]],
    lrc_text: str | None = None,
    *,
    title: str = "Untitled",
    artist: str | None = None,
    original_key: str | None = None,
    semitone_shift: int = 0,
    capo: int = 0,
    duration_sec: float | None = None,
    line_start_snap_sec: float = 0.12,
    min_chord_duration_sec: float = 0.15,
    melody_notes: Sequence[NoteEvent | JianpuNote] | None = None,
    instrumental_melody_notes: Sequence[NoteEvent | JianpuNote] | None = None,
    polyphonic_notes: Sequence[PolyphonicNote | dict[str, Any]] | None = None,
    bass_melody_notes: Sequence[NoteEvent | JianpuNote] | None = None,
    tempo_bpm: float | None = None,
    beat_offset_sec: float | None = None,
    time_signature: str | None = "4/4",
    jianpu_detail_level: str | None = None,
    lyric_offset_sec: float = 0.0,
) -> AlignedChordSheet:
    """Align timestamped chord segments with optional LRC lyrics into a structured chord sheet."""
    if capo < 0:
        raise ValueError("capo must be >= 0.")
    if line_start_snap_sec < 0.0:
        raise ValueError("line_start_snap_sec must be >= 0.0.")

    clean_orig_key = original_key.strip() if original_key and original_key.strip() else None
    target_key: str | None = None
    key_signature: KeySignature | None = None
    play_key: str | None = None

    if clean_orig_key is not None:
        try:
            target_key = transpose_key(clean_orig_key, semitone_shift)
            key_signature = get_key_signature(target_key)
            play_key = transpose_key(target_key, -capo)
        except ValueError:
            target_key = clean_orig_key
            play_key = clean_orig_key

    prefer_flats_target = key_prefers_flats(target_key)
    prefer_flats_display = key_prefers_flats(play_key if capo else target_key)

    timed_chords = _prepare_timed_chords(
        chords,
        semitone_shift=semitone_shift,
        capo=capo,
        prefer_flats_target=prefer_flats_target,
        prefer_flats_display=prefer_flats_display,
        min_chord_duration_sec=min_chord_duration_sec,
    )

    target_chords = [c.target_chord for c in timed_chords if c.target_chord != "N"]
    capo_recs = recommend_capo(target_chords, target_key)

    resolved_lyric_offset = (
        round(float(lyric_offset_sec), 4)
        if math.isfinite(lyric_offset_sec)
        else 0.0
    )
    lrc_tags: dict[str, str] = {}
    lrc_lines: list[LrcLine] = []
    if lrc_text and lrc_text.strip():
        lrc_tags, lrc_lines = parse_lrc(lrc_text, duration_sec=duration_sec)
        if abs(resolved_lyric_offset) > 1e-6 and lrc_lines:
            max_dur = round(float(duration_sec), 4) if duration_sec is not None else None
            shifted_lines: list[LrcLine] = []
            for line in lrc_lines:
                new_start = round(max(0.0, line.start_sec + resolved_lyric_offset), 4)
                if line.end_sec is not None:
                    new_end = round(
                        max(new_start, line.end_sec + resolved_lyric_offset), 4
                    )
                    if max_dur is not None:
                        new_end = max(new_start, min(max_dur, new_end))
                else:
                    new_end = None
                shifted_lines.append(
                    LrcLine(
                        start_sec=new_start,
                        end_sec=new_end,
                        text=line.text,
                        is_metadata=line.is_metadata,
                    )
                )
            lrc_lines = shifted_lines

    clean_title = title.strip() if title and title.strip() else "Untitled"
    if clean_title == "Untitled" and lrc_tags.get("ti"):
        clean_title = lrc_tags["ti"]

    clean_artist = artist.strip() if artist and artist.strip() else None
    if clean_artist is None and lrc_tags.get("ar"):
        clean_artist = lrc_tags["ar"]

    credits = [line.text for line in lrc_lines if line.is_metadata]
    sung_lines = [line for line in lrc_lines if not line.is_metadata]

    jianpu_notes, jianpu_key_header, has_jianpu = _prepare_sheet_jianpu(
        melody_notes,
        original_key=clean_orig_key,
        target_key=target_key,
        tempo_bpm=tempo_bpm,
        timed_chords=timed_chords,
        annotate_vocal=True,
    )
    inst_jianpu_notes, inst_jianpu_key_header, has_instrumental_jianpu = _prepare_sheet_jianpu(
        instrumental_melody_notes,
        original_key=clean_orig_key,
        target_key=target_key,
        tempo_bpm=tempo_bpm,
    )
    effective_jianpu_key_header = jianpu_key_header or inst_jianpu_key_header
    instrumental_note_count = len(inst_jianpu_notes) if inst_jianpu_notes else 0

    resolved_tempo_bpm = (
        round(float(tempo_bpm), 2)
        if tempo_bpm is not None and math.isfinite(tempo_bpm) and tempo_bpm > 0.0
        else None
    )
    resolved_time_sig = (time_signature or "4/4") if resolved_tempo_bpm is not None else None
    resolved_beat_offset = (
        round(float(beat_offset_sec), 4)
        if beat_offset_sec is not None and math.isfinite(beat_offset_sec)
        else (0.0 if resolved_tempo_bpm is not None else None)
    )
    if (
        resolved_tempo_bpm is not None
        and beat_offset_sec is not None
        and math.isfinite(beat_offset_sec)
        and timed_chords
    ):
        resolved_beat_offset = align_bar_phase_to_chords(
            resolved_tempo_bpm,
            float(beat_offset_sec),
            timed_chords,
            beats_per_bar=_parse_beats_per_bar(resolved_time_sig),
        )

    effective_bass_notes: Sequence[NoteEvent | JianpuNote] | None = bass_melody_notes
    if effective_bass_notes is None and polyphonic_notes:
        effective_bass_notes = extract_bassline_notes(
            polyphonic_notes,
            timed_chords,
            tempo_bpm=resolved_tempo_bpm if resolved_tempo_bpm is not None else 100.0,
            beat_offset_sec=resolved_beat_offset if resolved_beat_offset is not None else 0.0,
            grid_subdivision=8,
        )
    bass_jianpu_notes_all, bass_key_header, _has_bass_raw = _prepare_sheet_jianpu(
        effective_bass_notes,
        original_key=clean_orig_key,
        target_key=target_key,
        tempo_bpm=tempo_bpm,
    )
    effective_jianpu_key_header = effective_jianpu_key_header or bass_key_header

    if not sung_lines:
        non_n = [c for c in timed_chords if c.chord != "N"]
        chart_lines: list[SheetLine] = []
        for idx in range(0, len(non_n), 4):
            chunk = non_n[idx : idx + 4]
            bar_start = idx + 1
            bar_end = idx + len(chunk)
            chart_lines.append(
                _make_instrumental_line(
                    f"Bars {bar_start}-{bar_end}",
                    chunk,
                    jianpu_notes=jianpu_notes,
                    instrumental_jianpu_notes=inst_jianpu_notes,
                )
            )
        chart_lines = _attach_barlines(
            chart_lines,
            tempo_bpm=resolved_tempo_bpm,
            beat_offset_sec=resolved_beat_offset,
            time_signature=resolved_time_sig,
        )
        chart_lines, has_bass_jianpu, has_fill_jianpu, has_chord_textures = (
            _enrich_lines_with_arrangement(
                chart_lines,
                timed_chords=timed_chords,
                inst_jianpu_notes=inst_jianpu_notes,
                bass_jianpu_notes=bass_jianpu_notes_all,
                polyphonic_notes=polyphonic_notes,
                tempo_bpm=resolved_tempo_bpm,
                beat_offset_sec=resolved_beat_offset,
            )
        )
        return AlignedChordSheet(
            title=clean_title,
            artist=clean_artist,
            original_key=clean_orig_key,
            target_key=target_key,
            semitone_shift=semitone_shift,
            capo=capo,
            play_key=play_key,
            key_signature=key_signature,
            capo_recommendations=capo_recs,
            credits=credits,
            lines=chart_lines,
            has_lyrics=False,
            jianpu_key_header=effective_jianpu_key_header,
            has_jianpu=has_jianpu,
            has_instrumental_jianpu=has_instrumental_jianpu,
            has_bass_jianpu=has_bass_jianpu,
            has_fill_jianpu=has_fill_jianpu,
            has_chord_textures=has_chord_textures,
            instrumental_note_count=instrumental_note_count,
            tempo_bpm=resolved_tempo_bpm,
            time_signature=resolved_time_sig,
            beat_offset_sec=resolved_beat_offset,
            jianpu_detail_level=jianpu_detail_level,
            lyric_offset_sec=resolved_lyric_offset,
        )

    sheet_lines: list[SheetLine] = []
    consumed_indices: set[int] = set()

    first_sung_start = sung_lines[0].start_sec
    intro_cutoff = first_sung_start - line_start_snap_sec
    intro_chords = [c for c in timed_chords if c.chord != "N" and c.start_sec < intro_cutoff]
    if intro_chords:
        sheet_lines.append(
            _make_instrumental_line(
                "Intro",
                intro_chords,
                end_cap=first_sung_start,
                jianpu_notes=jianpu_notes,
                instrumental_jianpu_notes=inst_jianpu_notes,
            )
        )

    final_sung_end = sung_lines[-1].end_sec
    if final_sung_end is None:
        final_sung_end = sung_lines[-1].start_sec + 4.0

    for line_idx, lrc_line in enumerate(sung_lines):
        t_start = lrc_line.start_sec
        t_end = lrc_line.end_sec if lrc_line.end_sec is not None else t_start + 4.0
        next_line = sung_lines[line_idx + 1] if line_idx + 1 < len(sung_lines) else None

        interlude_gap: tuple[float, float] | None = None
        if next_line is not None:
            explicit_gap = next_line.start_sec - t_end
            if explicit_gap >= _INTERLUDE_MIN_GAP_SEC:
                interlude_gap = (t_end, next_line.start_sec)
            elif (next_line.start_sec - t_start) >= _IMPLICIT_INTERLUDE_MIN_SPAN_SEC:
                est_end = t_start + min(6.0, max(4.0, len(lrc_line.text) * 0.2))
                if (next_line.start_sec - est_end) >= _INTERLUDE_MIN_GAP_SEC:
                    gap_cutoff = next_line.start_sec - max(line_start_snap_sec, _END_GUARD_SEC)
                    candidate_gap_chords = [
                        c
                        for c in timed_chords
                        if c.chord != "N" and est_end <= c.start_sec < gap_cutoff
                    ]
                    if len(candidate_gap_chords) >= 2:
                        t_end = est_end
                        interlude_gap = (est_end, next_line.start_sec)
        else:
            if (t_end - t_start) >= _IMPLICIT_OUTRO_MIN_SPAN_SEC:
                est_end = t_start + min(6.0, max(4.0, len(lrc_line.text) * 0.2))
                trailing_chords = [
                    c for c in timed_chords if c.chord != "N" and c.start_sec >= est_end
                ]
                if trailing_chords:
                    t_end = est_end
            final_sung_end = t_end

        # Trailing interlude splitting when vocal ends >= 2.0s before line end on >= 3.5s lines.
        original_t_end = t_end
        trailing_interlude_span: tuple[float, float] | None = None
        if jianpu_notes and (t_end - t_start) >= 3.5:
            raw_line_notes = filter_line_jianpu_notes(jianpu_notes, t_start, t_end)
            if raw_line_notes:
                last_note_end = max(n.end_sec for n in raw_line_notes)
                if last_note_end > t_start and (t_end - last_note_end) >= 2.0:
                    trimmed_end = min(t_end, last_note_end + 0.45)
                    if trimmed_end > t_start + 0.1 and (t_end - trimmed_end) >= 1.0:
                        if interlude_gap is not None:
                            interlude_gap = (trimmed_end, interlude_gap[1])
                        else:
                            trailing_interlude_span = (trimmed_end, t_end)
                            if next_line is None:
                                final_sung_end = original_t_end
                        t_end = trimmed_end

        effective_dur = max(t_end - t_start, 0.01)
        inline_chords: list[InlineChord] = []

        # 1. Line-start chord: check tight snap window (t_start, t_start + line_start_snap_sec]
        snapped_start: tuple[int, _TimedChord] | None = None
        if line_start_snap_sec > 0.0:
            snap_limit = t_start + line_start_snap_sec
            for c_idx, chord in enumerate(timed_chords):
                if chord.chord == "N" or c_idx in consumed_indices:
                    continue
                if t_start < chord.start_sec <= snap_limit:
                    snapped_start = (c_idx, chord)
                    break

        if snapped_start is not None:
            c_idx, chord = snapped_start
            consumed_indices.add(c_idx)
            inline_chords.append(
                InlineChord(
                    char_index=0,
                    chord=chord.chord,
                    original_chord=chord.original_chord,
                    timestamp_sec=round(chord.start_sec, 3),
                )
            )
        else:
            active = _find_active_chord(timed_chords, t_start)
            if active is not None and active[1].chord != "N":
                c_idx, chord = active
                consumed_indices.add(c_idx)
                inline_chords.append(
                    InlineChord(
                        char_index=0,
                        chord=chord.chord,
                        original_chord=chord.original_chord,
                        timestamp_sec=round(chord.start_sec, 3),
                    )
                )

        # 2. Mid-line chords starting inside (t_start + line_start_snap_sec, t_end - 0.05]
        mid_start = t_start + line_start_snap_sec
        mid_end = t_end - _END_GUARD_SEC
        text = lrc_line.text
        text_len = len(text)

        for c_idx, chord in enumerate(timed_chords):
            if chord.chord == "N" or c_idx in consumed_indices:
                continue
            if not (mid_start < chord.start_sec <= mid_end):
                continue

            ratio = (chord.start_sec - t_start) / effective_dur
            clamped_ratio = max(0.0, min(0.98, ratio))
            raw_char_idx = round(clamped_ratio * text_len)
            snapped_idx = _snap_to_word_boundary(text, raw_char_idx)

            if inline_chords and snapped_idx <= inline_chords[-1].char_index:
                prev_idx = inline_chords[-1].char_index
                snapped_idx = _advance_past_collision(text, prev_idx + 1)
                if snapped_idx <= prev_idx:
                    snapped_idx = prev_idx + 1

            consumed_indices.add(c_idx)
            inline_chords.append(
                InlineChord(
                    char_index=snapped_idx,
                    chord=chord.chord,
                    original_chord=chord.original_chord,
                    timestamp_sec=round(chord.start_sec, 3),
                )
            )

        line_notes, line_jianpu = _slice_jianpu_for_span(jianpu_notes, t_start, t_end)
        inst_line_notes, inst_line_jianpu = _slice_jianpu_for_span(
            inst_jianpu_notes, t_start, t_end
        )
        sheet_lines.append(
            SheetLine(
                kind="lyric",
                label=None,
                start_sec=round(t_start, 3),
                end_sec=round(t_end, 3),
                text=text,
                chords=inline_chords,
                jianpu_text=line_jianpu,
                jianpu_notes=line_notes,
                instrumental_jianpu_text=inst_line_jianpu,
                instrumental_jianpu_notes=inst_line_notes,
            )
        )

        # 3. Trailing interlude split from current line, or interlude gap between sung lines
        if trailing_interlude_span is not None:
            gap_start, gap_end = trailing_interlude_span
            gap_cutoff = (
                gap_end - max(line_start_snap_sec, _END_GUARD_SEC)
                if next_line is not None
                else gap_end - _END_GUARD_SEC
            )
            trailing_chords_list: list[_TimedChord] = []
            for c_idx, chord in enumerate(timed_chords):
                if chord.chord == "N" or c_idx in consumed_indices:
                    continue
                if (gap_start - _END_GUARD_SEC) < chord.start_sec < gap_cutoff:
                    trailing_chords_list.append(chord)
                    consumed_indices.add(c_idx)
            trailing_inline: list[InlineChord] = []
            if not trailing_chords_list or trailing_chords_list[0].start_sec > gap_start + 0.15:
                active_gap = _find_active_chord(timed_chords, gap_start)
                if active_gap is not None and active_gap[1].chord != "N":
                    c_active = active_gap[1]
                    trailing_inline.append(
                        InlineChord(
                            char_index=0,
                            chord=c_active.chord,
                            original_chord=c_active.original_chord,
                            timestamp_sec=round(gap_start, 3),
                        )
                    )
            for c in trailing_chords_list:
                trailing_inline.append(
                    InlineChord(
                        char_index=len(trailing_inline),
                        chord=c.chord,
                        original_chord=c.original_chord,
                        timestamp_sec=round(c.start_sec, 3),
                    )
                )
            trailing_notes, trailing_jianpu = _slice_jianpu_for_span(
                jianpu_notes, gap_start, gap_end
            )
            trailing_inst_notes, trailing_inst_jianpu = _slice_jianpu_for_span(
                inst_jianpu_notes, gap_start, gap_end
            )
            sheet_lines.append(
                SheetLine(
                    kind="instrumental",
                    label="Interlude",
                    start_sec=round(gap_start, 3),
                    end_sec=round(gap_end, 3),
                    text="",
                    chords=trailing_inline,
                    jianpu_text=trailing_jianpu,
                    jianpu_notes=trailing_notes,
                    instrumental_jianpu_text=trailing_inst_jianpu,
                    instrumental_jianpu_notes=trailing_inst_notes,
                )
            )

        if interlude_gap is not None:
            gap_start, gap_end = interlude_gap
            gap_cutoff = gap_end - max(line_start_snap_sec, _END_GUARD_SEC)
            gap_chords: list[_TimedChord] = []
            for c_idx, chord in enumerate(timed_chords):
                if chord.chord == "N" or c_idx in consumed_indices:
                    continue
                if gap_start <= chord.start_sec < gap_cutoff:
                    gap_chords.append(chord)
                    consumed_indices.add(c_idx)
            if len(gap_chords) >= 2:
                sheet_lines.append(
                    _make_instrumental_line(
                        "Interlude",
                        gap_chords,
                        end_cap=gap_end,
                        jianpu_notes=jianpu_notes,
                        instrumental_jianpu_notes=inst_jianpu_notes,
                    )
                )

    # 4. Outro chords after the final sung line
    outro_chords = [
        chord
        for c_idx, chord in enumerate(timed_chords)
        if chord.chord != "N"
        and c_idx not in consumed_indices
        and chord.start_sec >= final_sung_end
    ]
    if outro_chords:
        sheet_lines.append(
            _make_instrumental_line(
                "Outro",
                outro_chords,
                jianpu_notes=jianpu_notes,
                instrumental_jianpu_notes=inst_jianpu_notes,
            )
        )

    sheet_lines = _attach_barlines(
        sheet_lines,
        tempo_bpm=resolved_tempo_bpm,
        beat_offset_sec=resolved_beat_offset,
        time_signature=resolved_time_sig,
    )
    sheet_lines, has_bass_jianpu, has_fill_jianpu, has_chord_textures = (
        _enrich_lines_with_arrangement(
            sheet_lines,
            timed_chords=timed_chords,
            inst_jianpu_notes=inst_jianpu_notes,
            bass_jianpu_notes=bass_jianpu_notes_all,
            polyphonic_notes=polyphonic_notes,
            tempo_bpm=resolved_tempo_bpm,
            beat_offset_sec=resolved_beat_offset,
        )
    )

    return AlignedChordSheet(
        title=clean_title,
        artist=clean_artist,
        original_key=clean_orig_key,
        target_key=target_key,
        semitone_shift=semitone_shift,
        capo=capo,
        play_key=play_key,
        key_signature=key_signature,
        capo_recommendations=capo_recs,
        credits=credits,
        lines=sheet_lines,
        has_lyrics=True,
        jianpu_key_header=effective_jianpu_key_header,
        has_jianpu=has_jianpu,
        has_instrumental_jianpu=has_instrumental_jianpu,
        has_bass_jianpu=has_bass_jianpu,
        has_fill_jianpu=has_fill_jianpu,
        has_chord_textures=has_chord_textures,
        instrumental_note_count=instrumental_note_count,
        tempo_bpm=resolved_tempo_bpm,
        time_signature=resolved_time_sig,
        beat_offset_sec=resolved_beat_offset,
        jianpu_detail_level=jianpu_detail_level,
        lyric_offset_sec=resolved_lyric_offset,
    )


def parse_chordpro_to_sheet(
    chordpro_text: str,
    *,
    title: str | None = None,
    artist: str | None = None,
    original_key: str | None = None,
    semitone_shift: int = 0,
    capo: int = 0,
) -> AlignedChordSheet:
    """Convert ChordPro text into an AlignedChordSheet with transposition and capo info."""
    if capo < 0:
        raise ValueError("capo must be >= 0.")

    headers = parse_chordpro_header(chordpro_text)
    clean_title = (title or "").strip() or headers.get("title") or "Untitled"
    clean_artist = (artist or "").strip() or headers.get("artist") or None
    clean_orig_key = (original_key or "").strip() or headers.get("key") or None

    target_key: str | None = None
    key_signature: KeySignature | None = None
    play_key: str | None = None

    if clean_orig_key is not None:
        try:
            target_key = transpose_key(clean_orig_key, semitone_shift)
            key_signature = get_key_signature(target_key)
            play_key = transpose_key(target_key, -capo)
        except ValueError:
            target_key = clean_orig_key
            play_key = clean_orig_key

    prefer_flats_target = key_prefers_flats(target_key)
    prefer_flats_display = key_prefers_flats(play_key if capo else target_key)
    display_shift = semitone_shift - capo

    sheet_lines: list[SheetLine] = []
    target_chords: list[str] = []
    has_lyrics = False
    pending_label: str | None = None
    line_index = 0

    for raw_line in chordpro_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        dir_match = _CHORDPRO_DIRECTIVE_LINE_RE.match(stripped)
        if dir_match:
            dir_name = dir_match.group(1).lower()
            dir_val = (dir_match.group(2) or "").strip()
            if dir_name in _CHORDPRO_META_DIRECTIVES:
                continue
            if dir_name in _CHORDPRO_COMMENT_DIRECTIVES:
                pending_label = dir_val or None
                continue
            if dir_name in _CHORDPRO_SECTION_START_DEFAULTS:
                pending_label = dir_val or _CHORDPRO_SECTION_START_DEFAULTS[dir_name]
                continue
            if dir_name in _CHORDPRO_SECTION_END_DIRECTIVES:
                pending_label = None
                continue
            continue

        lyric_parts: list[str] = []
        raw_inline: list[tuple[int, str]] = []
        cursor = 0
        acc_len = 0

        for match in _CHORDPRO_INLINE_CHORD_RE.finditer(raw_line):
            segment = raw_line[cursor : match.start()]
            if segment:
                lyric_parts.append(segment)
                acc_len += len(segment)
            raw_chord = match.group(1).strip()
            if raw_chord:
                raw_inline.append((acc_len, raw_chord))
            cursor = match.end()

        tail = raw_line[cursor:]
        if tail:
            lyric_parts.append(tail)

        plain_text = "".join(lyric_parts)
        line_start = round(line_index * 4.0, 3)
        line_end = round((line_index + 1) * 4.0, 3)
        line_index += 1

        inline_chords: list[InlineChord] = []
        is_instrumental = not plain_text.strip() and bool(raw_inline)

        for idx, (char_idx, raw_chord) in enumerate(raw_inline):
            orig_chord = normalize_chord_label(raw_chord)
            target_chord = transpose_chord(
                orig_chord,
                semitone_shift,
                prefer_flats=prefer_flats_target,
            )
            display_chord = transpose_chord(
                orig_chord,
                display_shift,
                prefer_flats=prefer_flats_display,
            )
            if target_chord != "N":
                target_chords.append(target_chord)

            inline_chords.append(
                InlineChord(
                    char_index=idx if is_instrumental else char_idx,
                    chord=display_chord,
                    original_chord=orig_chord,
                    timestamp_sec=line_start,
                )
            )

        if is_instrumental:
            sheet_lines.append(
                SheetLine(
                    kind="instrumental",
                    label=pending_label,
                    start_sec=line_start,
                    end_sec=line_end,
                    text="",
                    chords=inline_chords,
                )
            )
            pending_label = None
        else:
            has_lyrics = True
            sheet_lines.append(
                SheetLine(
                    kind="lyric",
                    label=pending_label,
                    start_sec=line_start,
                    end_sec=line_end,
                    text=plain_text,
                    chords=inline_chords,
                )
            )
            pending_label = None

    capo_recs = recommend_capo(target_chords, target_key)
    return AlignedChordSheet(
        title=clean_title,
        artist=clean_artist,
        original_key=clean_orig_key,
        target_key=target_key,
        semitone_shift=semitone_shift,
        capo=capo,
        play_key=play_key,
        key_signature=key_signature,
        capo_recommendations=capo_recs,
        credits=[],
        lines=sheet_lines,
        has_lyrics=has_lyrics,
        jianpu_key_header=None,
        has_jianpu=False,
    )


def render_chordpro(sheet: AlignedChordSheet) -> str:
    """Render an AlignedChordSheet as standard ChordPro text."""
    out: list[str] = [f"{{title: {sheet.title}}}"]
    if sheet.artist:
        out.append(f"{{artist: {sheet.artist}}}")
    if sheet.target_key:
        out.append(f"{{key: {sheet.target_key}}}")
    if sheet.capo > 0:
        out.append(f"{{capo: {sheet.capo}}}")

    if sheet.lines:
        out.append("")

    for line in sheet.lines:
        if line.kind == "instrumental":
            if line.label:
                out.append(f"{{comment: {line.label}}}")
            chord_tokens = " ".join(f"[{ic.chord}]" for ic in line.chords)
            if chord_tokens:
                out.append(chord_tokens)
            continue

        if line.label:
            out.append(f"{{comment: {line.label}}}")

        if not line.chords:
            out.append(line.text)
            continue

        parts: list[str] = []
        cursor = 0
        text = line.text
        text_len = len(text)
        for ic in sorted(line.chords, key=lambda item: item.char_index):
            pos = min(max(ic.char_index, cursor), text_len)
            if pos > cursor:
                parts.append(text[cursor:pos])
                cursor = pos
            elif ic.char_index > text_len and parts and not parts[-1].endswith(" "):
                parts.append(" ")
            parts.append(f"[{ic.chord}]")
        if cursor < text_len:
            parts.append(text[cursor:])
        out.append("".join(parts))

    return "\n".join(out)


def _char_display_width(ch: str) -> int:
    return 2 if _is_cjk_wide(ch) else 1


def _text_display_width(text: str) -> int:
    return sum(_char_display_width(ch) for ch in text)


def _format_key_signature_summary(sig: KeySignature | None) -> str:
    if sig is None or sig.count == 0:
        return ""
    noun = "sharp" if sig.type == "sharp" else "flat"
    plural = f"{noun}s" if sig.count != 1 else noun
    return f" ({sig.count} {plural}: {', '.join(sig.accidentals)})"


def render_text_sheet(sheet: AlignedChordSheet) -> str:
    """Render an AlignedChordSheet as two-line monospace chords-over-lyrics text."""
    header_title = f"{sheet.title} - {sheet.artist}" if sheet.artist else sheet.title
    out: list[str] = [header_title]

    if sheet.target_key:
        sig_str = _format_key_signature_summary(sheet.key_signature)
        key_line = f"Key: {sheet.target_key}{sig_str}"
        if sheet.semitone_shift != 0 and sheet.original_key:
            sign = "+" if sheet.semitone_shift > 0 else ""
            key_line += f" [Original: {sheet.original_key}, Shift: {sign}{sheet.semitone_shift}]"
        out.append(key_line)

    if sheet.capo > 0:
        capo_line = f"Capo: {sheet.capo}"
        if sheet.play_key:
            capo_line += f" (Play in {sheet.play_key})"
        out.append(capo_line)

    if sheet.has_jianpu and sheet.jianpu_key_header:
        out.append(f"Jianpu: {sheet.jianpu_key_header}")

    if sheet.lines:
        out.append("")

    for line in sheet.lines:
        if line.kind == "instrumental":
            prefix = f"[{line.label}] " if line.label else ""
            bars = " | ".join(ic.chord for ic in line.chords)
            out.append(f"{prefix}| {bars} |" if bars else prefix.rstrip())
            if line.jianpu_text:
                out.append(f"♪ {line.jianpu_text}")
            continue

        if not line.chords:
            if line.jianpu_text:
                out.append(f"♪ {line.jianpu_text}")
            out.append(line.text)
            continue

        chord_buf: list[str] = []
        current_col = 0
        text = line.text
        text_len = len(text)
        for ic in sorted(line.chords, key=lambda item: item.char_index):
            if ic.char_index <= text_len:
                target_col = _text_display_width(text[: ic.char_index])
            else:
                target_col = _text_display_width(text) + (ic.char_index - text_len)
            if chord_buf:
                target_col = max(target_col, current_col + 1)
            pad = max(0, target_col - current_col)
            if pad:
                chord_buf.append(" " * pad)
                current_col += pad
            chord_buf.append(ic.chord)
            current_col += _text_display_width(ic.chord)

        out.append("".join(chord_buf))
        if line.jianpu_text:
            out.append(f"♪ {line.jianpu_text}")
        out.append(text)

    return "\n".join(out)


def _format_timestamp_mmss(seconds: float) -> str:
    clamped = max(0.0, seconds)
    mins = int(clamped // 60)
    rem = clamped - (mins * 60)
    return f"{mins:02d}:{rem:04.1f}"


def _sanitize_audio_src(audio_src: str | None) -> str | None:
    """Allow safe http(s), absolute, or relative audio URLs; reject dangerous schemes."""
    if not audio_src:
        return None
    cleaned = audio_src.strip()
    if not cleaned:
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return None

    lower = cleaned.lower()
    if lower.startswith(("http://", "https://")):
        return cleaned
    if cleaned.startswith("//"):
        return None
    if cleaned.startswith(("/", "./", "../")):
        return cleaned
    if _URI_SCHEME_RE.match(cleaned):
        return None
    first_seg = re.split(r"[/?#]", cleaned, maxsplit=1)[0]
    if ":" in first_seg:
        return None
    return cleaned


def _safe_json_for_script(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, ensure_ascii=False)
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "\\u003c!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _sheet_to_embedded_dict(sheet: AlignedChordSheet) -> dict[str, Any]:
    return {
        "title": sheet.title,
        "artist": sheet.artist,
        "original_key": sheet.original_key,
        "target_key": sheet.target_key,
        "semitone_shift": sheet.semitone_shift,
        "capo": sheet.capo,
        "play_key": sheet.play_key,
        "key_signature": (
            {
                "count": sheet.key_signature.count,
                "type": sheet.key_signature.type,
                "accidentals": list(sheet.key_signature.accidentals),
            }
            if sheet.key_signature is not None
            else None
        ),
        "capo_recommendations": [
            {
                "capo": rec.capo,
                "play_key": rec.play_key,
                "open_chord_ratio": rec.open_chord_ratio,
                "barre_count": rec.barre_count,
                "score": rec.score,
            }
            for rec in sheet.capo_recommendations
        ],
        "credits": list(sheet.credits),
        "has_lyrics": sheet.has_lyrics,
        "jianpu_key_header": sheet.jianpu_key_header,
        "has_jianpu": sheet.has_jianpu,
        "tempo_bpm": sheet.tempo_bpm,
        "time_signature": sheet.time_signature,
        "beat_offset_sec": sheet.beat_offset_sec,
        "jianpu_detail_level": sheet.jianpu_detail_level,
        "lines": [
            {
                "kind": line.kind,
                "label": line.label,
                "start_sec": line.start_sec,
                "end_sec": line.end_sec,
                "text": line.text,
                "jianpu_text": line.jianpu_text,
                "barlines": [
                    {"time_sec": b.time_sec, "bar_number": b.bar_number}
                    for b in line.barlines
                ],
                "chords": [
                    {
                        "char_index": ic.char_index,
                        "chord": ic.chord,
                        "original_chord": ic.original_chord,
                        "timestamp_sec": ic.timestamp_sec,
                    }
                    for ic in line.chords
                ],
            }
            for line in sheet.lines
        ],
    }


def _format_jianpu_token_html(token: str) -> str:
    """Format a single Jianpu token with octave dots and rhythm marks, HTML-escaped."""
    if token == "-":
        return '<span class="jp-dash">-</span>'

    match = _JIANPU_TOKEN_RE.match(token)
    if not match:
        return f'<span class="jp-tok">{html.escape(token, quote=True)}</span>'

    accidental, digit, oct_marks, rhythm = match.groups()
    hi_dots = len(oct_marks) if oct_marks and oct_marks[0] == "'" else 0
    lo_dots = len(oct_marks) if oct_marks and oct_marks[0] == "," else 0

    note_classes = ["jp-note"]
    if rhythm == "_":
        note_classes.append("jp-eighth")
    elif rhythm == "=":
        note_classes.append("jp-sixteenth")

    acc_html = (
        f'<span class="jp-acc">{html.escape(accidental, quote=True)}</span>'
        if accidental
        else ""
    )
    hi_html = f'<span class="jp-dot-hi">{"·" * hi_dots}</span>' if hi_dots else ""
    lo_html = f'<span class="jp-dot-lo">{"·" * lo_dots}</span>' if lo_dots else ""
    aug_html = '<span class="jp-aug">.</span>' if rhythm == "." else ""
    safe_tok = html.escape(token, quote=True)

    return (
        f'<span class="{" ".join(note_classes)}" title="{safe_tok}">'
        f"{hi_html}"
        f'<span class="jp-core">{acc_html}<span class="jp-num">{digit}</span>{aug_html}</span>'
        f"{lo_html}"
        "</span>"
    )


def _render_html_jianpu_row(jianpu_text: str) -> str:
    """Render an HTML-escaped Jianpu melody row with octave dots and rhythm underlines."""
    tokens = [_format_jianpu_token_html(tok) for tok in jianpu_text.split()]
    return (
        '<div class="jianpu-row">'
        '<span class="jp-clef" aria-hidden="true">♪</span>'
        f'<span class="jp-tokens">{" ".join(tokens)}</span>'
        "</div>"
    )


def _render_html_lyric_line(line: SheetLine) -> str:
    attrs = f'data-start="{line.start_sec:.3f}" data-end="{line.end_sec:.3f}"'
    text = line.text

    if line.jianpu_text:
        ordered = sorted(line.chords, key=lambda item: item.char_index)
        chord_badges: list[str] = []
        for ic in ordered:
            safe_chord = html.escape(ic.chord, quote=True)
            safe_orig = html.escape(ic.original_chord, quote=True)
            ts_label = _format_timestamp_mmss(ic.timestamp_sec)
            tip = html.escape(f"{ic.original_chord} @ {ts_label}", quote=True)
            chord_badges.append(
                f'<span class="chord-badge" data-orig="{safe_orig}" '
                f'data-ts="{ic.timestamp_sec:.3f}" title="{tip}">{safe_chord}</span>'
            )
        chords_row = (
            f'<div class="lyric-chords-row">{"".join(chord_badges)}</div>'
            if chord_badges
            else ""
        )
        jianpu_row = _render_html_jianpu_row(line.jianpu_text)
        safe_text = html.escape(text, quote=True)
        return (
            f'<div class="sheet-line lyric-line has-jianpu-line" {attrs}>'
            f"{chords_row}{jianpu_row}"
            f'<div class="lyric-text-row"><span class="lyric-text">{safe_text}</span></div>'
            "</div>"
        )

    if not line.chords:
        safe_text = html.escape(text, quote=True)
        return (
            f'<div class="sheet-line lyric-line" {attrs}>'
            f'<span class="lyric-pair"><span class="chord-slot">&nbsp;</span>'
            f'<span class="lyric-text">{safe_text}</span></span></div>'
        )

    ordered = sorted(line.chords, key=lambda item: item.char_index)
    text_len = len(text)
    segments: list[str] = []

    first_pos = min(max(ordered[0].char_index, 0), text_len)
    if first_pos > 0:
        lead = html.escape(text[:first_pos], quote=True)
        segments.append(
            '<span class="lyric-pair">'
            '<span class="chord-slot">&nbsp;</span>'
            f'<span class="lyric-text">{lead}</span></span>'
        )

    for idx, ic in enumerate(ordered):
        start_pos = min(max(ic.char_index, 0), text_len)
        if idx + 1 < len(ordered):
            end_pos = min(max(ordered[idx + 1].char_index, start_pos), text_len)
        else:
            end_pos = text_len

        seg_text = html.escape(text[start_pos:end_pos], quote=True)
        if not seg_text:
            seg_text = "&nbsp;"
        safe_chord = html.escape(ic.chord, quote=True)
        safe_orig = html.escape(ic.original_chord, quote=True)
        ts_label = _format_timestamp_mmss(ic.timestamp_sec)
        tip = html.escape(f"{ic.original_chord} @ {ts_label}", quote=True)

        segments.append(
            '<span class="lyric-pair">'
            f'<span class="chord-badge" data-orig="{safe_orig}" '
            f'data-ts="{ic.timestamp_sec:.3f}" title="{tip}">{safe_chord}</span>'
            f'<span class="lyric-text">{seg_text}</span></span>'
        )

    return f'<div class="sheet-line lyric-line" {attrs}>{"".join(segments)}</div>'


def _render_html_instrumental_line(line: SheetLine) -> str:
    attrs = f'data-start="{line.start_sec:.3f}" data-end="{line.end_sec:.3f}"'
    label_html = (
        f'<span class="section-pill">{html.escape(line.label, quote=True)}</span>'
        if line.label
        else ""
    )
    badges: list[str] = []
    for ic in line.chords:
        safe_chord = html.escape(ic.chord, quote=True)
        safe_orig = html.escape(ic.original_chord, quote=True)
        ts_label = _format_timestamp_mmss(ic.timestamp_sec)
        tip = html.escape(f"{ic.original_chord} @ {ts_label}", quote=True)
        badges.append(
            f'<span class="chord-badge inst-badge" data-orig="{safe_orig}" '
            f'data-ts="{ic.timestamp_sec:.3f}" title="{tip}">{safe_chord}</span>'
        )
    jianpu_html = _render_html_jianpu_row(line.jianpu_text) if line.jianpu_text else ""
    return (
        f'<div class="sheet-line inst-line" {attrs}>'
        f'{label_html}<div class="inst-chords">{"".join(badges)}</div>{jianpu_html}</div>'
    )


_HTML_STYLE = """\
:root {
  --burgundy: #722F37;
  --burgundy-dark: #542027;
  --burgundy-soft: #F4E8EA;
  --teal: #2F6E62;
  --parchment: #FAF7F2;
  --card: #FFFFFF;
  --ink: #231F20;
  --muted: #6E635E;
  --border: #E5DCD3;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--parchment);
  color: var(--ink);
  font-family: Georgia, "Noto Serif SC", "Songti SC", serif;
  line-height: 1.55;
}
.page {
  max-width: 880px;
  margin: 0 auto;
  padding: 28px 20px 64px;
}
.sheet-header {
  border-bottom: 2px solid var(--burgundy);
  padding-bottom: 16px;
  margin-bottom: 20px;
}
.brand {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--burgundy);
  margin-bottom: 4px;
}
h1 {
  margin: 0;
  font-size: clamp(1.6rem, 3vw, 2.2rem);
  color: var(--ink);
  line-height: 1.2;
}
.artist {
  margin: 6px 0 0;
  font-size: 1.05rem;
  color: var(--muted);
}
.meta-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}
.meta-pill {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
  background: var(--burgundy-soft);
  color: var(--burgundy-dark);
  border: 1px solid #DFC5C9;
  border-radius: 999px;
  padding: 4px 12px;
}
.meta-pill-jianpu {
  background: #EAF4F2;
  color: var(--teal);
  border-color: #B7D6D0;
  font-weight: 700;
}
.toolbar {
  position: sticky;
  top: 10px;
  z-index: 10;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 10px 14px;
  margin-bottom: 18px;
  box-shadow: 0 4px 16px rgba(35, 31, 32, 0.06);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 13px;
}
.tool-group {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.tool-label {
  color: var(--muted);
  font-weight: 600;
}
.btn {
  cursor: pointer;
  border: 1px solid var(--border);
  background: var(--parchment);
  color: var(--ink);
  border-radius: 8px;
  padding: 6px 11px;
  font-size: 13px;
  font-weight: 600;
  transition: background 0.15s, border-color 0.15s;
}
.btn:hover {
  border-color: var(--burgundy);
  background: var(--burgundy-soft);
}
.btn-primary {
  background: var(--burgundy);
  border-color: var(--burgundy);
  color: #FFFFFF;
}
.btn-primary:hover {
  background: var(--burgundy-dark);
}
select.capo-select {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--parchment);
  color: var(--ink);
  padding: 6px 10px;
  font-size: 13px;
}
.shift-readout {
  min-width: 34px;
  text-align: center;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-weight: 700;
  color: var(--burgundy);
}
.toolbar-spacer { flex: 1 1 auto; }
.audio-bar {
  flex: 1 0 100%;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  padding-top: 8px;
  border-top: 1px solid var(--border);
}
#rameau-audio {
  flex: 1 1 240px;
  height: 34px;
  max-width: 100%;
}
.now-chord-pill {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
  font-weight: 700;
  min-width: 82px;
  text-align: center;
  background: var(--burgundy);
  color: #FFFFFF;
  border-radius: 999px;
  padding: 4px 12px;
}
.autoscroll-toggle {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  color: var(--muted);
  cursor: pointer;
  user-select: none;
}
.voicing-section {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 14px 18px 16px;
  margin-bottom: 18px;
  box-shadow: 0 2px 10px rgba(35, 31, 32, 0.04);
}
.voicing-header {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 12px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
.voicing-title {
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--burgundy);
}
.voicing-meta {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
  color: var(--muted);
}
.voicing-strip {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(108px, 1fr));
  gap: 10px;
}
.voicing-strip.is-piano {
  grid-template-columns: repeat(auto-fill, minmax(192px, 1fr));
}
.voicing-card {
  background: var(--parchment);
  border: 1.5px solid var(--border);
  border-radius: 10px;
  padding: 6px;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: border-color 0.15s, box-shadow 0.15s, background 0.15s, transform 0.15s;
}
.voicing-card svg {
  display: block;
  width: 100%;
  height: auto;
  max-width: 100%;
}
.voicing-card.is-active-voicing {
  border-color: var(--burgundy);
  background: #F9EFF1;
  box-shadow: 0 0 0 2px rgba(114, 47, 55, 0.22);
  transform: translateY(-1px);
}
.voicing-card.is-hovered-voicing {
  border-color: var(--teal);
  box-shadow: 0 0 0 2px rgba(47, 110, 98, 0.24);
}
.voicing-popover {
  position: fixed;
  z-index: 40;
  pointer-events: none;
  opacity: 0;
  transform: translateY(4px);
  transition: opacity 0.12s ease, transform 0.12s ease;
  background: #FFFFFF;
  border: 1.5px solid var(--burgundy);
  border-radius: 10px;
  padding: 6px;
  box-shadow: 0 10px 26px rgba(35, 31, 32, 0.18);
}
.voicing-popover.is-visible {
  opacity: 1;
  transform: translateY(0);
}
.voicing-popover svg {
  display: block;
}
.credits {
  margin: 0 0 18px;
  padding: 10px 14px;
  border-left: 3px solid var(--border);
  color: var(--muted);
  font-size: 0.9rem;
}
.sheet-body {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 24px 26px;
  box-shadow: 0 2px 10px rgba(35, 31, 32, 0.04);
}
.sheet-line {
  margin-bottom: 18px;
  border-radius: 8px;
  transition: background 0.16s, box-shadow 0.16s;
}
.sheet-line:last-child {
  margin-bottom: 0;
}
.has-audio .sheet-line {
  cursor: pointer;
  padding: 4px 8px;
  margin-left: -8px;
  margin-right: -8px;
}
.has-audio .sheet-line:hover {
  background: #FBF5F6;
}
.sheet-line.is-active-line {
  background: #F9EFF1;
  box-shadow: inset 3px 0 0 var(--burgundy);
}
.lyric-line {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  row-gap: 6px;
}
.lyric-pair {
  display: inline-flex;
  flex-direction: column;
  align-items: flex-start;
  margin-right: 1px;
}
.chord-slot {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.86rem;
  line-height: 1.3;
  user-select: none;
}
.chord-badge {
  position: relative;
  display: inline-block;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.86rem;
  font-weight: 700;
  color: var(--burgundy);
  background: var(--burgundy-soft);
  border-radius: 5px;
  padding: 1px 6px;
  margin: 0 4px 3px 0;
  line-height: 1.3;
  cursor: help;
  transition: background 0.15s, color 0.15s, transform 0.15s;
}
.has-audio .chord-badge {
  cursor: pointer;
}
.chord-badge.is-active-chord {
  background: var(--burgundy);
  color: #FFFFFF;
  box-shadow: 0 2px 6px rgba(114, 47, 55, 0.35);
  transform: translateY(-1px);
}
.lyric-text {
  font-size: 1.08rem;
  white-space: pre-wrap;
  color: var(--ink);
}
.lyric-line.has-jianpu-line {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  row-gap: 4px;
}
.lyric-chords-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.lyric-text-row {
  width: 100%;
}
.jianpu-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  width: 100%;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.94rem;
  color: var(--teal);
  line-height: 1.25;
  padding: 2px 0;
}
.jp-clef {
  font-weight: 700;
  color: var(--teal);
  user-select: none;
}
.jp-tokens {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 7px;
}
.jp-note {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  position: relative;
  line-height: 1.05;
  font-weight: 700;
  padding: 0 1px;
}
.jp-core {
  display: inline-flex;
  align-items: baseline;
}
.jp-acc {
  font-size: 0.72em;
  margin-right: 0.5px;
}
.jp-dot-hi, .jp-dot-lo {
  font-size: 0.78em;
  line-height: 0.55;
  letter-spacing: -0.05em;
  color: var(--teal);
}
.jp-eighth .jp-core {
  border-bottom: 1.5px solid var(--teal);
  padding-bottom: 1px;
}
.jp-sixteenth .jp-core {
  border-bottom: 3px double var(--teal);
  padding-bottom: 1px;
}
.jp-dash {
  color: var(--muted);
  font-weight: 600;
}
.hide-jianpu .jianpu-row {
  display: none;
}
.inst-line {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 10px 12px;
  background: var(--parchment);
  border-radius: 10px;
  border: 1px dashed #DAC9CC;
}
.has-audio .inst-line {
  margin-left: 0;
  margin-right: 0;
  padding: 10px 12px;
}
.section-pill {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #FFFFFF;
  background: var(--burgundy);
  border-radius: 999px;
  padding: 3px 10px;
}
.inst-chords {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.inst-badge {
  margin: 0;
  padding: 3px 9px;
}
@media (hover: none) {
  .voicing-popover { display: none !important; }
}
@media (max-width: 600px) {
  .page { padding: 16px 12px 48px; }
  .sheet-body { padding: 16px; }
  .toolbar { position: static; }
  .voicing-strip { grid-template-columns: repeat(auto-fill, minmax(96px, 1fr)); }
}
@media print {
  body { background: #FFFFFF; }
  .toolbar, .audio-bar, .voicing-popover { display: none !important; }
  .page { max-width: none; padding: 0; }
  .voicing-section {
    box-shadow: none;
    border: 1px solid var(--border);
    padding: 10px 12px;
    margin-bottom: 14px;
    break-inside: avoid;
  }
  .voicing-card {
    background: #FFFFFF;
    box-shadow: none !important;
    transform: none !important;
    break-inside: avoid;
  }
  .sheet-body {
    border: none;
    box-shadow: none;
    padding: 0;
  }
  .sheet-line.is-active-line {
    background: none;
    box-shadow: none;
  }
  .chord-badge, .chord-badge.is-active-chord {
    background: none;
    color: var(--burgundy);
    box-shadow: none;
    transform: none;
    padding: 0 4px 0 0;
  }
}
"""

_HTML_SCRIPT = r"""(function () {
  const dataEl = document.getElementById("rameau-sheet-data");
  if (!dataEl) return;
  const sheet = JSON.parse(dataEl.textContent || "{}");

  const SHARP = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"];
  const FLAT  = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"];
  const MAJ_KEYS = [
    "C Major","Db Major","D Major","Eb Major","E Major","F Major",
    "F# Major","G Major","Ab Major","A Major","Bb Major","B Major"
  ];
  const MIN_KEYS = [
    "C Minor","C# Minor","D Minor","Eb Minor","E Minor","F Minor",
    "F# Minor","G Minor","G# Minor","A Minor","Bb Minor","B Minor"
  ];
  const NOTE_PC = {
    C:0,"B#":0,"C#":1,Db:1,D:2,"D#":3,Eb:3,E:4,Fb:4,F:5,"E#":5,
    "F#":6,Gb:6,G:7,"G#":8,Ab:8,A:9,"A#":10,Bb:10,B:11,Cb:11
  };
  const SHARP_ORD = ["F#","C#","G#","D#","A#","E#","B#"];
  const FLAT_ORD  = ["Bb","Eb","Ab","Db","Gb","Cb","Fb"];
  const KEY_FIFTHS = {
    "C:major":0,"G:major":1,"D:major":2,"A:major":3,"E:major":4,
    "B:major":5,"F#:major":6,"C#:major":7,"F:major":-1,"Bb:major":-2,
    "Eb:major":-3,"Ab:major":-4,"Db:major":-5,"Gb:major":-6,"Cb:major":-7,
    "A:minor":0,"E:minor":1,"B:minor":2,"F#:minor":3,"C#:minor":4,
    "G#:minor":5,"D#:minor":6,"A#:minor":7,"D:minor":-1,"G:minor":-2,
    "C:minor":-3,"F:minor":-4,"Bb:minor":-5,"Eb:minor":-6,"Ab:minor":-7
  };

  function mod12(n) { return ((n % 12) + 12) % 12; }

  function escXml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function parseKey(key) {
    if (!key) return null;
    const m = key.trim().match(/^([A-Ga-g])([#b]?)\s*(major|maj|minor|min|M|m)?$/i);
    if (!m) return null;
    const tonic = m[1].toUpperCase() + (m[2] || "");
    if (!(tonic in NOTE_PC)) return null;
    const raw = m[3] || "";
    const mode = (raw === "m" || /^min/i.test(raw)) ? "minor" : "major";
    return { tonic, pc: NOTE_PC[tonic], mode };
  }

  function transposeKey(key, semitones) {
    const p = parseKey(key);
    if (!p) return key || null;
    const idx = mod12(p.pc + semitones);
    return p.mode === "minor" ? MIN_KEYS[idx] : MAJ_KEYS[idx];
  }

  function getKeySig(key) {
    const p = parseKey(key);
    if (!p) return null;
    let f = KEY_FIFTHS[p.tonic + ":" + p.mode];
    if (f === undefined) {
      const canon = p.mode === "minor" ? MIN_KEYS[p.pc] : MAJ_KEYS[p.pc];
      const cp = parseKey(canon);
      f = KEY_FIFTHS[cp.tonic + ":" + cp.mode] || 0;
    }
    if (f > 0) return { count: f, type: "sharp", accidentals: SHARP_ORD.slice(0, f) };
    if (f < 0) return { count: -f, type: "flat", accidentals: FLAT_ORD.slice(0, -f) };
    return { count: 0, type: "none", accidentals: [] };
  }

  function prefersFlats(key) {
    const sig = getKeySig(key);
    return !!(sig && sig.type === "flat");
  }

  function jianpuKeyHeader(key) {
    const p = parseKey(key);
    if (!p) return "1=C";
    if (p.mode === "minor") {
      const relPc = mod12(p.pc + 3);
      const relRoot = MAJ_KEYS[relPc].split(" ")[0];
      return "1=" + relRoot + " (" + MIN_KEYS[p.pc] + ")";
    }
    return "1=" + MAJ_KEYS[p.pc].split(" ")[0];
  }

  function transposeChord(chord, semitones, useFlats) {
    if (!chord || chord === "N" || semitones === 0) return chord;
    const parts = chord.split("/");
    const main = parts[0];
    const bass = parts.length > 1 ? parts[1] : null;
    const m = main.match(/^([A-Ga-g])([#b]?)(.*)$/);
    if (!m) return chord;
    const root = m[1].toUpperCase() + (m[2] || "");
    if (!(root in NOTE_PC)) return chord;
    const names = useFlats ? FLAT : SHARP;
    const newRoot = names[mod12(NOTE_PC[root] + semitones)];
    if (bass && (bass in NOTE_PC)) {
      const newBass = names[mod12(NOTE_PC[bass] + semitones)];
      return newRoot + m[3] + "/" + newBass;
    }
    return newRoot + m[3];
  }

  // --- Self-contained Tri-Instrument Voicing Engine & SVG Renderers ---
  const G_OPEN_MIDI = [40, 45, 50, 55, 59, 64];
  const U_OPEN_MIDI = [67, 60, 64, 69];
  const INTERVALS = {
    "":[0,4,7], m:[0,3,7], "7":[0,4,7,10], maj7:[0,4,7,11], m7:[0,3,7,10],
    "m(maj7)":[0,3,7,11], dim:[0,3,6], dim7:[0,3,6,9], m7b5:[0,3,6,10],
    aug:[0,4,8], aug7:[0,4,8,10], sus2:[0,2,7], sus4:[0,5,7],
    "6":[0,4,7,9], m6:[0,3,7,9], "9":[0,4,7,10,2], maj9:[0,4,7,11,2],
    m9:[0,3,7,10,2], add9:[0,4,7,2], "5":[0,7]
  };
  const G_OPEN = {
    "0:":[[null,3,2,0,1,0],[null,3,2,null,1,null]],
    "0:maj7":[[null,3,2,0,0,0],[null,3,2,null,null,null]],
    "0:7":[[null,3,2,3,1,0],[null,3,2,4,1,null]],
    "0:add9":[[null,3,2,0,3,0],[null,2,1,null,3,null]],
    "0:6":[[null,3,2,2,1,0],[null,3,2,4,1,null]],
    "9:":[[null,0,2,2,2,0],[null,null,1,2,3,null]],
    "9:m":[[null,0,2,2,1,0],[null,null,2,3,1,null]],
    "9:7":[[null,0,2,0,2,0],[null,null,2,null,3,null]],
    "9:m7":[[null,0,2,0,1,0],[null,null,2,null,1,null]],
    "9:maj7":[[null,0,2,1,2,0],[null,null,2,1,3,null]],
    "9:sus2":[[null,0,2,2,0,0],[null,null,2,3,null,null]],
    "9:sus4":[[null,0,2,2,3,0],[null,null,1,2,3,null]],
    "9:6":[[null,0,2,2,2,2],[null,null,1,1,1,1],[2,2,5]],
    "7:":[[3,2,0,0,0,3],[2,1,null,null,null,3]],
    "7:7":[[3,2,0,0,0,1],[3,2,null,null,null,1]],
    "7:maj7":[[3,2,0,0,0,2],[3,1,null,null,null,2]],
    "7:6":[[3,2,0,0,0,0],[2,1,null,null,null,null]],
    "7:sus4":[[3,null,0,0,1,3],[2,null,null,null,1,3]],
    "4:":[[0,2,2,1,0,0],[null,2,3,1,null,null]],
    "4:m":[[0,2,2,0,0,0],[null,2,3,null,null,null]],
    "4:7":[[0,2,0,1,0,0],[null,2,null,1,null,null]],
    "4:m7":[[0,2,0,0,0,0],[null,2,null,null,null,null]],
    "4:maj7":[[0,2,1,1,0,0],[null,3,1,2,null,null]],
    "4:sus4":[[0,2,2,2,0,0],[null,1,2,3,null,null]],
    "4:6":[[0,2,2,1,2,0],[null,2,3,1,4,null]],
    "2:":[[null,null,0,2,3,2],[null,null,null,1,3,2]],
    "2:m":[[null,null,0,2,3,1],[null,null,null,2,3,1]],
    "2:7":[[null,null,0,2,1,2],[null,null,null,2,1,3]],
    "2:m7":[[null,null,0,2,1,1],[null,null,null,2,1,1],[1,4,5]],
    "2:maj7":[[null,null,0,2,2,2],[null,null,null,1,1,1],[2,3,5]],
    "2:sus2":[[null,null,0,2,3,0],[null,null,null,1,3,null]],
    "2:sus4":[[null,null,0,2,3,3],[null,null,null,1,2,3]],
    "2:6":[[null,null,0,2,0,2],[null,null,null,1,null,2]],
    "2:m6":[[null,null,0,2,0,1],[null,null,null,2,null,1]],
    "5:maj7":[[null,null,3,2,1,0],[null,null,3,2,1,null]],
    "11:7":[[null,2,1,2,0,2],[null,2,1,3,null,4]],
    "0:/7":[[3,3,2,0,1,0],[3,4,2,null,1,null]],
    "0:/4":[[0,3,2,0,1,0],[null,3,2,null,1,null]],
    "7:/11":[[null,2,0,0,0,3],[null,1,null,null,null,3]],
    "7:/6":[[2,null,0,0,0,3],[1,null,null,null,null,3]],
    "2:/6":[[2,null,0,2,3,2],[1,null,null,2,4,3]],
    "5:/0":[[null,3,3,2,1,1],[null,3,4,2,1,1],[1,4,5]],
    "9:m/7":[[3,null,2,2,1,0],[3,null,2,4,1,null]],
    "4:m/11":[[null,2,2,0,0,0],[null,2,3,null,null,null]],
    "7:7/11":[[null,2,0,0,0,1],[null,2,null,null,null,1]]
  };
  const G_E = {
    "":[[0,2,2,1,0,0],[1,3,4,2,1,1],[0,0,5]],
    m:[[0,2,2,0,0,0],[1,3,4,1,1,1],[0,0,5]],
    "7":[[0,2,0,1,0,0],[1,3,1,2,1,1],[0,0,5]],
    maj7:[[0,null,1,1,0,null],[1,null,3,4,2,null]],
    m7:[[0,2,0,0,0,0],[1,3,1,1,1,1],[0,0,5]],
    "m(maj7)":[[0,null,1,0,0,null],[1,null,4,2,3,null]],
    "6":[[0,2,null,1,2,null],[1,3,null,2,4,null]],
    m6:[[0,2,null,0,2,null],[1,3,null,2,4,null]],
    sus2:[[0,2,2,null,0,2],[1,2,3,null,1,4]],
    sus4:[[0,2,2,2,0,0],[1,2,3,4,1,1],[0,0,5]],
    dim:[[0,1,2,0,null,null],[1,2,4,1,null,null],[0,0,3]],
    dim7:[[0,1,null,0,2,null],[1,3,null,2,4,null]],
    m7b5:[[0,1,0,0,null,null],[1,2,1,1,null,null],[0,0,3]],
    aug:[[0,null,2,1,1,null],[1,null,4,2,3,null]],
    aug7:[[0,null,0,1,1,null],[1,null,2,3,4,null]],
    add9:[[0,null,2,1,0,2],[1,null,3,2,1,4]],
    "9":[[0,2,0,1,0,2],[1,3,1,2,1,4],[0,0,4]],
    maj9:[[0,null,1,1,0,2],[1,null,2,3,1,4]],
    m9:[[0,2,0,0,0,2],[1,3,1,1,1,4],[0,0,4]],
    "5":[[0,2,2,null,null,null],[1,3,4,null,null,null]]
  };
  const G_A = {
    "":[[null,0,2,2,2,0],[null,1,2,3,4,1],[0,1,5]],
    m:[[null,0,2,2,1,0],[null,1,3,4,2,1],[0,1,5]],
    "7":[[null,0,2,0,2,0],[null,1,3,1,4,1],[0,1,5]],
    maj7:[[null,0,2,1,2,0],[null,1,3,2,4,1],[0,1,5]],
    m7:[[null,0,2,0,1,0],[null,1,3,1,2,1],[0,1,5]],
    "m(maj7)":[[null,0,2,1,1,0],[null,1,4,2,3,1],[0,1,5]],
    "6":[[null,0,2,2,2,2],[null,1,3,3,3,3],[2,2,5]],
    m6:[[null,0,2,null,1,2],[null,1,3,null,2,4]],
    sus2:[[null,0,2,2,0,0],[null,1,3,4,1,1],[0,1,5]],
    sus4:[[null,0,2,2,3,0],[null,1,2,3,4,1],[0,1,5]],
    dim:[[null,0,1,2,1,null],[null,1,2,4,3,null]],
    dim7:[[null,0,1,null,1,2],[null,1,2,null,3,4]],
    m7b5:[[null,0,1,0,1,null],[null,1,3,2,4,null]],
    aug:[[null,0,3,2,2,null],[null,1,4,2,3,null]],
    aug7:[[null,0,null,0,2,1],[null,1,null,1,3,2]],
    add9:[[null,0,-1,null,0,0],[null,2,1,null,3,4]],
    "9":[[null,0,-1,0,0,0],[null,2,1,3,3,3],[0,3,5]],
    maj9:[[null,0,-1,1,0,null],[null,2,1,4,3,null]],
    "5":[[null,0,2,2,null,null],[null,1,3,4,null,null]]
  };
  const U_OPEN = {
    "0:":[[0,0,0,3],[null,null,null,3]],
    "0:maj7":[[0,0,0,2],[null,null,null,2]],
    "0:7":[[0,0,0,1],[null,null,null,1]],
    "0:6":[[0,0,0,0],[null,null,null,null]],
    "9:m":[[2,0,0,0],[2,null,null,null]],
    "9:m7":[[0,0,0,0],[null,null,null,null]],
    "9:":[[2,1,0,0],[2,1,null,null]],
    "9:7":[[0,1,0,0],[null,1,null,null]],
    "9:maj7":[[1,1,0,0],[1,2,null,null]],
    "9:sus4":[[2,2,0,0],[1,2,null,null]],
    "5:":[[2,0,1,0],[2,null,1,null]],
    "5:maj7":[[2,4,1,3],[2,4,1,3]],
    "5:m":[[1,0,1,3],[1,null,2,4]],
    "7:":[[0,2,3,2],[null,1,3,2]],
    "7:7":[[0,2,1,2],[null,2,1,3]],
    "7:m":[[0,2,3,1],[null,2,3,1]],
    "7:6":[[0,2,0,2],[null,1,null,2]],
    "7:maj7":[[0,2,2,2],[null,1,1,1],[2,1,3]],
    "7:sus4":[[0,2,3,3],[null,1,2,3]],
    "2:":[[2,2,2,0],[1,2,3,null]],
    "2:m":[[2,2,1,0],[2,3,1,null]],
    "2:m7":[[2,2,1,3],[2,3,1,4]],
    "2:7":[[2,2,2,3],[1,1,1,2],[2,0,2]],
    "2:6":[[2,2,2,2],[1,1,1,1],[2,0,3]],
    "4:m":[[0,4,3,2],[null,3,2,1]],
    "4:m7":[[0,2,0,2],[null,1,null,2]],
    "4:7":[[1,2,0,2],[1,2,null,3]],
    "10:":[[3,2,1,1],[3,2,1,1],[1,2,3]],
    "3:":[[0,3,3,1],[null,2,3,1]],
    "11:7":[[2,3,2,2],[1,2,1,1],[2,0,3]]
  };
  const U_MOV = {
    "":[
      [9,[2,1,0,0],[3,2,1,1],[0,2,3]],
      [5,[2,0,1,0],[3,1,2,1],[0,1,3]],
      [0,[0,0,0,3],[1,1,1,4],[0,0,2]]
    ],
    m:[[9,[2,0,0,0],[3,1,1,1],[0,1,3]],[5,[1,0,1,3],[2,1,3,4]]],
    "7":[
      [9,[0,1,0,0],[1,2,1,1],[0,0,3]],
      [0,[0,0,0,1],[1,1,1,2],[0,0,2]],
      [5,[2,3,1,0],[3,4,2,1]]
    ],
    maj7:[[9,[1,1,0,0],[2,3,1,1],[0,2,3]],[0,[0,0,0,2],[1,1,1,3],[0,0,2]]],
    m7:[[9,[0,0,0,0],[1,1,1,1],[0,0,3]],[5,[1,3,1,3],[1,3,1,4],[1,0,2]]],
    "m(maj7)":[[9,[1,0,0,0],[2,1,1,1],[0,1,3]]],
    "6":[[0,[0,0,0,0],[1,1,1,1],[0,0,3]],[9,[2,1,2,0],[3,2,4,1]]],
    m6:[[5,[1,2,1,3],[1,2,1,4],[1,0,2]],[9,[2,0,2,0],[3,1,4,1]]],
    sus2:[[5,[0,0,1,3],[1,1,2,4],[0,0,1]],[0,[0,2,3,3],[1,2,3,4]]],
    sus4:[[9,[2,2,0,0],[2,3,1,1],[0,2,3]],[5,[3,0,1,1],[4,1,2,3]]],
    dim:[[9,[2,0,-1,0],[4,2,1,3]],[5,[1,-1,1,2],[2,1,3,4]]],
    m7b5:[[9,[0,0,-1,0],[2,3,1,4]],[5,[1,3,1,2],[1,4,1,2],[1,0,2]]],
    aug7:[[9,[0,1,1,0],[1,2,3,1],[0,0,3]]],
    add9:[[5,[0,0,1,0],[1,1,2,1],[0,0,3]],[9,[2,1,0,2],[2,1,1,3]]],
    "9":[[5,[0,3,1,0],[1,4,2,1],[0,0,3]],[0,[3,2,0,3],[3,2,1,4]]],
    maj9:[[5,[0,4,1,0],[1,4,2,1],[0,0,3]],[0,[0,0,0,2],[1,1,1,3],[0,0,2]]],
    m9:[[5,[0,3,1,-1],[2,4,3,1]],[9,[0,0,0,0],[1,1,1,1],[0,0,3]]],
    "5":[[0,[0,0,3,3],[1,1,3,4],[0,0,1]],[9,[2,4,0,0],[2,4,1,1],[0,2,3]]]
  };
  const U_AUG = [
    [[1,0,0,3],[1,null,null,4]],
    [[2,1,1,0],[3,1,2,null]],
    [[3,2,2,1],[4,2,3,1]],
    [[0,3,3,2],[null,2,3,1]]
  ];

  function fallbackQuality(q) {
    if (q in INTERVALS) return q;
    const ql = q.toLowerCase();
    if (/7sus|9sus/.test(ql) || ql === "sus") return "sus4";
    if (ql.indexOf("sus2") >= 0) return "sus2";
    if (ql.indexOf("sus4") >= 0) return "sus4";
    if (ql.indexOf("m7b5") >= 0 || ql.indexOf("hdim") >= 0) return "m7b5";
    if (ql.indexOf("dim7") >= 0) return "dim7";
    if (ql.indexOf("dim") >= 0) return "dim";
    if (ql.indexOf("aug7") >= 0) return "aug7";
    if (ql.indexOf("aug") >= 0) return "aug";
    if (ql.indexOf("add9") >= 0) return "add9";
    if (ql.startsWith("m") && !ql.startsWith("maj")) {
      if (ql.indexOf("maj7") >= 0) return "m(maj7)";
      if (ql.indexOf("9") >= 0) return "m9";
      if (/7|11|13/.test(ql)) return "m7";
      if (ql.indexOf("6") >= 0) return "m6";
      return "m";
    }
    if (ql.indexOf("maj9") >= 0) return "maj9";
    if (/maj(7|11|13)/.test(ql)) return "maj7";
    if (/9|11|13/.test(ql)) return "9";
    if (ql.indexOf("7") >= 0) return "7";
    if (ql.indexOf("6") >= 0) return "6";
    if (ql === "5") return "5";
    return "";
  }

  function parseChordInfo(chord) {
    if (!chord || chord === "N") return null;
    const parts = chord.split("/");
    const m = parts[0].trim().match(/^([A-Ga-g])([#b]?)(.*)$/);
    if (!m) return null;
    const root = m[1].toUpperCase() + (m[2] || "");
    if (!(root in NOTE_PC)) return null;
    const q = m[3] || "";
    const bass = parts.length > 1 && (parts[1] in NOTE_PC) ? parts[1] : null;
    const ql = q.toLowerCase();
    const isMin = (ql.startsWith("m") && !ql.startsWith("maj")) ||
      ql.indexOf("dim") >= 0 || ql.indexOf("b5") >= 0;
    let flats = false;
    if (root.indexOf("b") >= 0 || (bass && bass.indexOf("b") >= 0)) flats = true;
    else if (root.indexOf("#") >= 0 || (bass && bass.indexOf("#") >= 0)) flats = false;
    else if (root === "F") flats = true;
    else if (root === "C" && (isMin || q === "7" || q === "9")) flats = true;
    else if ((root === "G" || root === "D") && isMin) flats = true;
    return {
      display: chord, root, rootPc: NOTE_PC[root], quality: q,
      bassPc: bass ? NOTE_PC[bass] : null, flats
    };
  }

  function baseFret(frets) {
    const pos = frets.filter(function (f) { return f !== null && f > 0; });
    if (!pos.length) return 1;
    const mx = Math.max.apply(null, pos);
    return mx <= 4 ? 1 : Math.min.apply(null, pos);
  }

  function instTmpl(tpl, rf) {
    const abs = [];
    for (let i = 0; i < tpl[0].length; i += 1) {
      const o = tpl[0][i];
      if (o === null) abs.push(null);
      else {
        if (rf + o < 0) return null;
        abs.push(rf + o);
      }
    }
    let br = null;
    if (tpl[2]) {
      const bf = rf + tpl[2][0];
      if (bf > 0) br = [bf, tpl[2][1], tpl[2][2]];
    }
    const fgs = tpl[1].map(function (fg, idx) {
      return (abs[idx] === null || abs[idx] === 0) ? null : fg;
    });
    return { frets: abs, fingers: fgs, barre: br };
  }

  function solveGuitar(chord) {
    const p = parseChordInfo(chord);
    if (!p) return null;
    if (p.bassPc !== null && p.bassPc !== p.rootPc) {
      const s = G_OPEN[p.rootPc + ":" + p.quality + "/" + p.bassPc];
      if (s) {
        return {
          instrument: "guitar", chord: p.display, rootPc: p.rootPc,
          frets: s[0], fingers: s[1], barre: s[2] || null, baseFret: baseFret(s[0])
        };
      }
    }
    const ob = G_OPEN[p.rootPc + ":" + p.quality];
    if (ob) {
      return {
        instrument: "guitar", chord: p.display, rootPc: p.rootPc,
        frets: ob[0], fingers: ob[1], barre: ob[2] || null, baseFret: baseFret(ob[0])
      };
    }
    const q = fallbackQuality(p.quality);
    const ef = mod12(p.rootPc - 4) || 12;
    const af = mod12(p.rootPc - 9) || 12;
    const cands = [];
    if (G_E[q]) { const r = instTmpl(G_E[q], ef); if (r) cands.push([ef, r]); }
    if (G_A[q]) { const r = instTmpl(G_A[q], af); if (r) cands.push([af, r]); }
    if (!cands.length) return null;
    cands.sort(function (a, b) { return a[0] - b[0]; });
    const best = cands[0][1];
    return {
      instrument: "guitar", chord: p.display, rootPc: p.rootPc,
      frets: best.frets, fingers: best.fingers, barre: best.barre,
      baseFret: baseFret(best.frets)
    };
  }

  function solveUkulele(chord) {
    const p = parseChordInfo(chord);
    if (!p) return null;
    const ob = U_OPEN[p.rootPc + ":" + p.quality];
    if (ob) {
      return {
        instrument: "ukulele", chord: p.display, rootPc: p.rootPc,
        frets: ob[0], fingers: ob[1], barre: ob[2] || null, baseFret: baseFret(ob[0])
      };
    }
    const q = fallbackQuality(p.quality);
    if (q === "dim7") {
      const r = ((p.rootPc - 1) % 3 + 3) % 3;
      const fr = [r, r + 1, r, r + 1];
      const fg = r === 0 ? [null, 1, null, 2] : [1, 3, 2, 4];
      return {
        instrument: "ukulele", chord: p.display, rootPc: p.rootPc,
        frets: fr, fingers: fg, barre: null, baseFret: baseFret(fr)
      };
    }
    if (q === "aug") {
      const a = U_AUG[p.rootPc % 4];
      return {
        instrument: "ukulele", chord: p.display, rootPc: p.rootPc,
        frets: a[0], fingers: a[1], barre: null, baseFret: baseFret(a[0])
      };
    }
    const fams = U_MOV[q];
    if (!fams) return null;
    let best = null;
    let bestRank = [99, 99];
    fams.forEach(function (fam) {
      const sh = mod12(p.rootPc - fam[0]);
      const shifts = sh === 0 ? [0, 12] : [sh];
      shifts.forEach(function (cs) {
        const r = instTmpl([fam[1], fam[2], fam[3] || null], cs);
        if (!r) return;
        const pos = r.frets.filter(function (f) { return f !== null && f > 0; });
        const mx = pos.length ? Math.max.apply(null, pos) : 0;
        const mn = pos.length ? Math.min.apply(null, pos) : 0;
        if (mx < bestRank[0] || (mx === bestRank[0] && mn < bestRank[1])) {
          bestRank = [mx, mn];
          best = r;
        }
      });
    });
    if (!best) return null;
    return {
      instrument: "ukulele", chord: p.display, rootPc: p.rootPc,
      frets: best.frets, fingers: best.fingers, barre: best.barre,
      baseFret: baseFret(best.frets)
    };
  }

  function solvePiano(chord, prevMidi) {
    const p = parseChordInfo(chord);
    if (!p) return null;
    const ivs = INTERVALS[fallbackQuality(p.quality)] || [0, 4, 7];
    const pcs = [];
    ivs.forEach(function (iv) {
      const pc = mod12(p.rootPc + iv);
      if (pcs.indexOf(pc) < 0) pcs.push(pc);
    });
    const cands = [];
    const seen = {};
    function addCand(arr) {
      const s = Array.from(new Set(arr)).sort(function (a, b) { return a - b; });
      const k = s.join(",");
      if (!seen[k]) { seen[k] = true; cands.push(s); }
    }
    if (p.bassPc !== null && p.bassPc !== p.rootPc) {
      let up = pcs.filter(function (pc) { return pc !== p.bassPc; });
      if (!up.length) up = pcs;
      const wins = [[60, 83], [48, 71]];
      for (let w = 0; w < wins.length; w += 1) {
        const lo = wins[w][0], hi = wins[w][1];
        const bm = lo + p.bassPc;
        for (let st = bm + 1; st <= hi; st += 1) {
          if (up.indexOf(st % 12) < 0) continue;
          const v = [bm];
          up.forEach(function (pc) { v.push(st + mod12(pc - st)); });
          if (Math.max.apply(null, v) <= hi) addCand(v);
        }
        if (cands.length) break;
      }
    } else {
      for (let st = 60; st <= 83; st += 1) {
        if (pcs.indexOf(st % 12) < 0) continue;
        const v = pcs.map(function (pc) { return st + mod12(pc - st); });
        if (Math.max.apply(null, v) <= 83) addCand(v);
      }
    }
    if (!cands.length) return null;
    function mean(a) { return a.reduce(function (x, y) { return x + y; }, 0) / a.length; }
    function vlCost(cand, prev) {
      let dc = 0, dp = 0;
      cand.forEach(function (n) {
        dc += Math.min.apply(null, prev.map(function (pm) { return Math.abs(n - pm); }));
      });
      prev.forEach(function (pm) {
        dp += Math.min.apply(null, cand.map(function (n) { return Math.abs(pm - n); }));
      });
      return 0.5 * (dc / cand.length + dp / prev.length) + 0.25 * Math.abs(mean(cand) - mean(prev));
    }
    cands.sort(function (a, b) {
      if (prevMidi && prevMidi.length) {
        const ca = vlCost(a, prevMidi), cb = vlCost(b, prevMidi);
        if (Math.abs(ca - cb) > 1e-6) return ca - cb;
      }
      const da = Math.abs(mean(a) - 67), db = Math.abs(mean(b) - 67);
      if (Math.abs(da - db) > 1e-6) return da - db;
      const ra = a[0] % 12 === p.rootPc ? 0 : 1;
      const rb = b[0] % 12 === p.rootPc ? 0 : 1;
      return ra !== rb ? ra - rb : a[0] - b[0];
    });
    const chosen = cands[0];
    const names = p.flats ? FLAT : SHARP;
    const rootMidi = chosen.find(function (m) { return m % 12 === p.rootPc; }) || chosen[0];
    return {
      instrument: "piano", chord: p.display, rootPc: p.rootPc, midi: chosen,
      names: chosen.map(function (m) { return names[m % 12]; }), rootMidi
    };
  }

  function renderFretboardSvg(v) {
    const isG = v.instrument === "guitar";
    const nStr = isG ? 6 : 4;
    const openM = isG ? G_OPEN_MIDI : U_OPEN_MIDI;
    const W = isG ? 148 : 124;
    const x0 = isG ? 28 : 32;
    const dx = isG ? 18 : 20;
    const y0 = 46, dy = 26;
    const pos = v.frets.filter(function (f) { return f !== null && f > 0; });
    const maxRel = pos.length
      ? Math.max.apply(null, pos.map(function (f) { return f - v.baseFret + 1; })) : 4;
    const nFr = Math.max(4, Math.min(5, maxRel));
    const H = y0 + nFr * dy + 22;
    const xEnd = x0 + (nStr - 1) * dx;
    const yEnd = y0 + nFr * dy;
    const title = escXml(v.chord);
    const p = [
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H +
        '" width="' + W + '" height="' + H + '">',
      '<rect width="' + W + '" height="' + H + '" rx="8" fill="#FFFFFF"/>',
      '<text x="' + (W / 2).toFixed(1) + '" y="21" text-anchor="middle" ' +
        'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif" ' +
        'font-size="14" font-weight="700" fill="#231F20">' + title + "</text>"
    ];
    for (let f = 0; f <= nFr; f += 1) {
      const y = y0 + f * dy;
      if (f === 0 && v.baseFret === 1) {
        p.push('<line x1="' + (x0 - 1) + '" y1="' + y + '" x2="' + (xEnd + 1) +
          '" y2="' + y + '" stroke="#231F20" stroke-width="4.2" stroke-linecap="square"/>');
      } else {
        p.push('<line x1="' + x0 + '" y1="' + y + '" x2="' + xEnd +
          '" y2="' + y + '" stroke="#C9BEB4" stroke-width="1.3"/>');
      }
    }
    if (v.baseFret > 1) {
      p.push('<text x="' + (x0 - 6) + '" y="' + (y0 + dy * 0.65).toFixed(1) +
        '" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" ' +
        'font-size="10.5" font-weight="700" fill="#6E635E">' + v.baseFret + "fr</text>");
    }
    for (let s = 0; s < nStr; s += 1) {
      const x = x0 + s * dx;
      const sw = isG ? (1.6 - s * 0.12).toFixed(2) : "1.30";
      p.push('<line x1="' + x + '" y1="' + y0 + '" x2="' + x + '" y2="' + yEnd +
        '" stroke="#8C7F78" stroke-width="' + sw + '"/>');
    }
    if (v.barre) {
      const rb = v.barre[0] - v.baseFret + 1;
      if (rb >= 1 && rb <= nFr) {
        const bx1 = x0 + v.barre[1] * dx - 6;
        const bx2 = x0 + v.barre[2] * dx + 6;
        const by = y0 + (rb - 0.5) * dy - 6.5;
        p.push('<rect x="' + bx1 + '" y="' + by.toFixed(1) + '" width="' + (bx2 - bx1) +
          '" height="13" rx="6.5" fill="#722F37" opacity="0.92"/>');
      }
    }
    const my = y0 - 11;
    for (let s = 0; s < nStr; s += 1) {
      const x = x0 + s * dx;
      const fr = v.frets[s];
      const fg = v.fingers[s];
      if (fr === null) {
        p.push('<path d="M' + (x - 3.5).toFixed(1) + " " + (my - 3.5).toFixed(1) +
          " L" + (x + 3.5).toFixed(1) + " " + (my + 3.5).toFixed(1) +
          " M" + (x + 3.5).toFixed(1) + " " + (my - 3.5).toFixed(1) +
          " L" + (x - 3.5).toFixed(1) + " " + (my + 3.5).toFixed(1) +
          '" stroke="#6E635E" stroke-width="1.5" stroke-linecap="round"/>');
      } else {
        const isRoot = mod12(openM[s] + fr) === v.rootPc;
        if (fr === 0) {
          p.push('<circle cx="' + x + '" cy="' + my + '" r="4" fill="none" stroke="' +
            (isRoot ? "#2F6E62" : "#6E635E") + '" stroke-width="1.7"/>');
        } else {
          const rel = fr - v.baseFret + 1;
          if (rel >= 1 && rel <= nFr) {
            const cy = y0 + (rel - 0.5) * dy;
            const fill = isRoot ? "#2F6E62" : "#722F37";
            p.push('<circle cx="' + x + '" cy="' + cy.toFixed(1) +
              '" r="7.2" fill="' + fill + '"/>');
            if (fg !== null) {
              p.push('<text x="' + x + '" y="' + (cy + 3.2).toFixed(1) +
                '" text-anchor="middle" font-family="-apple-system,sans-serif" ' +
                'font-size="9.5" font-weight="700" fill="#FFFFFF">' + fg + "</text>");
            }
          }
        }
      }
    }
    p.push("</svg>");
    return p.join("");
  }

  function renderPianoSvg(v) {
    const W = 248, H = 118, x0 = 10, y0 = 28, ww = 16.2, wh = 78, bw = 10, bh = 48;
    const startM = (v.midi.length && Math.min.apply(null, v.midi) < 60) ? 48 : 60;
    const active = {};
    v.midi.forEach(function (m, i) { active[m] = v.names[i]; });
    const wPcs = [0, 2, 4, 5, 7, 9, 11];
    const bOff = [[1, 0.68], [3, 1.72], [6, 3.66], [8, 4.70], [10, 5.74]];
    const p = [
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H +
        '" width="' + W + '" height="' + H + '">',
      '<rect width="' + W + '" height="' + H + '" rx="8" fill="#FFFFFF"/>',
      '<text x="' + (W / 2).toFixed(1) + '" y="19" text-anchor="middle" ' +
        'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif" ' +
        'font-size="13.5" font-weight="700" fill="#231F20">' + escXml(v.chord) + "</text>"
    ];
    for (let oct = 0; oct < 2; oct += 1) {
      const base = startM + oct * 12;
      wPcs.forEach(function (pc, wi) {
        const m = base + pc;
        const x = x0 + (oct * 7 + wi) * ww;
        const isA = m in active;
        const isR = m === v.rootMidi || (isA && m % 12 === v.rootPc);
        const fill = isA ? (isR ? "#2F6E62" : "#722F37") : "#FFFFFF";
        p.push('<rect x="' + x.toFixed(1) + '" y="' + y0 + '" width="' + ww +
          '" height="' + wh + '" rx="2" fill="' + fill +
          '" stroke="#C6BBB1" stroke-width="1"/>');
        if (isA) {
          p.push('<text x="' + (x + ww / 2).toFixed(1) + '" y="' + (y0 + wh - 7) +
            '" text-anchor="middle" font-family="-apple-system,sans-serif" ' +
            'font-size="7.5" font-weight="700" fill="#FFFFFF">' + escXml(active[m]) + "</text>");
        } else if (pc === 0) {
          p.push('<text x="' + (x + ww / 2).toFixed(1) + '" y="' + (y0 + wh - 6) +
            '" text-anchor="middle" font-family="ui-monospace,monospace" ' +
            'font-size="6.8" fill="#9A8E86">C' + (Math.floor(m / 12) - 1) + "</text>");
        }
      });
    }
    for (let oct = 0; oct < 2; oct += 1) {
      const base = startM + oct * 12;
      bOff.forEach(function (bo) {
        const m = base + bo[0];
        const x = x0 + (oct * 7 + bo[1]) * ww;
        const isA = m in active;
        const isR = m === v.rootMidi || (isA && m % 12 === v.rootPc);
        const fill = isA ? (isR ? "#2F6E62" : "#722F37") : "#2B2526";
        const stroke = isA ? "#FFFFFF" : "#1D191A";
        p.push('<rect x="' + x.toFixed(1) + '" y="' + y0 + '" width="' + bw +
          '" height="' + bh + '" rx="1.8" fill="' + fill +
          '" stroke="' + stroke + '" stroke-width="0.9"/>');
        if (isA) {
          p.push('<text x="' + (x + bw / 2).toFixed(1) + '" y="' + (y0 + bh - 6) +
            '" text-anchor="middle" font-family="-apple-system,sans-serif" ' +
            'font-size="6" font-weight="700" fill="#FFFFFF">' + escXml(active[m]) + "</text>");
        }
      });
    }
    p.push("</svg>");
    return p.join("");
  }

  let shift = Number(sheet.semitone_shift || 0);
  let capo = Number(sheet.capo || 0);
  let instrument = "guitar";
  const topCapo = (sheet.capo_recommendations && sheet.capo_recommendations.length)
    ? sheet.capo_recommendations[0].capo : null;

  const shiftEl = document.getElementById("shift-readout");
  const keyPill = document.getElementById("meta-key-pill");
  const playPill = document.getElementById("meta-play-pill");
  const jianpuBadge = document.getElementById("jianpu-key-badge");
  const jianpuChk = document.getElementById("chk-jianpu");
  const sheetBodyEl = document.querySelector(".sheet-body");
  const capoSel = document.getElementById("capo-select");
  const instSel = document.getElementById("instrument-select");
  const copyBtn = document.getElementById("btn-copy-cpro");
  const audioEl = document.getElementById("rameau-audio");
  const nowPill = document.getElementById("now-chord-pill");
  const autoScrollChk = document.getElementById("chk-autoscroll");
  const voicingSection = document.getElementById("voicing-section");
  const voicingStrip = document.getElementById("voicing-strip");
  const voicingMeta = document.getElementById("voicing-meta");
  const popoverEl = document.getElementById("voicing-popover");

  const lineEls = Array.from(document.querySelectorAll(".sheet-line"));
  const badgeEls = Array.from(document.querySelectorAll(".chord-badge"));
  let activeLineEl = null;
  let activeBadgeEl = null;
  let activeVoicingCard = null;
  let hoveredVoicingCard = null;
  let voicingSvgCache = {};
  let voicingCardMap = {};

  function fmtSig(sig) {
    if (!sig || sig.count === 0) return "";
    const unit = sig.type === "sharp" ? "sharp" : "flat";
    const pl = sig.count === 1 ? unit : unit + "s";
    return " (" + sig.count + " " + pl + ": " + sig.accidentals.join(", ") + ")";
  }

  function currentTargetKey() {
    return sheet.original_key ? transposeKey(sheet.original_key, shift) : null;
  }

  function currentPlayKey(targetKey) {
    return targetKey ? transposeKey(targetKey, -capo) : null;
  }

  function refreshCapoLabels(targetKey) {
    if (!capoSel) return;
    Array.from(capoSel.options).forEach(function (opt) {
      const fret = Number(opt.value);
      const pk = targetKey ? transposeKey(targetKey, -fret) : null;
      let label = fret === 0 ? "Capo 0 (No Capo)" : "Capo " + fret;
      if (pk) label += " - " + pk;
      if (shift === Number(sheet.semitone_shift || 0) && topCapo === fret) {
        label += " [Recommended]";
      }
      opt.textContent = label;
    });
  }

  function setActiveVoicingChord(chordName) {
    const nextCard = chordName ? (voicingCardMap[chordName] || null) : null;
    if (nextCard !== activeVoicingCard) {
      if (activeVoicingCard) activeVoicingCard.classList.remove("is-active-voicing");
      activeVoicingCard = nextCard;
      if (activeVoicingCard) activeVoicingCard.classList.add("is-active-voicing");
    }
  }

  function hidePopover() {
    if (popoverEl) popoverEl.classList.remove("is-visible");
    if (hoveredVoicingCard) {
      hoveredVoicingCard.classList.remove("is-hovered-voicing");
      hoveredVoicingCard = null;
    }
  }

  function showPopoverForBadge(badge) {
    if (!popoverEl || instrument === "none") return;
    const chord = badge.textContent || "";
    const svg = voicingSvgCache[chord];
    if (!svg) return;

    const card = voicingCardMap[chord] || null;
    if (hoveredVoicingCard && hoveredVoicingCard !== card) {
      hoveredVoicingCard.classList.remove("is-hovered-voicing");
    }
    hoveredVoicingCard = card;
    if (hoveredVoicingCard) hoveredVoicingCard.classList.add("is-hovered-voicing");

    popoverEl.innerHTML = svg;
    const rect = badge.getBoundingClientRect();
    const popW = instrument === "piano" ? 262 : (instrument === "guitar" ? 162 : 138);
    const popH = instrument === "piano" ? 132 : 188;
    let left = rect.left + (rect.width / 2) - (popW / 2);
    left = Math.max(8, Math.min(window.innerWidth - popW - 8, left));
    let top = rect.top - popH - 10;
    if (top < 8) top = rect.bottom + 10;
    popoverEl.style.left = Math.round(left) + "px";
    popoverEl.style.top = Math.round(top) + "px";
    popoverEl.classList.add("is-visible");
  }

  function renderVoicings() {
    voicingSvgCache = {};
    voicingCardMap = {};
    activeVoicingCard = null;
    hidePopover();
    if (!voicingSection || !voicingStrip) return;

    const uniqueChords = [];
    const seen = {};
    badgeEls.forEach(function (badge) {
      const c = (badge.textContent || "").trim();
      if (c && c !== "N" && !seen[c]) {
        seen[c] = true;
        uniqueChords.push(c);
      }
    });

    if (instrument === "none" || !uniqueChords.length) {
      voicingSection.style.display = "none";
      voicingStrip.innerHTML = "";
      return;
    }

    voicingSection.style.display = "";
    voicingStrip.classList.toggle("is-piano", instrument === "piano");
    const instLabel = instrument.charAt(0).toUpperCase() + instrument.slice(1);
    if (voicingMeta) {
      voicingMeta.textContent = instLabel + " \u00b7 " + uniqueChords.length +
        (uniqueChords.length === 1 ? " chord" : " chords");
    }

    voicingStrip.innerHTML = "";
    let prevMidi = null;
    uniqueChords.forEach(function (chord) {
      let svg = "";
      if (instrument === "guitar") {
        const gv = solveGuitar(chord);
        if (gv) svg = renderFretboardSvg(gv);
      } else if (instrument === "ukulele") {
        const uv = solveUkulele(chord);
        if (uv) svg = renderFretboardSvg(uv);
      } else if (instrument === "piano") {
        const pv = solvePiano(chord, prevMidi);
        if (pv) {
          prevMidi = pv.midi;
          svg = renderPianoSvg(pv);
        }
      }
      if (!svg) return;
      voicingSvgCache[chord] = svg;
      const card = document.createElement("div");
      card.className = "voicing-card";
      card.setAttribute("data-chord", chord);
      card.innerHTML = svg;
      voicingStrip.appendChild(card);
      voicingCardMap[chord] = card;
    });

    if (activeBadgeEl) setActiveVoicingChord(activeBadgeEl.textContent || "");
  }

  function syncPlayback(allowScroll) {
    if (!audioEl) return;
    const t = Number(audioEl.currentTime || 0);

    let nextLine = null;
    for (let i = 0; i < lineEls.length; i += 1) {
      const el = lineEls[i];
      const s = Number(el.getAttribute("data-start"));
      const e = Number(el.getAttribute("data-end"));
      if (!Number.isNaN(s) && !Number.isNaN(e) && t >= s && t < e) {
        nextLine = el;
        break;
      }
    }

    if (nextLine !== activeLineEl) {
      if (activeLineEl) activeLineEl.classList.remove("is-active-line");
      activeLineEl = nextLine;
      if (activeLineEl) {
        activeLineEl.classList.add("is-active-line");
        if (allowScroll && autoScrollChk && autoScrollChk.checked) {
          activeLineEl.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      }
    }

    let nextBadge = null;
    const candidates = activeLineEl
      ? Array.from(activeLineEl.querySelectorAll(".chord-badge"))
      : badgeEls;
    for (let j = 0; j < candidates.length; j += 1) {
      const b = candidates[j];
      const ts = Number(b.getAttribute("data-ts"));
      if (!Number.isNaN(ts) && ts <= t + 0.05) {
        nextBadge = b;
      }
    }
    if (!nextBadge && activeLineEl && candidates.length) {
      const firstTs = Number(candidates[0].getAttribute("data-ts"));
      if (!Number.isNaN(firstTs) && firstTs - t <= 0.15) {
        nextBadge = candidates[0];
      }
    }

    if (nextBadge !== activeBadgeEl) {
      if (activeBadgeEl) activeBadgeEl.classList.remove("is-active-chord");
      activeBadgeEl = nextBadge;
      if (activeBadgeEl) activeBadgeEl.classList.add("is-active-chord");
    }

    const activeName = activeBadgeEl ? (activeBadgeEl.textContent || "") : "";
    if (nowPill) {
      nowPill.textContent = activeName ? ("Now: " + activeName) : "Now: --";
    }
    setActiveVoicingChord(activeName);
  }

  function renderAll() {
    const targetKey = currentTargetKey();
    const playKey = currentPlayKey(targetKey);
    const sig = targetKey ? getKeySig(targetKey) : null;
    const effShift = shift - capo;
    const useFlats = prefersFlats(capo > 0 ? playKey : targetKey);

    if (shiftEl) shiftEl.textContent = (shift > 0 ? "+" : "") + shift;
    if (keyPill) {
      if (targetKey) {
        keyPill.textContent = "Key: " + targetKey + fmtSig(sig);
        keyPill.style.display = "";
      } else {
        keyPill.style.display = "none";
      }
    }
    if (playPill) {
      if (capo > 0) {
        playPill.textContent = "Capo " + capo + (playKey ? " (Play: " + playKey + ")" : "");
        playPill.style.display = "";
      } else {
        playPill.style.display = "none";
      }
    }
    if (jianpuBadge) {
      if (targetKey) {
        jianpuBadge.textContent = jianpuKeyHeader(targetKey);
      } else if (sheet.jianpu_key_header) {
        jianpuBadge.textContent = sheet.jianpu_key_header;
      }
    }

    refreshCapoLabels(targetKey);

    badgeEls.forEach(function (badge) {
      const orig = badge.getAttribute("data-orig") || "";
      badge.textContent = transposeChord(orig, effShift, useFlats);
    });

    renderVoicings();
    if (audioEl) syncPlayback(false);
  }

  function buildChordPro() {
    const targetKey = currentTargetKey();
    const playKey = currentPlayKey(targetKey);
    const effShift = shift - capo;
    const useFlats = prefersFlats(capo > 0 ? playKey : targetKey);
    const out = ["{title: " + (sheet.title || "Untitled") + "}"];
    if (sheet.artist) out.push("{artist: " + sheet.artist + "}");
    if (targetKey) out.push("{key: " + targetKey + "}");
    if (capo > 0) out.push("{capo: " + capo + "}");
    if (sheet.lines && sheet.lines.length) out.push("");

    (sheet.lines || []).forEach(function (line) {
      if (line.kind === "instrumental") {
        if (line.label) out.push("{comment: " + line.label + "}");
        const toks = (line.chords || []).map(function (c) {
          return "[" + transposeChord(c.original_chord, effShift, useFlats) + "]";
        });
        if (toks.length) out.push(toks.join(" "));
        return;
      }
      const chords = (line.chords || []).slice().sort(function (a, b) {
        return a.char_index - b.char_index;
      });
      if (!chords.length) {
        out.push(line.text || "");
        return;
      }
      const txt = line.text || "";
      let cursor = 0;
      const parts = [];
      chords.forEach(function (c) {
        const pos = Math.min(Math.max(c.char_index, cursor), txt.length);
        if (pos > cursor) {
          parts.push(txt.slice(cursor, pos));
          cursor = pos;
        }
        parts.push("[" + transposeChord(c.original_chord, effShift, useFlats) + "]");
      });
      if (cursor < txt.length) parts.push(txt.slice(cursor));
      out.push(parts.join(""));
    });
    return out.join("\n");
  }

  function seekAndPlay(sec) {
    if (!audioEl || Number.isNaN(sec)) return;
    audioEl.currentTime = Math.max(0, sec);
    if (audioEl.paused) {
      const p = audioEl.play();
      if (p && typeof p.catch === "function") p.catch(function () {});
    }
    syncPlayback(false);
  }

  badgeEls.forEach(function (badge) {
    badge.addEventListener("mouseenter", function () { showPopoverForBadge(badge); });
    badge.addEventListener("mouseleave", hidePopover);
  });
  window.addEventListener("scroll", hidePopover, { passive: true });

  if (audioEl) {
    audioEl.addEventListener("timeupdate", function () { syncPlayback(true); });
    audioEl.addEventListener("seeked", function () { syncPlayback(false); });

    badgeEls.forEach(function (badge) {
      badge.addEventListener("click", function (ev) {
        ev.stopPropagation();
        seekAndPlay(Number(badge.getAttribute("data-ts")));
      });
    });

    lineEls.forEach(function (el) {
      el.addEventListener("click", function () {
        seekAndPlay(Number(el.getAttribute("data-start")));
      });
    });
  }

  const btnDown = document.getElementById("btn-shift-down");
  const btnUp = document.getElementById("btn-shift-up");
  const btnReset = document.getElementById("btn-shift-reset");
  const btnPrint = document.getElementById("btn-print");

  if (btnDown) {
    btnDown.addEventListener("click", function () {
      if (shift > -12) { shift -= 1; renderAll(); }
    });
  }
  if (btnUp) {
    btnUp.addEventListener("click", function () {
      if (shift < 12) { shift += 1; renderAll(); }
    });
  }
  if (btnReset) {
    btnReset.addEventListener("click", function () {
      shift = 0;
      capo = 0;
      if (capoSel) capoSel.value = "0";
      renderAll();
    });
  }
  if (capoSel) {
    capoSel.value = String(capo);
    capoSel.addEventListener("change", function () {
      capo = Number(capoSel.value || 0);
      renderAll();
    });
  }
  if (instSel) {
    instrument = instSel.value || "guitar";
    instSel.addEventListener("change", function () {
      instrument = instSel.value || "guitar";
      renderVoicings();
    });
  }
  if (jianpuChk && sheetBodyEl) {
    const applyJianpuToggle = function () {
      sheetBodyEl.classList.toggle("hide-jianpu", !jianpuChk.checked);
    };
    jianpuChk.addEventListener("change", applyJianpuToggle);
    applyJianpuToggle();
  }
  if (copyBtn) {
    copyBtn.addEventListener("click", function () {
      const text = buildChordPro();
      const done = function () {
        const prev = copyBtn.textContent;
        copyBtn.textContent = "Copied!";
        setTimeout(function () { copyBtn.textContent = prev; }, 1600);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done).catch(done);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand("copy"); } catch (_e) {}
        document.body.removeChild(ta);
        done();
      }
    });
  }
  if (btnPrint) {
    btnPrint.addEventListener("click", function () { window.print(); });
  }

  renderAll();
})();
"""


def render_html_sheet(
    sheet: AlignedChordSheet,
    *,
    audio_src: str | None = None,
) -> str:
    """Render an AlignedChordSheet as a self-contained interactive HTML5 sheet viewer."""
    safe_title = html.escape(sheet.title, quote=True)
    safe_artist = html.escape(sheet.artist, quote=True) if sheet.artist else ""
    artist_html = f'<p class="artist">{safe_artist}</p>' if safe_artist else ""

    meta_pills: list[str] = []
    if sheet.original_key:
        safe_orig_key = html.escape(sheet.original_key, quote=True)
        meta_pills.append(f'<span class="meta-pill">Original: {safe_orig_key}</span>')

    sig_summary = _format_key_signature_summary(sheet.key_signature)
    if sheet.target_key:
        safe_key_text = html.escape(f"Key: {sheet.target_key}{sig_summary}", quote=True)
        meta_pills.append(f'<span class="meta-pill" id="meta-key-pill">{safe_key_text}</span>')
    else:
        meta_pills.append('<span class="meta-pill" id="meta-key-pill" style="display:none"></span>')

    if sheet.capo > 0:
        capo_txt = f"Capo {sheet.capo}"
        if sheet.play_key:
            capo_txt += f" (Play: {sheet.play_key})"
        safe_capo_txt = html.escape(capo_txt, quote=True)
        meta_pills.append(f'<span class="meta-pill" id="meta-play-pill">{safe_capo_txt}</span>')
    else:
        meta_pills.append(
            '<span class="meta-pill" id="meta-play-pill" style="display:none"></span>'
        )

    jianpu_toggle_html = ""
    if sheet.has_jianpu:
        safe_jp_header = html.escape(sheet.jianpu_key_header or "1=C", quote=True)
        meta_pills.append(
            f'<span class="meta-pill meta-pill-jianpu" '
            f'id="jianpu-key-badge">{safe_jp_header}</span>'
        )
        jianpu_toggle_html = (
            '    <div class="tool-group">\n'
            '      <label class="autoscroll-toggle">\n'
            '        <input type="checkbox" id="chk-jianpu" checked>\n'
            "        <span>Jianpu</span>\n"
            "      </label>\n"
            "    </div>\n"
        )

    rec_by_capo = {rec.capo: rec for rec in sheet.capo_recommendations}
    top_capo = sheet.capo_recommendations[0].capo if sheet.capo_recommendations else None
    capo_options: list[str] = []
    for fret in range(8):
        rec = rec_by_capo.get(fret)
        label = "Capo 0 (No Capo)" if fret == 0 else f"Capo {fret}"
        if rec and rec.play_key:
            label += f" - {rec.play_key}"
        if top_capo is not None and fret == top_capo:
            label += " [Recommended]"
        selected = " selected" if fret == sheet.capo else ""
        capo_options.append(
            f'<option value="{fret}"{selected}>{html.escape(label, quote=True)}</option>'
        )

    safe_audio_src = _sanitize_audio_src(audio_src)
    audio_bar_html = ""
    page_class = "page"
    if safe_audio_src is not None:
        page_class = "page has-audio"
        escaped_src = html.escape(safe_audio_src, quote=True)
        audio_bar_html = (
            '    <div class="audio-bar">\n'
            f'      <audio id="rameau-audio" controls preload="metadata" '
            f'src="{escaped_src}"></audio>\n'
            '      <span class="now-chord-pill" id="now-chord-pill">Now: --</span>\n'
            '      <label class="autoscroll-toggle">\n'
            '        <input type="checkbox" id="chk-autoscroll" checked>\n'
            "        <span>Auto-scroll</span>\n"
            "      </label>\n"
            "    </div>\n"
        )

    credits_html = ""
    if sheet.credits:
        credit_items = "<br>".join(html.escape(c, quote=True) for c in sheet.credits)
        credits_html = f'<div class="credits">{credit_items}</div>'

    body_rows = [
        _render_html_instrumental_line(line)
        if line.kind == "instrumental"
        else _render_html_lyric_line(line)
        for line in sheet.lines
    ]
    rows_html = "\n".join(body_rows)

    shift_label = f"+{sheet.semitone_shift}" if sheet.semitone_shift > 0 else str(
        sheet.semitone_shift
    )
    embedded_json = _safe_json_for_script(_sheet_to_embedded_dict(sheet))

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{safe_title} — Rameau Chord Sheet</title>\n"
        f"<style>\n{_HTML_STYLE}</style>\n"
        "</head>\n"
        "<body>\n"
        f'<main class="{page_class}">\n'
        '  <header class="sheet-header">\n'
        '    <div class="brand">Rameau Chord Sheet</div>\n'
        f"    <h1>{safe_title}</h1>\n"
        f"    {artist_html}\n"
        f'    <div class="meta-pills">{"".join(meta_pills)}</div>\n'
        "  </header>\n"
        '  <section class="toolbar" aria-label="Sheet controls">\n'
        '    <div class="tool-group">\n'
        '      <span class="tool-label">Transpose</span>\n'
        '      <button type="button" class="btn" id="btn-shift-down">-1</button>\n'
        f'      <span class="shift-readout" id="shift-readout">{shift_label}</span>\n'
        '      <button type="button" class="btn" id="btn-shift-up">+1</button>\n'
        '      <button type="button" class="btn" id="btn-shift-reset">Reset</button>\n'
        "    </div>\n"
        '    <div class="tool-group">\n'
        '      <label class="tool-label" for="capo-select">Capo</label>\n'
        f'      <select class="capo-select" id="capo-select">{"".join(capo_options)}</select>\n'
        "    </div>\n"
        '    <div class="tool-group">\n'
        '      <label class="tool-label" for="instrument-select">Instrument</label>\n'
        '      <select class="capo-select" id="instrument-select">\n'
        '        <option value="guitar" selected>Guitar</option>\n'
        '        <option value="ukulele">Ukulele</option>\n'
        '        <option value="piano">Piano</option>\n'
        '        <option value="none">Hide</option>\n'
        "      </select>\n"
        "    </div>\n"
        f"{jianpu_toggle_html}"
        '    <div class="toolbar-spacer"></div>\n'
        '    <div class="tool-group">\n'
        '      <button type="button" class="btn" id="btn-copy-cpro">Copy ChordPro</button>\n'
        '      <button type="button" class="btn btn-primary" id="btn-print">'
        "Print / PDF</button>\n"
        "    </div>\n"
        f"{audio_bar_html}"
        "  </section>\n"
        '  <section class="voicing-section" id="voicing-section" '
        'aria-label="Chords in this song">\n'
        '    <div class="voicing-header">\n'
        '      <span class="voicing-title">Chords in This Song</span>\n'
        '      <span class="voicing-meta" id="voicing-meta"></span>\n'
        "    </div>\n"
        '    <div class="voicing-strip" id="voicing-strip"></div>\n'
        "  </section>\n"
        f"  {credits_html}\n"
        '  <article class="sheet-body">\n'
        f"{rows_html}\n"
        "  </article>\n"
        '  <div class="voicing-popover" id="voicing-popover" aria-hidden="true"></div>\n'
        "</main>\n"
        f'<script type="application/json" id="rameau-sheet-data">{embedded_json}</script>\n'
        f"<script>\n{_HTML_SCRIPT}</script>\n"
        "</body>\n"
        "</html>\n"
    )
