"""Chord-to-lyric alignment, LRC parsing, and multi-format sheet renderers.

Pure Python standard library implementation (zero external dependencies).
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from rameau.engines.chordino import ChordSegment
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


@dataclass(frozen=True, slots=True)
class SheetLine:
    """A single rendered row in an aligned chord sheet (lyric or instrumental)."""

    kind: SheetLineKind
    label: str | None
    start_sec: float
    end_sec: float
    text: str
    chords: list[InlineChord]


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


def _make_instrumental_line(
    label: str,
    chords: Sequence[_TimedChord],
    *,
    end_cap: float | None = None,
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
    return SheetLine(
        kind="instrumental",
        label=label,
        start_sec=round(start_sec, 3),
        end_sec=round(end_sec, 3),
        text="",
        chords=inline,
    )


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

    lrc_tags: dict[str, str] = {}
    lrc_lines: list[LrcLine] = []
    if lrc_text and lrc_text.strip():
        lrc_tags, lrc_lines = parse_lrc(lrc_text, duration_sec=duration_sec)

    clean_title = title.strip() if title and title.strip() else "Untitled"
    if clean_title == "Untitled" and lrc_tags.get("ti"):
        clean_title = lrc_tags["ti"]

    clean_artist = artist.strip() if artist and artist.strip() else None
    if clean_artist is None and lrc_tags.get("ar"):
        clean_artist = lrc_tags["ar"]

    credits = [line.text for line in lrc_lines if line.is_metadata]
    sung_lines = [line for line in lrc_lines if not line.is_metadata]

    if not sung_lines:
        non_n = [c for c in timed_chords if c.chord != "N"]
        chart_lines: list[SheetLine] = []
        for idx in range(0, len(non_n), 4):
            chunk = non_n[idx : idx + 4]
            bar_start = idx + 1
            bar_end = idx + len(chunk)
            chart_lines.append(_make_instrumental_line(f"Bars {bar_start}-{bar_end}", chunk))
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
        )

    sheet_lines: list[SheetLine] = []
    consumed_indices: set[int] = set()

    first_sung_start = sung_lines[0].start_sec
    intro_cutoff = first_sung_start - line_start_snap_sec
    intro_chords = [c for c in timed_chords if c.chord != "N" and c.start_sec < intro_cutoff]
    if intro_chords:
        sheet_lines.append(
            _make_instrumental_line("Intro", intro_chords, end_cap=first_sung_start)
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

        sheet_lines.append(
            SheetLine(
                kind="lyric",
                label=None,
                start_sec=round(t_start, 3),
                end_sec=round(t_end, 3),
                text=text,
                chords=inline_chords,
            )
        )

        # 3. Interlude between sung lines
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
                    _make_instrumental_line("Interlude", gap_chords, end_cap=gap_end)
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
        sheet_lines.append(_make_instrumental_line("Outro", outro_chords))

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

    if sheet.lines:
        out.append("")

    for line in sheet.lines:
        if line.kind == "instrumental":
            prefix = f"[{line.label}] " if line.label else ""
            bars = " | ".join(ic.chord for ic in line.chords)
            out.append(f"{prefix}| {bars} |" if bars else prefix.rstrip())
            continue

        if not line.chords:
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
        "lines": [
            {
                "kind": line.kind,
                "label": line.label,
                "start_sec": line.start_sec,
                "end_sec": line.end_sec,
                "text": line.text,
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


def _render_html_lyric_line(line: SheetLine) -> str:
    attrs = f'data-start="{line.start_sec:.3f}" data-end="{line.end_sec:.3f}"'
    text = line.text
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
    return (
        f'<div class="sheet-line inst-line" {attrs}>'
        f'{label_html}<div class="inst-chords">{"".join(badges)}</div></div>'
    )


_HTML_STYLE = """\
:root {
  --burgundy: #722F37;
  --burgundy-dark: #542027;
  --burgundy-soft: #F4E8EA;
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
  margin-bottom: 24px;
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
@media (max-width: 600px) {
  .page { padding: 16px 12px 48px; }
  .sheet-body { padding: 16px; }
  .toolbar { position: static; }
}
@media print {
  body { background: #FFFFFF; }
  .toolbar, .audio-bar { display: none !important; }
  .page { max-width: none; padding: 0; }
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

  let shift = Number(sheet.semitone_shift || 0);
  let capo = Number(sheet.capo || 0);
  const topCapo = (sheet.capo_recommendations && sheet.capo_recommendations.length)
    ? sheet.capo_recommendations[0].capo : null;

  const shiftEl = document.getElementById("shift-readout");
  const keyPill = document.getElementById("meta-key-pill");
  const playPill = document.getElementById("meta-play-pill");
  const capoSel = document.getElementById("capo-select");
  const copyBtn = document.getElementById("btn-copy-cpro");
  const audioEl = document.getElementById("rameau-audio");
  const nowPill = document.getElementById("now-chord-pill");
  const autoScrollChk = document.getElementById("chk-autoscroll");

  const lineEls = Array.from(document.querySelectorAll(".sheet-line"));
  const badgeEls = Array.from(document.querySelectorAll(".chord-badge"));
  let activeLineEl = null;
  let activeBadgeEl = null;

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

    if (nowPill) {
      nowPill.textContent = activeBadgeEl ? ("Now: " + activeBadgeEl.textContent) : "Now: --";
    }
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

    refreshCapoLabels(targetKey);

    badgeEls.forEach(function (badge) {
      const orig = badge.getAttribute("data-orig") || "";
      badge.textContent = transposeChord(orig, effShift, useFlats);
    });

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
        '    <div class="toolbar-spacer"></div>\n'
        '    <div class="tool-group">\n'
        '      <button type="button" class="btn" id="btn-copy-cpro">Copy ChordPro</button>\n'
        '      <button type="button" class="btn btn-primary" id="btn-print">'
        "Print / PDF</button>\n"
        "    </div>\n"
        f"{audio_bar_html}"
        "  </section>\n"
        f"  {credits_html}\n"
        '  <article class="sheet-body">\n'
        f"{rows_html}\n"
        "  </article>\n"
        "</main>\n"
        f'<script type="application/json" id="rameau-sheet-data">{embedded_json}</script>\n'
        f"<script>\n{_HTML_SCRIPT}</script>\n"
        "</body>\n"
        "</html>\n"
    )
