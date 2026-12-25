import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import {
  Download,
  Edit3,
  Eye,
  Loader2,
  Music2,
  RotateCcw,
  ScrollText,
  Sparkles,
} from "lucide-react";
import {
  exportSongSheetText,
  requantizeSong,
  resolveApiError,
  updateSongLyrics,
  updateSongLyricsOffset,
} from "../api/client";
import type {
  AlignedChordSheetResponse,
  InlineChordResponse,
  JianpuDetailLevel,
  JianpuNoteResponse,
  JobResponse,
  SheetFormat,
  SheetLineResponse,
} from "../api/types";
import { formatDuration, formatJobStageLabel } from "../utils/musicTheory";
import { ChordVoicingPopover, type VoicingTab } from "./ChordVoicingPopover";

interface ChordSheetViewProps {
  songId: string;
  sheet: AlignedChordSheetResponse | null;
  loading: boolean;
  error: string | null;
  currentTime: number;
  isPlaying: boolean;
  isAudioSong: boolean;
  semitoneShift: number;
  capo: number;
  preferredInstrument: VoicingTab;
  onPreferredInstrumentChange: (inst: VoicingTab) => void;
  onSeek: (sec: number) => void;
  onLyricsUpdated: () => Promise<void>;
  onAnnounce: (msg: string) => void;
  extractJob?: JobResponse | null;
  extracting?: boolean;
  onTriggerExtractVocals?: () => void;
}

const JIANPU_TOKEN_RE = /^([#b]?)([1-7])('+|,+)?([._=])?$/;
const CJK_CHAR_RE = /[\u3400-\u9FFF\uF900-\uFAFF\u3040-\u30FF\uAC00-\uD7AF]/;
const TRAILING_PUNCT_RE = /^[，。！？、；：”’）】》〉」』,.!?;:)\]]$/;
const LEADING_OPEN_RE = /^[“‘（【《〈「『(\[]$/;

function parseBeatsPerBar(timeSignature: string | null | undefined): number {
  if (!timeSignature) return 4;
  const parts = timeSignature.trim().split("/");
  const num = Number.parseInt(parts[0] ?? "", 10);
  return Number.isFinite(num) && num >= 1 && num <= 12 ? num : 4;
}

function formatLyricOffset(sec: number): string {
  if (!Number.isFinite(sec) || Math.abs(sec) < 0.005) {
    return "0.0s";
  }
  const rounded = Math.round(sec * 100) / 100;
  const sign = rounded > 0 ? "+" : "";
  if (Math.abs(Math.round(rounded * 10) - rounded * 10) < 1e-6) {
    return `${sign}${rounded.toFixed(1)}s`;
  }
  return `${sign}${rounded.toFixed(2)}s`;
}

function computeBeatTicks(
  startSec: number,
  endSec: number,
  tempoBpm: number | null | undefined,
  beatOffsetSec: number | null | undefined,
  timeSignature: string | null | undefined,
): number[] {
  if (!tempoBpm || !Number.isFinite(tempoBpm) || tempoBpm <= 0 || endSec <= startSec) {
    return [];
  }
  const beatsPerBar = parseBeatsPerBar(timeSignature);
  const beatSec = 60.0 / tempoBpm;
  const barSec = beatsPerBar * beatSec;
  if (!Number.isFinite(beatSec) || beatSec <= 0.15) return [];

  const rawPhase =
    beatOffsetSec !== null && beatOffsetSec !== undefined && Number.isFinite(beatOffsetSec)
      ? beatOffsetSec
      : 0;
  const phase = ((rawPhase % barSec) + barSec) % barSec;
  const kMin = Math.max(0, Math.ceil((startSec + 1e-4 - phase) / beatSec));
  const kMax = Math.floor((endSec - 1e-4 - phase) / beatSec);
  if (kMax < kMin || kMax - kMin > 96) return [];

  const ticks: number[] = [];
  for (let b = kMin; b <= kMax; b += 1) {
    if (b % beatsPerBar === 0) continue; // barline already covers this beat
    const t = phase + b * beatSec;
    if (t > startSec + 1e-4 && t < endSec - 1e-4) {
      ticks.push(t);
    }
  }
  return ticks;
}

function tokenizeLyricForTimeline(text: string): string[] {
  const trimmed = text.trim();
  if (!trimmed) return [];
  const tokens: string[] = [];
  let pendingPrefix = "";
  let currentLatin = "";

  const flushLatin = () => {
    if (currentLatin) {
      tokens.push(pendingPrefix + currentLatin);
      pendingPrefix = "";
      currentLatin = "";
    }
  };

  for (const ch of trimmed) {
    if (/\s/.test(ch)) {
      flushLatin();
      continue;
    }
    if (LEADING_OPEN_RE.test(ch)) {
      flushLatin();
      pendingPrefix += ch;
      continue;
    }
    if (TRAILING_PUNCT_RE.test(ch)) {
      if (currentLatin) {
        currentLatin += ch;
        flushLatin();
      } else if (tokens.length > 0) {
        tokens[tokens.length - 1] += ch;
      } else {
        pendingPrefix += ch;
      }
      continue;
    }
    if (CJK_CHAR_RE.test(ch)) {
      flushLatin();
      tokens.push(pendingPrefix + ch);
      pendingPrefix = "";
      continue;
    }
    currentLatin += ch;
  }
  flushLatin();
  if (pendingPrefix) {
    if (tokens.length > 0) {
      tokens[tokens.length - 1] += pendingPrefix;
    } else {
      tokens.push(pendingPrefix);
    }
  }
  return tokens;
}

function JianpuTokenSpan({ token }: { token: string }) {
  if (token === "-") {
    return <span className="inline-block px-0.5 text-muted">-</span>;
  }
  const match = JIANPU_TOKEN_RE.exec(token);
  if (!match) {
    return <span className="inline-block px-0.5">{token}</span>;
  }
  const [, accidental, digit, octMarks, rhythm] = match;
  const hiDots = octMarks && octMarks[0] === "'" ? octMarks.length : 0;
  const loDots = octMarks && octMarks[0] === "," ? octMarks.length : 0;

  const rhythmClass =
    rhythm === "_" ? "jp-eighth" : rhythm === "=" ? "jp-sixteenth" : "";

  return (
    <span
      className={`jp-note ${rhythmClass}`}
      title={token}
    >
      {hiDots > 0 && (
        <span className="jp-dot-hi" aria-hidden="true">
          {"·".repeat(hiDots)}
        </span>
      )}
      <span className="jp-core">
        {accidental && <span className="jp-acc">{accidental}</span>}
        <span className="font-semibold">{digit}</span>
        {rhythm === "." && <span className="jp-aug">.</span>}
      </span>
      {loDots > 0 && (
        <span className="jp-dot-lo" aria-hidden="true">
          {"·".repeat(loDots)}
        </span>
      )}
    </span>
  );
}

function formatOctaveDots(octaveShift: number): { hi: number; lo: number } {
  return {
    hi: octaveShift > 0 ? Math.min(2, octaveShift) : 0,
    lo: octaveShift < 0 ? Math.min(2, Math.abs(octaveShift)) : 0,
  };
}

function JianpuNoteRibbon({
  note,
  leftPct,
  widthPct,
  isCurrent,
  isPast,
  onSeek,
}: {
  note: JianpuNoteResponse;
  leftPct: number;
  widthPct: number;
  isCurrent: boolean;
  isPast: boolean;
  onSeek: (sec: number) => void;
}) {
  const { hi, lo } = formatOctaveDots(note.octave_shift);
  const clampedWidth = Math.max(2.4, Math.min(widthPct, 100 - leftPct));
  return (
    <button
      type="button"
      onClick={(e) => {
        e.stopPropagation();
        onSeek(note.start_sec);
      }}
      title={`${note.text_token} · ${(note.end_sec - note.start_sec).toFixed(2)}s (${note.beats} 拍)`}
      style={{
        left: `${Math.max(0, Math.min(leftPct, 98))}%`,
        width: `${clampedWidth}%`,
      }}
      className={`absolute top-1 bottom-1 flex items-center rounded-sm px-1 text-left font-mono text-xs tabular-nums overflow-hidden transition-colors border-l-2 ${
        isCurrent
          ? "bg-patina text-white border-patina font-bold z-10 shadow-2xs"
          : isPast
            ? "bg-patina/25 text-patina border-patina/70"
            : "bg-patina/12 text-patina/90 border-patina/40 hover:bg-patina/25"
      }`}
    >
      <span className="inline-flex items-center leading-none whitespace-nowrap">
        {hi > 0 && (
          <sup className="mr-[1px] text-[9px] leading-none">
            {"·".repeat(hi)}
          </sup>
        )}
        <span>{note.degree}</span>
        {lo > 0 && (
          <sub className="ml-[1px] text-[9px] leading-none">
            {"·".repeat(lo)}
          </sub>
        )}
      </span>
    </button>
  );
}

function JianpuRow({ text }: { text: string }) {
  const tokens = useMemo(() => text.trim().split(/\s+/).filter(Boolean), [text]);
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 font-mono text-sm text-patina tabular-nums py-0.5">
      <span
        aria-hidden="true"
        className="inline-flex h-5 w-5 items-center justify-center rounded bg-patina-tint text-[11px] font-bold text-patina"
      >
        ♪
      </span>
      <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
        {tokens.map((tok, i) => (
          <JianpuTokenSpan key={`${i}-${tok}`} token={tok} />
        ))}
      </div>
    </div>
  );
}

export function ChordSheetView({
  songId,
  sheet,
  loading,
  error,
  currentTime,
  isPlaying,
  isAudioSong,
  semitoneShift,
  capo,
  preferredInstrument,
  onPreferredInstrumentChange,
  onSeek,
  onLyricsUpdated,
  onAnnounce,
  extractJob = null,
  extracting = false,
  onTriggerExtractVocals,
}: ChordSheetViewProps) {
  const [showChords, setShowChords] = useState(true);
  const [showJianpu, setShowJianpu] = useState(true);
  const [showLyrics, setShowLyrics] = useState(true);
  const [autoScroll, setAutoScroll] = useState(true);
  const [requantizingLevel, setRequantizingLevel] =
    useState<JianpuDetailLevel | null>(null);
  const [updatingLyricOffset, setUpdatingLyricOffset] = useState(false);

  // Export menu state
  const [exportOpen, setExportOpen] = useState(false);
  const [exporting, setExporting] = useState(false);
  const exportMenuRef = useRef<HTMLDivElement>(null);

  // LRC modal dialog state
  const lrcDialogRef = useRef<HTMLDialogElement>(null);
  const lrcTextareaId = useId();
  const lrcTitleId = useId();
  const [lrcDraft, setLrcDraft] = useState("");
  const [savingLrc, setSavingLrc] = useState(false);
  const [lrcError, setLrcError] = useState<string | null>(null);

  // Popover state
  const [popoverState, setPopoverState] = useState<{
    chord: string;
    rect: DOMRect;
    pinned: boolean;
    timestampSec: number | null;
  } | null>(null);
  const hoverCloseTimer = useRef<number | null>(null);

  const activeLineRef = useRef<HTMLDivElement | null>(null);
  const lastScrolledIdxRef = useRef<number>(-1);

  // Reset per-song local UI state when switching songs
  useEffect(() => {
    setLrcDraft("");
    setLrcError(null);
    setPopoverState(null);
    setExportOpen(false);
    lastScrolledIdxRef.current = -1;
  }, [songId]);

  // Determine active line index from currentTime
  const activeLineIndex = useMemo(() => {
    if (!sheet || !isAudioSong || sheet.lines.length === 0) return -1;
    for (let i = 0; i < sheet.lines.length; i += 1) {
      const line = sheet.lines[i];
      if (currentTime >= line.start_sec && currentTime < line.end_sec) {
        return i;
      }
    }
    return -1;
  }, [sheet, isAudioSong, currentTime]);

  // Determine active chord timestamp
  const activeChordTimestamp = useMemo(() => {
    if (activeLineIndex < 0 || !sheet) return null;
    const line = sheet.lines[activeLineIndex];
    if (!line || line.chords.length === 0) return null;
    const sorted = [...line.chords].sort(
      (a, b) => a.timestamp_sec - b.timestamp_sec,
    );
    let currentTs: number | null = null;
    for (const ic of sorted) {
      if (ic.timestamp_sec <= currentTime + 0.05) {
        currentTs = ic.timestamp_sec;
      }
    }
    return currentTs ?? sorted[0].timestamp_sec;
  }, [sheet, activeLineIndex, currentTime]);

  // Auto-scroll active line into view when playing
  useEffect(() => {
    if (!autoScroll || !isPlaying || activeLineIndex < 0) return;
    if (lastScrolledIdxRef.current === activeLineIndex) return;
    lastScrolledIdxRef.current = activeLineIndex;
    const node = activeLineRef.current;
    if (!node) return;
    const reduced = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;
    node.scrollIntoView({
      behavior: reduced ? "auto" : "smooth",
      block: "center",
    });
  }, [autoScroll, isPlaying, activeLineIndex]);

  // Close export dropdown on Escape or outside click
  useEffect(() => {
    if (!exportOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExportOpen(false);
    };
    const onDown = (e: PointerEvent) => {
      if (!exportMenuRef.current?.contains(e.target as Node)) {
        setExportOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("pointerdown", onDown);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("pointerdown", onDown);
    };
  }, [exportOpen]);

  const cancelHoverClose = useCallback(() => {
    if (hoverCloseTimer.current !== null) {
      window.clearTimeout(hoverCloseTimer.current);
      hoverCloseTimer.current = null;
    }
  }, []);

  const scheduleHoverClose = useCallback(() => {
    cancelHoverClose();
    hoverCloseTimer.current = window.setTimeout(() => {
      setPopoverState((prev) => (prev && !prev.pinned ? null : prev));
    }, 160);
  }, [cancelHoverClose]);

  const handleChordHover = useCallback(
    (chord: string, timestampSec: number, el: HTMLElement) => {
      if (!chord || chord === "N") return;
      cancelHoverClose();
      const rect = el.getBoundingClientRect();
      setPopoverState((prev) => {
        if (prev?.pinned && prev.chord !== chord) return prev;
        return {
          chord,
          rect,
          pinned: prev?.pinned ?? false,
          timestampSec,
        };
      });
    },
    [cancelHoverClose],
  );

  const handleChordClick = useCallback(
    (chord: string, timestampSec: number, el: HTMLElement) => {
      if (isAudioSong) {
        onSeek(timestampSec);
      }
      if (!chord || chord === "N") return;
      cancelHoverClose();
      const rect = el.getBoundingClientRect();
      setPopoverState({
        chord,
        rect,
        pinned: true,
        timestampSec,
      });
    },
    [cancelHoverClose, isAudioSong, onSeek],
  );

  const handleOpenLrcDialog = () => {
    if (sheet && sheet.lines.length > 0 && !lrcDraft) {
      const prefill = sheet.lines
        .filter((l) => l.kind === "lyric" && l.text.trim())
        .map((l) => {
          const mins = Math.floor(l.start_sec / 60);
          const secs = (l.start_sec % 60).toFixed(2).padStart(5, "0");
          return `[${String(mins).padStart(2, "0")}:${secs}]${l.text}`;
        })
        .join("\n");
      setLrcDraft(prefill);
    }
    setLrcError(null);
    lrcDialogRef.current?.showModal();
  };

  const handleSaveLrc = async () => {
    setSavingLrc(true);
    setLrcError(null);
    try {
      await updateSongLyrics(songId, lrcDraft);
      lrcDialogRef.current?.close();
      await onLyricsUpdated();
      onAnnounce("LRC 歌词已更新并重新对齐曲谱");
    } catch (err) {
      setLrcError(resolveApiError(err));
    } finally {
      setSavingLrc(false);
    }
  };

  const currentDetailLevel: JianpuDetailLevel =
    sheet?.jianpu_detail_level === "detailed" ? "detailed" : "clean";
  const currentLyricOffset = sheet?.lyric_offset_sec ?? 0;

  const handleLyricOffsetChange = async (nextOffset: number) => {
    if (updatingLyricOffset) return;
    const clamped = Math.max(
      -15,
      Math.min(15, Math.round(nextOffset * 100) / 100),
    );
    setUpdatingLyricOffset(true);
    try {
      await updateSongLyricsOffset(songId, clamped, true);
      await onLyricsUpdated();
      onAnnounce(`已将歌词时间偏移调整为 ${formatLyricOffset(clamped)}`);
    } catch (err) {
      onAnnounce(resolveApiError(err));
    } finally {
      setUpdatingLyricOffset(false);
    }
  };

  const handleRequantize = async (level: JianpuDetailLevel) => {
    if (requantizingLevel || level === currentDetailLevel) return;
    setRequantizingLevel(level);
    try {
      await requantizeSong(songId, level);
      await onLyricsUpdated();
      onAnnounce(
        level === "clean"
          ? "已切换至精简简谱（过滤装饰音与微碎片）"
          : "已切换至详细简谱（保留更多唱腔细节）",
      );
    } catch (err) {
      onAnnounce(resolveApiError(err));
    } finally {
      setRequantizingLevel(null);
    }
  };

  const handleExport = async (format: Exclude<SheetFormat, "json">) => {
    setExporting(true);
    setExportOpen(false);
    try {
      const content = await exportSongSheetText(songId, format, {
        semitone_shift: semitoneShift,
        capo,
      });
      const extMap: Record<Exclude<SheetFormat, "json">, string> = {
        chordpro: "cho",
        text: "txt",
        html: "html",
      };
      const mimeMap: Record<Exclude<SheetFormat, "json">, string> = {
        chordpro: "text/plain;charset=utf-8",
        text: "text/plain;charset=utf-8",
        html: "text/html;charset=utf-8",
      };
      const blob = new Blob([content], { type: mimeMap[format] });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      const safeTitle = (sheet?.title || "rameau-sheet").replace(
        /[\\/:*?"<>|]/g,
        "_",
      );
      a.href = url;
      a.download = `${safeTitle}.${extMap[format]}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      onAnnounce(`已导出 ${extMap[format].toUpperCase()} 格式曲谱`);
    } catch (err) {
      onAnnounce(resolveApiError(err));
    } finally {
      setExporting(false);
    }
  };

  if (loading && !sheet) {
    return (
      <div className="mx-auto max-w-4xl px-4 lg:px-8 py-10">
        <div className="rounded-2xl border border-stone bg-surface p-8 text-center text-sm text-muted">
          正在生成并对齐曲谱…
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="mx-auto max-w-4xl px-4 lg:px-8 py-10">
        <div
          role="alert"
          className="rounded-2xl border border-burgundy/30 bg-burgundy-tint p-6 text-sm text-burgundy"
        >
          {error}
        </div>
      </div>
    );
  }

  if (!sheet) {
    return null;
  }

  const renderChordButton = (
    ic: InlineChordResponse,
    keySuffix: string,
    isLineActive: boolean,
  ) => {
    const isActiveChord =
      isLineActive &&
      activeChordTimestamp !== null &&
      Math.abs(ic.timestamp_sec - activeChordTimestamp) < 0.05;

    return (
      <button
        key={`${ic.timestamp_sec}-${ic.char_index}-${keySuffix}`}
        type="button"
        data-chord-pill="true"
        onMouseEnter={(e) =>
          handleChordHover(ic.chord, ic.timestamp_sec, e.currentTarget)
        }
        onMouseLeave={scheduleHoverClose}
        onClick={(e) => {
          e.stopPropagation();
          handleChordClick(ic.chord, ic.timestamp_sec, e.currentTarget);
        }}
        title={
          ic.original_chord !== ic.chord
            ? `原调 ${ic.original_chord} · 点击查看指法并试听`
            : "悬停或点击查看指法并试听"
        }
        className={`inline-flex items-center rounded-md px-1.5 py-0.5 font-mono text-xs font-bold leading-none transition-colors ${
          isActiveChord
            ? "bg-burgundy text-white shadow-2xs"
            : "bg-burgundy-tint/85 text-burgundy hover:bg-burgundy hover:text-white"
        }`}
      >
        {ic.chord}
      </button>
    );
  };

  const renderLineContent = (
    line: SheetLineResponse,
    isLineActive: boolean,
  ) => {
    const lineSpan = Math.max(0.01, line.end_sec - line.start_sec);
    const hasTimedSpan = isAudioSong && line.end_sec > line.start_sec + 0.05;
    const timedJianpu = line.jianpu_notes ?? [];
    const hasLineJianpu =
      showJianpu && (timedJianpu.length > 0 || Boolean(line.jianpu_text));

    // Continuous proportional timeline lanes for audio-backed songs
    if (hasTimedSpan) {
      const orderedChords = [...line.chords].sort(
        (a, b) => a.timestamp_sec - b.timestamp_sec,
      );
      const chordBlocks = orderedChords.map((ic, idx) => {
        const start = Math.max(line.start_sec, ic.timestamp_sec);
        const nextStart =
          idx + 1 < orderedChords.length
            ? orderedChords[idx + 1].timestamp_sec
            : line.end_sec;
        const end = Math.max(start + 0.12, Math.min(line.end_sec, nextStart));
        return {
          ic,
          start,
          end,
          leftPct: ((start - line.start_sec) / lineSpan) * 100,
          widthPct: ((end - start) / lineSpan) * 100,
          isCurrent:
            isLineActive && currentTime >= start && currentTime < end,
          isPast: isLineActive && currentTime >= end,
        };
      });

      const barlines = line.barlines ?? [];
      const beatTicks = computeBeatTicks(
        line.start_sec,
        line.end_sec,
        sheet.tempo_bpm,
        sheet.beat_offset_sec,
        sheet.time_signature,
      );
      const showTimelineLanes =
        (showChords && chordBlocks.length > 0) || hasLineJianpu;

      // Active vocal span for proportional lyric distribution
      let vocalStart = line.start_sec;
      let vocalEnd = line.end_sec;
      if (timedJianpu.length > 0) {
        const minStart = Math.min(...timedJianpu.map((n) => n.start_sec));
        const maxEnd = Math.max(...timedJianpu.map((n) => n.end_sec));
        vocalStart = Math.max(line.start_sec, Math.min(line.end_sec, minStart));
        vocalEnd = Math.max(vocalStart, Math.min(line.end_sec, maxEnd));
      }
      const rawStartPct = Math.max(
        0,
        Math.min(55, ((vocalStart - line.start_sec) / lineSpan) * 100),
      );
      const rawEndPct = Math.max(
        rawStartPct,
        Math.min(100, ((vocalEnd - line.start_sec) / lineSpan) * 100),
      );
      let spanWidthPct = Math.max(45, rawEndPct - rawStartPct);
      let spanLeftPct = rawStartPct;
      if (spanLeftPct + spanWidthPct > 100) {
        spanWidthPct = Math.min(100, spanWidthPct);
        spanLeftPct = Math.max(0, 100 - spanWidthPct);
      }
      const lyricTokens =
        showLyrics && line.kind === "lyric" && line.text
          ? tokenizeLyricForTimeline(line.text)
          : [];
      const activeVocalDur = Math.max(0.1, vocalEnd - vocalStart);

      return (
        <div
          className={`relative space-y-1.5 select-none ${
            barlines.length > 0 && showTimelineLanes ? "pt-3.5 pb-0.5" : "py-0.5"
          }`}
          onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            if (rect.width <= 0) return;
            const ratio = Math.max(
              0,
              Math.min(1, (e.clientX - rect.left) / rect.width),
            );
            onSeek(line.start_sec + ratio * lineSpan);
          }}
        >
          {/* Chord + Jianpu Timeline Lanes with Standard Barlines & Beat Ticks */}
          {showTimelineLanes && (
            <div className="relative space-y-1.5">
              {(barlines.length > 0 || beatTicks.length > 0) && (
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute inset-0 z-10 overflow-visible"
                >
                  {beatTicks.map((tBeat, bIdx) => {
                    const tickPct = ((tBeat - line.start_sec) / lineSpan) * 100;
                    if (tickPct <= 0.5 || tickPct >= 99.5) return null;
                    return (
                      <div
                        key={`bt-${bIdx}`}
                        style={{ left: `${tickPct}%` }}
                        className="absolute top-1 bottom-1 w-px bg-stone/65 opacity-60"
                      />
                    );
                  })}
                  {barlines.map((bar) => {
                    const barPct = Math.max(
                      0,
                      Math.min(100, ((bar.time_sec - line.start_sec) / lineSpan) * 100),
                    );
                    const alignRight = barPct > 94;
                    return (
                      <div
                        key={`bar-${bar.bar_number}-${bar.time_sec}`}
                        style={{ left: `${barPct}%` }}
                        className="absolute inset-y-0 w-[1.5px] bg-ink/28"
                      >
                        <span
                          className={`absolute -top-3.5 font-mono text-[9px] font-semibold leading-none text-muted/80 tabular-nums ${
                            alignRight ? "-translate-x-full pr-0.5" : "pl-0.5"
                          }`}
                        >
                          M{bar.bar_number}
                        </span>
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Proportional Chord Duration Lane */}
              {showChords && chordBlocks.length > 0 && (
                <div className="relative h-7 w-full">
                  {chordBlocks.map((block, idx) => (
                    <div
                      key={`cblk-${idx}-${block.ic.chord}`}
                      style={{
                        left: `${Math.max(0, Math.min(block.leftPct, 98))}%`,
                        width: `${Math.max(4, Math.min(block.widthPct, 100 - Math.max(0, block.leftPct)))}%`,
                      }}
                      className={`absolute top-0 bottom-0 flex items-center rounded-sm border-l-2 pl-1 pr-0.5 overflow-hidden transition-colors ${
                        block.isCurrent
                          ? "bg-burgundy/12 border-burgundy"
                          : block.isPast
                            ? "bg-burgundy/5 border-burgundy/40"
                            : "bg-panel/45 border-stone hover:bg-burgundy/8"
                      }`}
                    >
                      {renderChordButton(block.ic, `tl-${idx}`, isLineActive)}
                    </div>
                  ))}
                </div>
              )}

              {/* Proportional Jianpu Note Duration Lane */}
              {hasLineJianpu &&
                (timedJianpu.length > 0 ? (
                  <div className="relative h-8 w-full border-y border-stone/35 bg-paper/45">
                    {timedJianpu.map((note, idx) => {
                      const nLeft = ((note.start_sec - line.start_sec) / lineSpan) * 100;
                      const nWidth = ((note.end_sec - note.start_sec) / lineSpan) * 100;
                      const isCur =
                        isLineActive &&
                        currentTime >= note.start_sec &&
                        currentTime < note.end_sec;
                      const isPast = isLineActive && currentTime >= note.end_sec;
                      return (
                        <JianpuNoteRibbon
                          key={`jp-${idx}-${note.start_sec}`}
                          note={note}
                          leftPct={nLeft}
                          widthPct={nWidth}
                          isCurrent={isCur}
                          isPast={isPast}
                          onSeek={onSeek}
                        />
                      );
                    })}
                  </div>
                ) : (
                  line.jianpu_text && <JianpuRow text={line.jianpu_text} />
                ))}
            </div>
          )}

          {/* Proportional Lyric Layout across Active Vocal Span */}
          {showLyrics && line.kind === "lyric" && line.text && (
            lyricTokens.length > 1 ? (
              <div
                style={{
                  marginLeft: `${spanLeftPct}%`,
                  width: `${spanWidthPct}%`,
                }}
                className="flex flex-wrap items-baseline justify-between gap-x-1.5 gap-y-0.5 text-[15.5px] leading-relaxed"
              >
                {lyricTokens.map((tok, tIdx) => {
                  const tokStart =
                    vocalStart + (tIdx / lyricTokens.length) * activeVocalDur;
                  const tokEnd =
                    vocalStart + ((tIdx + 1) / lyricTokens.length) * activeVocalDur;
                  const isTokCurrent =
                    isLineActive && currentTime >= tokStart && currentTime < tokEnd;
                  const isTokSung = isLineActive && currentTime >= tokEnd;
                  return (
                    <span
                      key={`ltok-${tIdx}`}
                      className={`transition-colors ${
                        isTokCurrent
                          ? "text-burgundy font-semibold"
                          : isTokSung
                            ? "text-ink font-medium"
                            : isLineActive
                              ? "text-ink/80"
                              : "text-ink/85"
                      }`}
                    >
                      {tok}
                    </span>
                  );
                })}
              </div>
            ) : (
              <p
                style={{
                  marginLeft: `${spanLeftPct}%`,
                  width: `${spanWidthPct}%`,
                }}
                className={`text-[15.5px] leading-relaxed tracking-wide transition-colors ${
                  isLineActive ? "text-burgundy font-medium" : "text-ink/85"
                }`}
              >
                {line.text}
              </p>
            )
          )}
        </div>
      );
    }

    if (line.kind === "instrumental") {
      return (
        <div className="space-y-1.5">
          {showChords && line.chords.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              {line.chords.map((ic, idx) => (
                <span
                  key={`${idx}-${ic.chord}`}
                  className="inline-flex items-center gap-1.5"
                >
                  {renderChordButton(ic, `inst-${idx}`, isLineActive)}
                  {idx < line.chords.length - 1 && (
                    <span className="text-stone text-xs select-none" aria-hidden="true">
                      |
                    </span>
                  )}
                </span>
              ))}
            </div>
          )}
          {hasLineJianpu && line.jianpu_text && (
            <JianpuRow text={line.jianpu_text} />
          )}
        </div>
      );
    }

    // Lyric line with Jianpu enabled -> clean 3-tier stack (Chords / Jianpu / Lyrics)
    if (hasLineJianpu && line.jianpu_text) {
      const orderedChords = [...line.chords].sort(
        (a, b) => a.char_index - b.char_index,
      );
      return (
        <div className="space-y-1.5">
          {showChords && orderedChords.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              {orderedChords.map((ic, idx) =>
                renderChordButton(ic, `stack-${idx}`, isLineActive),
              )}
            </div>
          )}
          <JianpuRow text={line.jianpu_text} />
          {showLyrics && line.text && (
            <p className="text-[15px] leading-relaxed text-ink tracking-wide">
              {line.text}
            </p>
          )}
        </div>
      );
    }

    // Standard aligned Chord-over-Lyric pairs
    if (showChords && showLyrics) {
      if (line.chords.length === 0) {
        return (
          <p className="text-[15px] leading-relaxed text-ink tracking-wide">
            {line.text || "\u00A0"}
          </p>
        );
      }

      const ordered = [...line.chords].sort(
        (a, b) => a.char_index - b.char_index,
      );
      const text = line.text;
      const textLen = text.length;
      const pairs: { chord: InlineChordResponse | null; slice: string }[] = [];

      const firstPos = Math.min(Math.max(ordered[0].char_index, 0), textLen);
      if (firstPos > 0) {
        pairs.push({ chord: null, slice: text.slice(0, firstPos) });
      }
      for (let i = 0; i < ordered.length; i += 1) {
        const ic = ordered[i];
        const startPos = Math.min(Math.max(ic.char_index, 0), textLen);
        const endPos =
          i + 1 < ordered.length
            ? Math.min(Math.max(ordered[i + 1].char_index, startPos), textLen)
            : textLen;
        pairs.push({ chord: ic, slice: text.slice(startPos, endPos) });
      }

      return (
        <div className="flex flex-wrap items-end gap-y-2">
          {pairs.map((pair, idx) => (
            <span
              key={idx}
              className="inline-flex flex-col items-start justify-end mr-0.5"
            >
              <span className="mb-1 min-h-[22px] inline-flex items-center">
                {pair.chord ? (
                  renderChordButton(pair.chord, `pair-${idx}`, isLineActive)
                ) : (
                  <span aria-hidden="true">&nbsp;</span>
                )}
              </span>
              <span className="text-[15px] leading-snug text-ink whitespace-pre-wrap">
                {pair.slice || "\u00A0"}
              </span>
            </span>
          ))}
        </div>
      );
    }

    if (showChords && !showLyrics) {
      return (
        <div className="flex flex-wrap items-center gap-1.5">
          {line.chords.map((ic, idx) =>
            renderChordButton(ic, `chords-only-${idx}`, isLineActive),
          )}
        </div>
      );
    }

    if (showLyrics) {
      return (
        <p className="text-[15px] leading-relaxed text-ink tracking-wide">
          {line.text}
        </p>
      );
    }

    return (
      <p className="text-xs italic text-muted">
        已隐藏所有谱面图层，请在上方工具栏重新勾选。
      </p>
    );
  };

  return (
    <div className="mx-auto max-w-4xl px-4 lg:px-8 py-5 pb-12">
      {/* Compact Sheet Toolbar */}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-stone bg-surface px-3.5 py-2 shadow-2xs">
        {/* Layer toggles */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1 text-[11px] font-medium text-muted mr-1">
            <Eye className="h-3.5 w-3.5" aria-hidden="true" />
            图层:
          </span>

          {/* Chord toggle */}
          <button
            type="button"
            aria-pressed={showChords}
            onClick={() => setShowChords((v) => !v)}
            className={`rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors ${
              showChords
                ? "border-burgundy/40 bg-burgundy-tint text-burgundy"
                : "border-stone bg-paper text-muted hover:text-ink"
            }`}
          >
            和弦
          </button>

          {/* Jianpu toggle (hover popover + click to extract when missing on audio songs) */}
          {(() => {
            const isExtractRunning =
              extractJob &&
              (extractJob.status === "queued" || extractJob.status === "running");
            const canExtractInline =
              isAudioSong && !sheet.has_jianpu && Boolean(onTriggerExtractVocals);

            if (!canExtractInline) {
              return (
                <div className="inline-flex items-center gap-1">
                  <button
                    type="button"
                    aria-pressed={showJianpu}
                    disabled={!sheet.has_jianpu}
                    onClick={() => setShowJianpu((v) => !v)}
                    className={`rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors disabled:opacity-40 ${
                      showJianpu && sheet.has_jianpu
                        ? "border-burgundy/40 bg-burgundy-tint text-burgundy"
                        : "border-stone bg-paper text-muted hover:text-ink"
                    }`}
                  >
                    简谱
                  </button>
                  {isAudioSong && sheet.has_jianpu && (
                    <div
                      role="group"
                      aria-label="简谱细节模式"
                      className="inline-flex items-center rounded-full border border-stone bg-paper p-0.5 text-[11px]"
                    >
                      <button
                        type="button"
                        disabled={Boolean(requantizingLevel)}
                        aria-pressed={currentDetailLevel === "clean"}
                        onClick={() => void handleRequantize("clean")}
                        className={`rounded-full px-2 py-0.5 font-medium transition-colors ${
                          currentDetailLevel === "clean"
                            ? "bg-patina text-white"
                            : "text-muted hover:text-ink"
                        }`}
                      >
                        {requantizingLevel === "clean" ? "…" : "精简"}
                      </button>
                      <button
                        type="button"
                        disabled={Boolean(requantizingLevel)}
                        aria-pressed={currentDetailLevel === "detailed"}
                        onClick={() => void handleRequantize("detailed")}
                        className={`rounded-full px-2 py-0.5 font-medium transition-colors ${
                          currentDetailLevel === "detailed"
                            ? "bg-patina text-white"
                            : "text-muted hover:text-ink"
                        }`}
                      >
                        {requantizingLevel === "detailed" ? "…" : "详细"}
                      </button>
                    </div>
                  )}
                </div>
              );
            }

            return (
              <div className="relative group">
                <button
                  type="button"
                  disabled={Boolean(extracting || isExtractRunning)}
                  onClick={() => onTriggerExtractVocals?.()}
                  className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                    isExtractRunning || extracting
                      ? "border-burgundy/40 bg-burgundy-tint text-burgundy cursor-wait"
                      : "border-dashed border-burgundy/55 bg-paper text-burgundy hover:bg-burgundy-tint"
                  }`}
                >
                  {isExtractRunning || extracting ? (
                    <>
                      <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                      <span className="tabular-nums">
                        简谱 {isExtractRunning ? `${extractJob.progress}%` : "…"}
                      </span>
                    </>
                  ) : (
                    <>
                      <Sparkles className="h-3 w-3" aria-hidden="true" />
                      <span>简谱 · 提取</span>
                    </>
                  )}
                </button>

                {/* Hover / focus floating popover (pt-2 keeps hover bridge continuous) */}
                <div
                  className="pointer-events-none opacity-0 group-hover:pointer-events-auto group-hover:opacity-100 group-focus-within:pointer-events-auto group-focus-within:opacity-100 transition-opacity duration-150 absolute left-0 top-full z-30 pt-2 w-64"
                >
                  <div className="rounded-xl border border-stone bg-surface p-3 shadow-lg">
                  {isExtractRunning ? (
                    <div className="space-y-2">
                      <p className="text-xs font-semibold text-burgundy">
                        正在提取人声与简谱…
                      </p>
                      <p className="text-[11px] text-muted">
                        {formatJobStageLabel(extractJob.stage)}
                      </p>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-panel">
                        <div
                          className="h-full bg-burgundy transition-all duration-300"
                          style={{ width: `${extractJob.progress}%` }}
                        />
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-2">
                      <p className="text-xs font-semibold text-ink">
                        尚未提取主旋律简谱
                      </p>
                      <p className="text-[11px] leading-relaxed text-muted">
                        极速入库仅生成和弦与歌词。点击立即在后台分离人声并提取首调简谱，同时解锁「纯伴奏 / 纯人声」音轨。
                      </p>
                      <button
                        type="button"
                        disabled={extracting}
                        onClick={() => onTriggerExtractVocals?.()}
                        className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-burgundy px-2.5 py-1.5 text-xs font-medium text-white hover:bg-burgundy-hover disabled:opacity-50 transition-colors"
                      >
                        <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                        {extracting ? "提交中…" : "提取人声与简谱"}
                      </button>
                    </div>
                  )}
                  </div>
                </div>
              </div>
            );
          })()}

          {/* Lyrics toggle (clicking opens LRC dialog when empty) */}
          <button
            type="button"
            aria-pressed={sheet.has_lyrics ? showLyrics : undefined}
            onClick={() => {
              if (!sheet.has_lyrics) {
                lrcDialogRef.current?.showModal();
              } else {
                setShowLyrics((v) => !v);
              }
            }}
            title={sheet.has_lyrics ? "显示/隐藏歌词" : "点击补录 LRC 歌词"}
            className={`rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors ${
              sheet.has_lyrics && showLyrics
                ? "border-burgundy/40 bg-burgundy-tint text-burgundy"
                : !sheet.has_lyrics
                  ? "border-dashed border-stone bg-paper text-muted hover:border-burgundy/45 hover:text-burgundy"
                  : "border-stone bg-paper text-muted hover:text-ink"
            }`}
          >
            {sheet.has_lyrics ? "歌词" : "歌词 · 补录"}
          </button>

          {isAudioSong && (
            <button
              type="button"
              aria-pressed={autoScroll}
              onClick={() => setAutoScroll((v) => !v)}
              className={`ml-1 inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                autoScroll
                  ? "border-patina/40 bg-patina-tint text-patina"
                  : "border-stone bg-paper text-muted hover:text-ink"
              }`}
            >
              <ScrollText className="h-3 w-3" aria-hidden="true" />
              跟随滚动
            </button>
          )}
        </div>

        {/* Right: Lyric Offset Micro-Control + Edit LRC + Export Dropdown */}
        <div className="flex flex-wrap items-center gap-2">
          {isAudioSong && sheet.has_lyrics && (
            <div
              role="group"
              aria-label="歌词偏移微调"
              className="inline-flex items-center gap-1 rounded-full border border-stone bg-paper px-2 py-0.5 text-[11px]"
            >
              <span className="text-muted">歌词偏移</span>
              <button
                type="button"
                disabled={updatingLyricOffset || currentLyricOffset <= -15}
                onClick={() =>
                  void handleLyricOffsetChange(currentLyricOffset - 0.2)
                }
                title="歌词提前 0.2 秒"
                className="rounded px-1 font-mono text-ink hover:bg-panel hover:text-burgundy disabled:opacity-40 transition-colors"
              >
                -0.2s
              </button>
              <span
                className={`min-w-[3.2rem] text-center font-mono font-medium tabular-nums ${
                  Math.abs(currentLyricOffset) >= 0.005
                    ? "text-burgundy"
                    : "text-muted"
                }`}
              >
                {formatLyricOffset(currentLyricOffset)}
              </span>
              <button
                type="button"
                disabled={updatingLyricOffset || currentLyricOffset >= 15}
                onClick={() =>
                  void handleLyricOffsetChange(currentLyricOffset + 0.2)
                }
                title="歌词延后 0.2 秒"
                className="rounded px-1 font-mono text-ink hover:bg-panel hover:text-burgundy disabled:opacity-40 transition-colors"
              >
                +0.2s
              </button>
              {Math.abs(currentLyricOffset) >= 0.005 && (
                <button
                  type="button"
                  disabled={updatingLyricOffset}
                  onClick={() => void handleLyricOffsetChange(0)}
                  title="重置歌词偏移为 0.0s"
                  aria-label="重置歌词偏移"
                  className="ml-0.5 inline-flex items-center justify-center rounded-full p-0.5 text-muted hover:bg-panel hover:text-burgundy disabled:opacity-40 transition-colors"
                >
                  <RotateCcw className="h-3 w-3" aria-hidden="true" />
                </button>
              )}
            </div>
          )}

          {isAudioSong && (
            <button
              type="button"
              onClick={handleOpenLrcDialog}
              className="inline-flex items-center gap-1 rounded-lg border border-stone bg-paper px-2.5 py-1 text-xs font-medium text-ink hover:border-burgundy hover:text-burgundy transition-colors"
            >
              <Edit3 className="h-3.5 w-3.5" aria-hidden="true" />
              补录/编辑 LRC 歌词
            </button>
          )}

          <div className="relative" ref={exportMenuRef}>
            <button
              type="button"
              aria-expanded={exportOpen}
              aria-haspopup="menu"
              disabled={exporting}
              onClick={() => setExportOpen((v) => !v)}
              className="inline-flex items-center gap-1 rounded-lg border border-stone bg-surface px-2.5 py-1 text-xs font-medium text-ink hover:border-burgundy hover:text-burgundy disabled:opacity-50 transition-colors"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              {exporting ? "导出中…" : "导出谱面"}
            </button>

            {exportOpen && (
              <div
                role="menu"
                aria-label="导出格式选择"
                className="absolute right-0 mt-1.5 w-44 rounded-xl border border-stone bg-surface p-1 shadow-lg z-30"
              >
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handleExport("chordpro")}
                  className="flex w-full items-center justify-between rounded-lg px-3 py-1.5 text-left text-xs text-ink hover:bg-panel"
                >
                  <span>ChordPro</span>
                  <span className="font-mono text-[10px] text-muted">.cho</span>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handleExport("text")}
                  className="flex w-full items-center justify-between rounded-lg px-3 py-1.5 text-left text-xs text-ink hover:bg-panel"
                >
                  <span>纯文本弹唱谱</span>
                  <span className="font-mono text-[10px] text-muted">.txt</span>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handleExport("html")}
                  className="flex w-full items-center justify-between rounded-lg px-3 py-1.5 text-left text-xs text-ink hover:bg-panel"
                >
                  <span>独立网页打印版</span>
                  <span className="font-mono text-[10px] text-muted">.html</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Sheet Header Card (Key / Capo / Jianpu Key Header / Credits) */}
      <div className="mb-4 rounded-2xl border border-stone bg-surface px-5 py-4 shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {sheet.target_key && (
              <span className="inline-flex items-center gap-1 rounded-full bg-panel px-2.5 py-0.5 font-mono font-semibold text-ink">
                <Music2 className="h-3 w-3 text-burgundy" aria-hidden="true" />
                音高调: {sheet.target_key}
              </span>
            )}
            {sheet.capo > 0 && (
              <span className="inline-flex items-center gap-1 rounded-full bg-burgundy-tint px-2.5 py-0.5 font-mono font-semibold text-burgundy">
                Capo {sheet.capo}
                {sheet.play_key ? ` · ${sheet.play_key} 指法` : ""}
              </span>
            )}
            {sheet.has_jianpu && sheet.jianpu_key_header && (
              <span className="inline-flex items-center gap-1 rounded-full border border-patina/30 bg-patina-tint px-2.5 py-0.5 font-mono font-semibold text-patina">
                <Sparkles className="h-3 w-3" aria-hidden="true" />
                首调简谱 {sheet.jianpu_key_header}
              </span>
            )}
            {sheet.tempo_bpm != null && sheet.tempo_bpm > 0 && (
              <span className="inline-flex items-center gap-1 rounded-full bg-panel px-2.5 py-0.5 font-mono font-semibold text-ink tabular-nums">
                ♩={Math.round(sheet.tempo_bpm)} · {sheet.time_signature || "4/4"}
              </span>
            )}
          </div>
          <span className="text-[11px] text-muted">
            悬停或点击任意和弦查看吉他 / 乌克丽丽 / 钢琴指法与试听
          </span>
        </div>

        {sheet.credits.length > 0 && (
          <div className="mt-2.5 flex flex-wrap gap-x-4 gap-y-1 border-t border-stone/60 pt-2 text-[11px] text-muted">
            {sheet.credits.map((credit, idx) => (
              <span key={idx}>{credit}</span>
            ))}
          </div>
        )}
      </div>

      {/* Continuous Non-Card Editorial Score Surface */}
      <div className="rounded-2xl border border-stone/75 bg-surface/95 shadow-2xs overflow-hidden">
        {sheet.lines.length === 0 ? (
          <div className="p-8 text-center text-sm text-muted">
            暂无可展示的曲谱行。
          </div>
        ) : (
          <div className="divide-y divide-stone/45">
            {sheet.lines.map((line, idx) => {
              const isActive = idx === activeLineIndex;
              const lineSpan = Math.max(0.01, line.end_sec - line.start_sec);
              const showPlayhead =
                isActive && isAudioSong && line.end_sec > line.start_sec + 0.05;
              const playheadPct = showPlayhead
                ? Math.max(
                    0,
                    Math.min(100, ((currentTime - line.start_sec) / lineSpan) * 100),
                  )
                : 0;

              return (
                <div
                  key={`${idx}-${line.start_sec}`}
                  ref={isActive ? activeLineRef : undefined}
                  className={`group relative px-4 lg:px-5 py-3 transition-colors ${
                    isActive ? "bg-burgundy/[0.035]" : "hover:bg-paper/70"
                  }`}
                >
                  <div className="flex items-start gap-3">
                    {/* Left Timestamp Gutter */}
                    {isAudioSong && (
                      <button
                        type="button"
                        onClick={() => onSeek(line.start_sec)}
                        aria-label={`从 ${formatDuration(line.start_sec)} 开始播放`}
                        className={`mt-0.5 w-11 shrink-0 rounded py-0.5 text-left font-mono text-[11px] tabular-nums transition-colors ${
                          isActive
                            ? "text-burgundy font-bold"
                            : "text-muted/75 hover:text-ink"
                        }`}
                      >
                        {formatDuration(line.start_sec)}
                      </button>
                    )}

                    {/* Timeline Lane + Playhead Locator */}
                    <div className="relative min-w-0 flex-1 space-y-1">
                      {showPlayhead && (
                        <>
                          {/* Played wash */}
                          <div
                            aria-hidden="true"
                            style={{ width: `${playheadPct}%` }}
                            className="pointer-events-none absolute inset-y-0 left-0 bg-burgundy/[0.05]"
                          />
                          {/* Advancing vertical playhead cursor */}
                          <div
                            aria-hidden="true"
                            style={{ left: `${playheadPct}%` }}
                            className="pointer-events-none absolute -top-1 -bottom-1 z-20 w-[2px] bg-burgundy shadow-[0_0_6px_rgba(114,47,55,0.45)]"
                          >
                            <span className="absolute -top-1 left-1/2 h-2.5 w-2.5 -translate-x-1/2 rotate-45 rounded-[1px] bg-burgundy" />
                          </div>
                        </>
                      )}

                      {(line.label || line.kind === "instrumental") && (
                        <div className="flex items-center gap-1.5">
                          <span
                            className={`inline-flex items-center rounded-sm px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                              line.kind === "instrumental"
                                ? "bg-panel text-muted"
                                : "bg-burgundy-tint text-burgundy"
                            }`}
                          >
                            {line.label || "Instrumental"}
                          </span>
                        </div>
                      )}

                      {renderLineContent(line, isActive)}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Hover / Click Voicing Popover */}
      <ChordVoicingPopover
        chord={popoverState?.chord ?? null}
        anchorRect={popoverState?.rect ?? null}
        pinned={popoverState?.pinned ?? false}
        instrument={preferredInstrument}
        onInstrumentChange={onPreferredInstrumentChange}
        onClose={() => setPopoverState(null)}
        onMouseEnter={cancelHoverClose}
        onMouseLeave={scheduleHoverClose}
        timestampSec={isAudioSong ? popoverState?.timestampSec : null}
        onSeekToChord={isAudioSong ? onSeek : undefined}
      />

      {/* Native Modal Dialog for Editing LRC Lyrics */}
      <dialog
        ref={lrcDialogRef}
        closedby="any"
        aria-labelledby={lrcTitleId}
        className="m-auto w-full max-w-xl rounded-2xl border border-stone bg-surface p-0 text-ink shadow-xl"
      >
        <div className="border-b border-stone px-5 py-3.5 flex items-center justify-between">
          <h1 id={lrcTitleId} className="font-serif text-base font-bold text-ink">
            补录 / 编辑 LRC 歌词
          </h1>
          <button
            type="button"
            onClick={() => lrcDialogRef.current?.close()}
            className="rounded-lg px-2 py-1 text-xs text-muted hover:bg-panel hover:text-ink"
          >
            关闭
          </button>
        </div>

        <div className="p-5 space-y-3">
          <p className="text-xs text-muted">
            粘贴标准 LRC 时间轴歌词（如{" "}
            <code className="rounded bg-panel px-1 py-0.5 font-mono">
              [00:12.40]第一句歌词
            </code>
            ），保存后后端将自动按时间重新对齐和弦与简谱。
          </p>

          <div>
            <label htmlFor={lrcTextareaId} className="visually-hidden">
              LRC 歌词内容
            </label>
            <textarea
              id={lrcTextareaId}
              rows={10}
              autoFocus
              value={lrcDraft}
              onChange={(e) => setLrcDraft(e.target.value)}
              placeholder="[00:12.00]故事的小黄花&#10;[00:16.50]从出生那年就飘着"
              className="w-full rounded-xl border border-stone bg-paper/70 p-3 font-mono text-xs text-ink"
            />
          </div>

          {lrcError && (
            <div
              role="alert"
              className="rounded-lg border border-burgundy/30 bg-burgundy-tint px-3 py-2 text-xs text-burgundy"
            >
              {lrcError}
            </div>
          )}

          <div className="flex items-center justify-end gap-2 pt-1">
            <button
              type="button"
              onClick={() => lrcDialogRef.current?.close()}
              className="rounded-lg border border-stone bg-surface px-3.5 py-1.5 text-xs font-medium text-muted hover:text-ink"
            >
              取消
            </button>
            <button
              type="button"
              disabled={savingLrc}
              onClick={handleSaveLrc}
              className="rounded-lg bg-burgundy px-4 py-1.5 text-xs font-medium text-white hover:bg-burgundy-hover disabled:opacity-50"
            >
              {savingLrc ? "保存对齐中…" : "保存并重新对齐"}
            </button>
          </div>
        </div>
      </dialog>
    </div>
  );
}
