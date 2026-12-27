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
  resolveApiError,
  updateSongLyrics,
  updateSongLyricsOffset,
} from "../api/client";
import type {
  AlignedChordSheetResponse,
  BarlineResponse,
  InlineChordResponse,
  JianpuNoteResponse,
  JobResponse,
  SheetFormat,
  SheetLineResponse,
} from "../api/types";
import { formatDuration, formatJobStageLabel } from "../utils/musicTheory";
import {
  alignLineSyllablesToNotes,
  buildMeasureLockedRows,
  classifyJianpuRhythm,
  computeMeasureGrid,
  layoutSyllablesCollisionSafe,
  type MeasureChordBlock,
  type MeasureRow,
  type SheetLayoutMode,
  type TimedSyllable,
} from "../utils/sheetLayout";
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
  extractingInstrumental?: boolean;
  onTriggerExtractInstrumental?: () => void;
}

const JIANPU_TOKEN_RE = /^([#b]?)([1-7])('+|,+)?([._=])?$/;
const JIANPU_DEGREE_RE = /^([#b]?)([0-7])$/;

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

function ScoopGlyph({
  direction,
  className = "",
}: {
  direction: "up" | "down" | "passing";
  className?: string;
}) {
  return (
    <svg
      viewBox="0 0 12 12"
      fill="none"
      aria-hidden="true"
      className={`h-[11px] w-[11px] shrink-0 ${className}`}
    >
      {direction === "up" && (
        <path
          d="M1.5 9.8 Q 5.2 9.4 9.6 2.6 M6.6 2.8 L9.8 2.2 L10.1 5.4"
          stroke="currentColor"
          strokeWidth="1.75"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      )}
      {direction === "down" && (
        <path
          d="M1.5 2.2 Q 5.2 2.6 9.6 9.4 M6.6 9.2 L9.8 9.8 L10.1 6.6"
          stroke="currentColor"
          strokeWidth="1.75"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      )}
      {direction === "passing" && (
        <path
          d="M1.5 6 L9.8 6 M7.0 3.1 L10.0 6 L7.0 8.9"
          stroke="currentColor"
          strokeWidth="1.75"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      )}
    </svg>
  );
}

function JianpuNoteRibbon({
  note,
  leftPct,
  widthPct,
  maxWidthPct,
  isCurrent,
  isPast,
  onSeek,
  variant = "vocal",
  topClass = "top-0.5 bottom-0.5",
  showVocalNuance = false,
}: {
  note: JianpuNoteResponse;
  leftPct: number;
  widthPct: number;
  maxWidthPct?: number;
  isCurrent: boolean;
  isPast: boolean;
  onSeek: (sec: number) => void;
  variant?: "vocal" | "instrumental" | "fill" | "bass";
  topClass?: string;
  showVocalNuance?: boolean;
}) {
  const isVocalStyleApproach =
    variant === "vocal" &&
    (note.style_tag === "scoop" || note.style_tag === "passing");
  const isVocalOnsetDrift =
    variant === "vocal" &&
    (note.style_tag === "flat_onset" || note.style_tag === "sharp_onset");
  const isDownwardScoop =
    note.style_tag === "sharp_onset" || Boolean(note.hint?.includes("下行"));
  const scoopDirection: "up" | "down" | "passing" =
    note.style_tag === "passing"
      ? "passing"
      : isDownwardScoop
        ? "down"
        : "up";

  // Default reading view displays the resolved target backbone degree (e.g. 5 / 3)
  // while keeping a prominent slide cue; reveal raw chromatic degree (#4 / #2) only
  // when the user enables the "唱腔细节" toggle.
  const showTargetAsMain =
    isVocalStyleApproach && !showVocalNuance && Boolean(note.target_degree);
  const displayDegree = showTargetAsMain
    ? (note.target_degree as string)
    : note.degree;
  const displayOctaveShift = showTargetAsMain
    ? note.degree.trim() === "7" && note.target_degree?.trim() === "1"
      ? note.octave_shift + 1
      : note.degree.trim() === "1" && note.target_degree?.trim() === "7"
        ? note.octave_shift - 1
        : note.octave_shift
    : note.octave_shift;

  const { hi, lo } = formatOctaveDots(displayOctaveShift);
  const rhythm = classifyJianpuRhythm(note.beats);
  const durSec = Math.max(0, note.end_sec - note.start_sec);
  const beatsLabel = Number(note.beats.toFixed(2)).toString();
  const degreeMatch = JIANPU_DEGREE_RE.exec(displayDegree.trim());
  const accidental = degreeMatch?.[1] ?? "";
  const digit = degreeMatch?.[2] ?? displayDegree;
  // Clip left & right overhangs against the visible [0, 100]% lane bounds AND
  // optionally cap against the next note's start so adjacent narrow notes never overlap.
  const visibleLeft = Math.max(0, Math.min(leftPct, 97.5));
  const visibleRight = Math.min(100, leftPct + widthPct);
  const availWidth = Math.max(0, Math.min(visibleRight - visibleLeft, 100 - visibleLeft));
  const cappedMax =
    maxWidthPct !== undefined ? Math.max(1.2, Math.min(100 - visibleLeft, maxWidthPct)) : 100 - visibleLeft;
  const clampedWidth = Math.min(cappedMax, Math.max(2.6, availWidth));
  const isNarrow = clampedWidth < 4.5;
  // Low-octave dots sit directly beneath the digit; underline bar(s) sit BELOW the low dots.
  const underlineBottomClass =
    rhythm.underline === 2
      ? lo >= 2
        ? "-bottom-[13px]"
        : lo === 1
          ? "-bottom-[9.5px]"
          : "-bottom-[5.5px]"
      : lo >= 2
        ? "-bottom-[10.5px]"
        : lo === 1
          ? "-bottom-[7px]"
          : "-bottom-[3px]";

  const approachArrow =
    note.style_tag === "passing"
      ? "→"
      : isDownwardScoop
        ? "↘"
        : "↗";
  const showLeftSlideCue =
    (showTargetAsMain || isVocalOnsetDrift) && !isCurrent;
  // Never let the inline scoop arrow push the actual Jianpu digit out of narrow ribbons;
  // on narrow notes (< 5.2%), the amber left border + tooltip carry the cue cleanly.
  const showInlineLeftGlyph =
    (showTargetAsMain || isVocalOnsetDrift) && clampedWidth >= 5.2;
  const showNuanceApproachDetail = isVocalStyleApproach && showVocalNuance;
  const hasCentsLabel =
    isVocalOnsetDrift &&
    showVocalNuance &&
    typeof note.cents_offset === "number" &&
    clampedWidth >= 5.5;
  const centsLabel =
    typeof note.cents_offset === "number"
      ? `${note.cents_offset > 0 ? "+" : ""}${note.cents_offset}¢`
      : "";

  const colorClasses =
    variant === "instrumental"
      ? isCurrent
        ? "border-l-2 bg-[#B37422] text-white border-[#B37422] font-bold z-10 shadow-2xs"
        : isPast
          ? "border-l-2 bg-[#B37422]/25 text-[#B37422] border-[#B37422]/70"
          : "border-l-2 bg-[#B37422]/12 text-[#B37422]/90 border-[#B37422]/40 hover:bg-[#B37422]/25"
      : variant === "fill"
        ? isCurrent
          ? "border bg-[#B37422] text-white border-[#B37422] font-bold z-10 shadow-2xs"
          : isPast
            ? "border border-dashed bg-[#B37422]/20 text-[#B37422] border-[#B37422]/70"
            : "border border-dashed bg-[#B37422]/10 text-[#B37422]/90 border-[#B37422]/55 hover:bg-[#B37422]/20"
        : variant === "bass"
          ? isCurrent
            ? "border-l-2 bg-[#3B536E] text-white border-[#3B536E] font-bold z-10 shadow-2xs"
            : isPast
              ? "border-l-2 bg-[#3B536E]/25 text-[#3B536E] border-[#3B536E]/70"
              : "border-l-2 bg-[#3B536E]/12 text-[#3B536E]/90 border-[#3B536E]/40 hover:bg-[#3B536E]/25"
          : showNuanceApproachDetail
            ? isCurrent
              ? "border-l-2 bg-patina text-white border-patina font-bold z-10 shadow-2xs"
              : isPast
                ? "border-[1.5px] border-dashed bg-patina/20 text-patina border-patina/80"
                : "border-[1.5px] border-dashed bg-patina/[0.10] text-patina border-patina/75 hover:bg-patina/18"
            : showLeftSlideCue
              ? isPast
                ? "border-l-[2.5px] bg-patina/25 text-patina border-l-[#B37422]/90"
                : "border-l-[2.5px] bg-patina/12 text-patina/95 border-l-[#B37422]/85 hover:bg-patina/25"
              : isCurrent
                ? "border-l-2 bg-patina text-white border-patina font-bold z-10 shadow-2xs"
                : isPast
                  ? "border-l-2 bg-patina/25 text-patina border-patina/70"
                  : "border-l-2 bg-patina/12 text-patina/90 border-patina/40 hover:bg-patina/25";

  const rolePrefix =
    variant === "instrumental"
      ? "乐器"
      : variant === "fill"
        ? "加花"
        : variant === "bass"
          ? "贝斯"
          : "人声";
  const hintPart = showTargetAsMain
    ? `（原唱 ${note.degree}${note.hint ? ` · ${note.hint}` : ""}）`
    : note.hint
      ? ` · ${note.hint}`
      : "";

  return (
    <button
      type="button"
      onClick={(e) => {
        e.stopPropagation();
        onSeek(note.start_sec);
      }}
      title={`${rolePrefix} ${displayDegree}${hintPart} · ${rhythm.label} (${beatsLabel}拍 · ${durSec.toFixed(2)}s)`}
      style={{
        left: `${visibleLeft}%`,
        width: `${clampedWidth}%`,
      }}
      className={`absolute ${topClass} flex items-center rounded-sm font-mono text-xs tabular-nums overflow-hidden transition-colors ${
        isNarrow ? "justify-center px-0.5 gap-0" : "px-1 gap-0.5 text-left"
      } ${colorClasses}`}
    >
      {/* Prominent scoop/slide glyph preceding the resolved target note or onset-drift note */}
      {showInlineLeftGlyph && (
        <ScoopGlyph
          direction={scoopDirection}
          className={
            isCurrent
              ? "text-white/95"
              : "text-[#B37422]"
          }
        />
      )}

      {/* Traditional printed Jianpu note symbol: hi-dots -> digit -> lo-dots -> underline(s) */}
      <span className="inline-flex items-center shrink-0 leading-none">
        {accidental && (
          <span className="mr-[0.5px] -translate-y-[3px] text-[9px] font-semibold leading-none">
            {accidental}
          </span>
        )}
        <span className="relative inline-flex flex-col items-center justify-center leading-none">
          {hi > 0 && (
            <span
              aria-hidden="true"
              className={`absolute left-1/2 -translate-x-1/2 flex flex-col items-center gap-[1.5px] ${
                hi >= 2 ? "-top-[8px]" : "-top-[4.5px]"
              }`}
            >
              {Array.from({ length: hi }).map((_, i) => (
                <span
                  key={i}
                  className="block h-[2.5px] w-[2.5px] rounded-full bg-current"
                />
              ))}
            </span>
          )}
          <span className="text-[12.5px] font-bold leading-none">{digit}</span>
          {lo > 0 && (
            <span
              aria-hidden="true"
              className={`absolute left-1/2 -translate-x-1/2 flex flex-col items-center gap-[1.5px] ${
                lo >= 2 ? "-bottom-[8px]" : "-bottom-[4.5px]"
              }`}
            >
              {Array.from({ length: lo }).map((_, i) => (
                <span
                  key={i}
                  className="block h-[2.5px] w-[2.5px] rounded-full bg-current"
                />
              ))}
            </span>
          )}
          {rhythm.underline === 1 && (
            <span
              aria-hidden="true"
              className={`absolute left-[-1px] right-[-1px] h-[1.5px] rounded-full bg-current ${underlineBottomClass}`}
            />
          )}
          {rhythm.underline === 2 && (
            <span
              aria-hidden="true"
              className={`absolute left-[-1px] right-[-1px] flex flex-col gap-[1.5px] ${underlineBottomClass}`}
            >
              <span className="block h-[1.25px] w-full rounded-full bg-current" />
              <span className="block h-[1.25px] w-full rounded-full bg-current" />
            </span>
          )}
        </span>
        {rhythm.dotted && (
          <span
            aria-hidden="true"
            className="ml-[2px] -translate-y-[0.5px] text-[11px] font-bold leading-none"
          >
            •
          </span>
        )}
      </span>

      {/* Extension dashes: 1 dash = 1 beat */}
      {rhythm.dashes > 0 && (
        <span
          aria-hidden="true"
          className="ml-1 flex min-w-0 flex-1 items-center gap-1.5 overflow-hidden text-[11px] font-semibold leading-none opacity-70"
        >
          {Array.from({ length: rhythm.dashes }).map((_, i) => (
            <span key={i}>-</span>
          ))}
        </span>
      )}

      {/* Vocal nuance details (shown only when "唱腔细节" view toggle is enabled) */}
      {showNuanceApproachDetail && note.target_degree && clampedWidth >= 4.2 && (
        <span
          aria-hidden="true"
          className={`ml-auto inline-flex shrink-0 items-center gap-0.5 text-[9.5px] font-semibold leading-none ${
            isCurrent ? "text-white/95" : "text-[#B37422]"
          }`}
        >
          {approachArrow}
          {note.target_degree}
        </span>
      )}
      {hasCentsLabel && (
        <span
          aria-hidden="true"
          className={`ml-auto shrink-0 text-[8.5px] font-semibold leading-none tabular-nums ${
            isCurrent ? "text-white/90" : "text-[#B37422]/90"
          }`}
        >
          {centsLabel}
        </span>
      )}
    </button>
  );
}

function JianpuRow({
  text,
  variant = "vocal",
  trackLabel,
}: {
  text: string;
  variant?: "vocal" | "instrumental";
  trackLabel?: string;
}) {
  const tokens = useMemo(() => text.trim().split(/\s+/).filter(Boolean), [text]);
  const isInst = variant === "instrumental";
  return (
    <div
      className={`flex flex-wrap items-center gap-x-2 gap-y-1 font-mono text-sm tabular-nums py-0.5 ${
        isInst ? "text-[#B37422]" : "text-patina"
      }`}
    >
      <span
        aria-hidden={!trackLabel}
        className={`inline-flex items-center justify-center rounded px-1.5 h-5 text-[10px] font-bold ${
          isInst
            ? "bg-[#FDF4E6] text-[#B37422]"
            : "bg-patina-tint text-patina"
        }`}
      >
        {trackLabel ?? "♪"}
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
  extractingInstrumental = false,
  onTriggerExtractInstrumental,
}: ChordSheetViewProps) {
  const [showChords, setShowChords] = useState(true);
  const [showLeadJianpu, setShowLeadJianpu] = useState(true);
  const [showFillJianpu, setShowFillJianpu] = useState(true);
  const [showVocalNuance, setShowVocalNuance] = useState(false);
  const [showBassJianpu, setShowBassJianpu] = useState(false);
  const [showLyrics, setShowLyrics] = useState(true);
  const [autoScroll, setAutoScroll] = useState(true);
  const [layoutMode, setLayoutMode] = useState<SheetLayoutMode>("phrase");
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
  const scoreSurfaceRef = useRef<HTMLDivElement | null>(null);
  const [laneWidthPx, setLaneWidthPx] = useState(680);

  // Measure horizontal lane width for collision-safe syllable snapping
  useEffect(() => {
    const el = scoreSurfaceRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const updateWidth = (width: number) => {
      const gutterReserve = isAudioSong ? 96 : 40;
      setLaneWidthPx(Math.max(260, Math.round(width - gutterReserve)));
    };
    updateWidth(el.clientWidth);
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        updateWidth(entry.contentRect.width);
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [isAudioSong]);

  // Reset per-song local UI state when switching songs
  useEffect(() => {
    setLrcDraft("");
    setLrcError(null);
    setPopoverState(null);
    setExportOpen(false);
    lastScrolledIdxRef.current = -1;
  }, [songId]);

  const canUseMeasureLayout =
    isAudioSong && Boolean(sheet?.tempo_bpm && sheet.tempo_bpm > 0);
  const effectiveLayoutMode: SheetLayoutMode = canUseMeasureLayout
    ? layoutMode
    : "phrase";

  const measureRows = useMemo<MeasureRow[]>(() => {
    if (!sheet || effectiveLayoutMode === "phrase") return [];
    return buildMeasureLockedRows(
      sheet,
      effectiveLayoutMode === "2bars" ? 2 : 4,
    );
  }, [sheet, effectiveLayoutMode]);

  // Determine active line index from currentTime (phrase mode)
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

  // Determine active measure row index from currentTime (measure-locked modes)
  const activeMeasureRowIndex = useMemo(() => {
    if (!isAudioSong || measureRows.length === 0) return -1;
    for (let i = 0; i < measureRows.length; i += 1) {
      const row = measureRows[i];
      const lowerBound = row.rowIndex === 0 ? Math.min(0, row.startSec) : row.startSec;
      if (currentTime >= lowerBound && currentTime < row.endSec) {
        return i;
      }
    }
    return -1;
  }, [isAudioSong, measureRows, currentTime]);

  const activeScrollTargetIdx =
    effectiveLayoutMode === "phrase" ? activeLineIndex : activeMeasureRowIndex;

  // Determine active chord timestamp
  const activeChordTimestamp = useMemo(() => {
    if (!sheet) return null;
    if (effectiveLayoutMode !== "phrase") {
      if (activeMeasureRowIndex < 0) return null;
      const row = measureRows[activeMeasureRowIndex];
      if (!row || row.chords.length === 0) return null;
      let currentTs: number | null = null;
      for (const blk of row.chords) {
        if (blk.startSec <= currentTime + 0.05) {
          currentTs = blk.ic.timestamp_sec;
        }
      }
      return currentTs ?? row.chords[0].ic.timestamp_sec;
    }

    if (activeLineIndex < 0) return null;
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
  }, [
    sheet,
    effectiveLayoutMode,
    activeMeasureRowIndex,
    measureRows,
    activeLineIndex,
    currentTime,
  ]);

  // Auto-scroll active line/measure row into view when playing
  useEffect(() => {
    if (!autoScroll || !isPlaying || activeScrollTargetIdx < 0) return;
    if (lastScrolledIdxRef.current === activeScrollTargetIdx) return;
    lastScrolledIdxRef.current = activeScrollTargetIdx;
    const node = activeLineRef.current;
    if (!node) return;
    const reduced = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;
    node.scrollIntoView({
      behavior: reduced ? "auto" : "smooth",
      block: "center",
    });
  }, [autoScroll, isPlaying, activeScrollTargetIdx]);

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

  const hasLeadJianpu = Boolean(
    sheet.has_jianpu ||
      sheet.has_instrumental_jianpu ||
      sheet.lines.some((l) => (l.lead_jianpu_notes?.length ?? 0) > 0),
  );
  const hasFillJianpu = Boolean(
    sheet.has_fill_jianpu ||
      sheet.lines.some((l) => (l.fill_jianpu_notes?.length ?? 0) > 0),
  );
  const hasVocalNuance = sheet.lines.some(
    (l) =>
      (l.lead_jianpu_notes?.some((n) => Boolean(n.style_tag)) ?? false) ||
      (l.jianpu_notes?.some((n) => Boolean(n.style_tag)) ?? false),
  );
  const hasBassJianpu = Boolean(
    sheet.has_bass_jianpu ||
      sheet.lines.some((l) => (l.bass_jianpu_notes?.length ?? 0) > 0),
  );
  const hasInstrumentalLayer = Boolean(
    sheet.has_instrumental_jianpu ||
      sheet.has_bass_jianpu ||
      sheet.has_chord_textures ||
      (sheet.instrumental_note_count ?? 0) > 0,
  );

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
        className={`shrink-0 inline-flex items-center rounded-md px-1.5 py-0.5 font-mono text-xs font-bold leading-none transition-colors ${
          isActiveChord
            ? "bg-burgundy text-white shadow-2xs"
            : "bg-burgundy-tint/85 text-burgundy hover:bg-burgundy hover:text-white"
        }`}
      >
        {ic.chord}
      </button>
    );
  };

  const renderTimelineRow = ({
    startSec,
    endSec,
    chordBlocks,
    leadJianpuNotes,
    fillJianpuNotes,
    bassJianpuNotes,
    jianpuText,
    instrumentalJianpuText,
    syllables,
    existingBarlines,
    isActive,
    forceShowGrid,
    isInstrumentalLine = false,
  }: {
    startSec: number;
    endSec: number;
    chordBlocks: MeasureChordBlock[];
    leadJianpuNotes: JianpuNoteResponse[];
    fillJianpuNotes: JianpuNoteResponse[];
    bassJianpuNotes: JianpuNoteResponse[];
    jianpuText: string | null;
    instrumentalJianpuText: string | null;
    syllables: TimedSyllable[];
    existingBarlines?: BarlineResponse[];
    isActive: boolean;
    forceShowGrid: boolean;
    isInstrumentalLine?: boolean;
  }) => {
    const rowSpan = Math.max(0.01, endSec - startSec);
    const grid = computeMeasureGrid(
      startSec,
      endSec,
      sheet.tempo_bpm,
      sheet.beat_offset_sec,
      sheet.time_signature,
      existingBarlines,
    );
    const visibleFillNotes = showFillJianpu ? fillJianpuNotes : [];
    const hasLineLeadJianpu =
      showLeadJianpu &&
      (leadJianpuNotes.length > 0 ||
        visibleFillNotes.length > 0 ||
        Boolean(jianpuText) ||
        Boolean(instrumentalJianpuText));
    const showChordLane =
      showChords && (chordBlocks.length > 0 || forceShowGrid);
    const showLeadLane =
      showLeadJianpu &&
      (leadJianpuNotes.length > 0 ||
        visibleFillNotes.length > 0 ||
        Boolean(jianpuText) ||
        Boolean(instrumentalJianpuText) ||
        (forceShowGrid && hasLeadJianpu));
    const showBassLane =
      showBassJianpu &&
      (bassJianpuNotes.length > 0 || (forceShowGrid && hasBassJianpu));
    const showTimelineLanes = showChordLane || showLeadLane;

    const { placed: placedSyllables, overflowed: syllablesOverflowed } =
      showLyrics && syllables.length > 0
        ? layoutSyllablesCollisionSafe(
            syllables,
            startSec,
            endSec,
            laneWidthPx,
          )
        : { placed: [], overflowed: false };

    const renderUnifiedLeadTrack = () => {
      const hasInstRelay =
        isInstrumentalLine ||
        (leadJianpuNotes.length > 0 &&
          leadJianpuNotes.every((n) => n.source === "instrumental"));
      const laneHeightClass = hasInstRelay ? "h-[50px]" : "h-11";
      const topClass = hasInstRelay
        ? "top-4 bottom-0.5"
        : "top-0.5 bottom-0.5";
      const trackTag = hasInstRelay ? (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute left-1 top-0.5 z-20 rounded-sm border border-[#B37422]/30 bg-[#FDF4E6]/95 px-1 py-[1px] text-[9px] font-semibold leading-none text-[#B37422]"
        >
          乐器
        </span>
      ) : null;

      if (leadJianpuNotes.length > 0 || visibleFillNotes.length > 0) {
        const sortedFills = [...visibleFillNotes].sort(
          (a, b) => a.start_sec - b.start_sec,
        );
        return (
          <div
            className={`relative z-[5] ${laneHeightClass} w-full border-y border-stone/35 bg-paper/35`}
          >
            {trackTag}
            {leadJianpuNotes.map((note, idx) => {
              const nLeft = ((note.start_sec - startSec) / rowSpan) * 100;
              const nWidth = ((note.end_sec - note.start_sec) / rowSpan) * 100;
              const nextNote = leadJianpuNotes[idx + 1];
              const nextStartLeft = nextNote
                ? ((nextNote.start_sec - startSec) / rowSpan) * 100
                : undefined;
              const visLeft = Math.max(0, Math.min(nLeft, 97.5));
              const maxW =
                nextStartLeft !== undefined && nextStartLeft > visLeft
                  ? Math.max(1.2, nextStartLeft - visLeft - 0.15)
                  : undefined;
              const isCur =
                isActive &&
                currentTime >= note.start_sec &&
                currentTime < note.end_sec;
              const isPast = isActive && currentTime >= note.end_sec;
              const variant =
                note.source === "instrumental" ? "instrumental" : "vocal";
              return (
                <JianpuNoteRibbon
                  key={`lead-jp-${idx}-${note.start_sec}`}
                  note={note}
                  leftPct={nLeft}
                  widthPct={nWidth}
                  maxWidthPct={maxW}
                  isCurrent={isCur}
                  isPast={isPast}
                  onSeek={onSeek}
                  variant={variant}
                  topClass={topClass}
                  showVocalNuance={showVocalNuance}
                />
              );
            })}
            {sortedFills.map((note, idx) => {
              const nLeft = ((note.start_sec - startSec) / rowSpan) * 100;
              const nWidth = ((note.end_sec - note.start_sec) / rowSpan) * 100;
              const isCur =
                isActive &&
                currentTime >= note.start_sec &&
                currentTime < note.end_sec;
              const isPast = isActive && currentTime >= note.end_sec;
              const isFillGroupStart =
                idx === 0 ||
                note.start_sec - sortedFills[idx - 1].end_sec > 0.45;
              return (
                <span key={`fill-jp-${idx}-${note.start_sec}`}>
                  {isFillGroupStart && (
                    <span
                      aria-hidden="true"
                      style={{ left: `${Math.max(0, Math.min(nLeft, 95))}%` }}
                      className="pointer-events-none absolute -top-2 z-20 rounded border border-[#B37422]/45 bg-[#FDF4E6] px-1 py-[0.5px] font-mono text-[8px] font-bold uppercase leading-none text-[#B37422]"
                    >
                      Fill
                    </span>
                  )}
                  <JianpuNoteRibbon
                    note={note}
                    leftPct={nLeft}
                    widthPct={nWidth}
                    isCurrent={isCur}
                    isPast={isPast}
                    onSeek={onSeek}
                    variant="fill"
                    topClass={topClass}
                  />
                </span>
              );
            })}
          </div>
        );
      }

      const fallbackText = isInstrumentalLine
        ? instrumentalJianpuText
        : jianpuText;
      if (fallbackText) {
        return (
          <div className="relative z-[5]">
            <JianpuRow
              text={fallbackText}
              variant={hasInstRelay ? "instrumental" : "vocal"}
              trackLabel={hasInstRelay ? "乐器" : undefined}
            />
          </div>
        );
      }

      return (
        <div
          className={`relative z-[5] ${laneHeightClass} w-full border-y border-stone/35 bg-paper/25`}
        >
          {trackTag}
        </div>
      );
    };

    const renderBassTrack = () => (
      <div className="relative z-[5] h-[50px] w-full border-y border-stone/35 bg-[#EBF0F5]/30">
        {/* Subtle measure bands & barlines aligned with upper lanes */}
        {(grid.bands.length > 0 || grid.barlines.length > 0) && (
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 z-0 overflow-hidden"
          >
            {grid.bands.map((band) =>
              band.isEven ? (
                <div
                  key={`bass-band-${band.barNumber}`}
                  style={{
                    left: `${band.leftPct}%`,
                    width: `${band.widthPct}%`,
                  }}
                  className="absolute inset-y-0 bg-stone/18"
                />
              ) : null,
            )}
            {grid.barlines.map((bar) => (
              <div
                key={`bass-bar-${bar.barNumber}-${bar.timeSec.toFixed(3)}`}
                style={{ left: `${bar.pct}%` }}
                className="absolute inset-y-0 w-[1px] bg-ink/25"
              />
            ))}
          </div>
        )}
        <span
          aria-hidden="true"
          className="pointer-events-none absolute left-1 top-0.5 z-20 rounded-sm border border-[#3B536E]/30 bg-[#EBF0F5]/95 px-1 py-[1px] text-[9px] font-semibold leading-none text-[#3B536E]"
        >
          贝斯
        </span>
        {bassJianpuNotes.map((note, idx) => {
          const nLeft = ((note.start_sec - startSec) / rowSpan) * 100;
          const nWidth = ((note.end_sec - note.start_sec) / rowSpan) * 100;
          const isCur =
            isActive &&
            currentTime >= note.start_sec &&
            currentTime < note.end_sec;
          const isPast = isActive && currentTime >= note.end_sec;
          return (
            <JianpuNoteRibbon
              key={`bass-jp-${idx}-${note.start_sec}`}
              note={note}
              leftPct={nLeft}
              widthPct={nWidth}
              isCurrent={isCur}
              isPast={isPast}
              onSeek={onSeek}
              variant="bass"
              topClass="top-4 bottom-0.5"
            />
          );
        })}
      </div>
    );

    return (
      <div
        className={`relative space-y-1.5 select-none ${
          grid.barlines.length > 0 && showTimelineLanes
            ? "pt-4 pb-0.5"
            : "py-0.5"
        }`}
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          if (rect.width <= 0) return;
          const ratio = Math.max(
            0,
            Math.min(1, (e.clientX - rect.left) / rect.width),
          );
          onSeek(Math.max(0, startSec + ratio * rowSpan));
        }}
      >
        {/* Chord + Jianpu Timeline Lanes with Measure Shading, Barlines & Beat Ticks */}
        {showTimelineLanes && (
          <div className="relative space-y-1.5">
            {/* Alternating Even/Odd Measure Bands */}
            {(grid.bands.length > 0 || startSec < 0) && (
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 z-0 overflow-hidden rounded-sm"
              >
                {grid.bands.map((band) =>
                  band.isEven ? (
                    <div
                      key={`band-${band.barNumber}`}
                      style={{
                        left: `${band.leftPct}%`,
                        width: `${band.widthPct}%`,
                      }}
                      className="absolute inset-y-0 bg-stone/22"
                    />
                  ) : null,
                )}
                {startSec < 0 && (
                  <div
                    style={{
                      left: "0%",
                      width: `${Math.min(100, (-startSec / rowSpan) * 100)}%`,
                    }}
                    className="absolute inset-y-0 bg-panel/75"
                  />
                )}
              </div>
            )}

            {/* Crisp 1.5px Barlines, Top Measure Tags, and Quarter-Beat Ticks */}
            {(grid.barlines.length > 0 || grid.beatTicks.length > 0) && (
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 z-10 overflow-visible"
              >
                {grid.beatTicks.map((tBeat, bIdx) => {
                  const tickPct = ((tBeat - startSec) / rowSpan) * 100;
                  if (tickPct <= 0.5 || tickPct >= 99.5) return null;
                  return (
                    <div
                      key={`bt-${bIdx}`}
                      style={{ left: `${tickPct}%` }}
                      className="absolute top-0.5 bottom-0.5 w-px border-l border-dashed border-stone/75 opacity-75"
                    />
                  );
                })}
                {grid.barlines.map((bar) => {
                  const isRightEdge = bar.pct >= 99.2;
                  const isLeftEdge = bar.pct <= 0.8;
                  return (
                    <div
                      key={`bar-${bar.barNumber}-${bar.timeSec.toFixed(3)}`}
                      style={{ left: `${bar.pct}%` }}
                      className="absolute inset-y-0 w-[1.5px] bg-ink/35"
                    >
                      {!isRightEdge && (
                        <span
                          className={`absolute -top-4 font-mono text-[9.5px] font-semibold leading-none text-muted tabular-nums ${
                            bar.pct > 94
                              ? "-translate-x-full pr-0.5"
                              : isLeftEdge
                                ? "pl-0.5"
                                : "pl-1"
                          }`}
                        >
                          M{bar.barNumber}
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {/* Proportional Chord Duration Lane */}
            {showChordLane && (
              <div className="relative z-[5] h-7 w-full">
                {chordBlocks.map((block, idx) => {
                  const isCur =
                    isActive &&
                    currentTime >= block.startSec &&
                    currentTime < block.endSec;
                  const isPast = isActive && currentTime >= block.endSec;
                  return (
                    <div
                      key={`cblk-${idx}-${block.ic.chord}-${block.startSec.toFixed(2)}`}
                      style={{
                        left: `${Math.max(0, Math.min(block.leftPct, 98))}%`,
                        width: `${Math.max(
                          4,
                          Math.min(
                            block.widthPct,
                            100 - Math.max(0, block.leftPct),
                          ),
                        )}%`,
                      }}
                      className={`absolute top-0 bottom-0 flex items-center gap-1 rounded-sm border-l-2 pl-1 pr-0.5 overflow-hidden transition-colors ${
                        isCur
                          ? "bg-burgundy/12 border-burgundy"
                          : isPast
                            ? "bg-burgundy/5 border-burgundy/40"
                            : block.isContinuation
                              ? "bg-panel/30 border-stone/70 opacity-85 hover:bg-burgundy/8"
                              : "bg-panel/45 border-stone hover:bg-burgundy/8"
                      }`}
                    >
                      {renderChordButton(block.ic, `tl-${idx}`, isActive)}
                      {block.ic.texture_label && block.widthPct >= 9 && (
                        <span
                          title={
                            block.ic.texture_detail ?? block.ic.texture_label
                          }
                          className={`min-w-0 truncate rounded border border-burgundy/15 bg-panel/90 px-1 py-[1px] text-[9.5px] font-medium leading-none text-muted ${
                            block.isContinuation ? "opacity-80" : ""
                          }`}
                        >
                          {block.ic.texture_label}
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {/* Unified Auto-Relay Lead Melody Jianpu Lane (Vocal + Instrumental + Inline Gap Fills) */}
            {showLeadLane && renderUnifiedLeadTrack()}
          </div>
        )}

        {/* Note-Anchored Lyric Syllables with Collision-Safe Alignment */}
        {showLyrics && placedSyllables.length > 0 && (
          syllablesOverflowed ? (
            <div className="flex flex-wrap items-baseline gap-x-1.5 gap-y-0.5 text-[15.5px] leading-relaxed">
              {placedSyllables.map((syl, sIdx) => {
                const isSylCurrent =
                  isActive &&
                  currentTime >= syl.startSec &&
                  currentTime < syl.endSec;
                const isSylSung = isActive && currentTime >= syl.endSec;
                return (
                  <span
                    key={`lsyl-${sIdx}`}
                    className={`transition-colors ${
                      isSylCurrent
                        ? "text-burgundy font-semibold"
                        : isSylSung
                          ? "text-ink font-medium"
                          : isActive
                            ? "text-ink/80"
                            : "text-ink/85"
                    }`}
                  >
                    {syl.text}
                  </span>
                );
              })}
            </div>
          ) : (
            <div className="relative min-h-[1.75rem] w-full text-[15.5px] leading-relaxed">
              {placedSyllables.map((syl, sIdx) => {
                const isSylCurrent =
                  isActive &&
                  currentTime >= syl.startSec &&
                  currentTime < syl.endSec;
                const isSylSung = isActive && currentTime >= syl.endSec;
                return (
                  <span
                    key={`lsyl-${sIdx}`}
                    style={{ left: `${syl.leftPct}%` }}
                    className={`absolute top-0 whitespace-nowrap transition-colors ${
                      isSylCurrent
                        ? "text-burgundy font-semibold"
                        : isSylSung
                          ? "text-ink font-medium"
                          : isActive
                            ? "text-ink/80"
                            : "text-ink/85"
                    }`}
                  >
                    {syl.text}
                  </span>
                );
              })}
            </div>
          )
        )}

        {/* Optional Default-OFF Bassline Jianpu Lane Below Lyrics */}
        {showBassLane && renderBassTrack()}

        {!showTimelineLanes &&
          !showBassLane &&
          (!showLyrics || placedSyllables.length === 0) &&
          !hasLineLeadJianpu && (
            <p className="text-xs italic text-muted/75">
              {forceShowGrid ? "（空小节）" : "已隐藏当前图层。"}
            </p>
          )}
      </div>
    );
  };

  const renderLineContent = (
    line: SheetLineResponse,
    isLineActive: boolean,
  ) => {
    const lineSpan = Math.max(0.01, line.end_sec - line.start_sec);
    const hasTimedSpan = isAudioSong && line.end_sec > line.start_sec + 0.05;
    const timedLeadJianpu =
      line.lead_jianpu_notes ??
      (line.kind === "lyric"
        ? (line.jianpu_notes ?? []).map((n) => ({
            ...n,
            source: "vocal" as const,
          }))
        : (line.instrumental_jianpu_notes ?? []).map((n) => ({
            ...n,
            source: "instrumental" as const,
          })));
    const timedFillJianpu = line.fill_jianpu_notes ?? [];
    const timedBassJianpu = line.bass_jianpu_notes ?? [];
    const hasLineVocalJianpu =
      showLeadJianpu &&
      (timedLeadJianpu.length > 0 || Boolean(line.jianpu_text));
    const hasLineInstJianpu =
      showLeadJianpu && Boolean(line.instrumental_jianpu_text);

    // Continuous proportional timeline lanes for audio-backed songs
    if (hasTimedSpan) {
      const orderedChords = [...line.chords].sort(
        (a, b) => a.timestamp_sec - b.timestamp_sec,
      );
      const chordBlocks: MeasureChordBlock[] = orderedChords.map((ic, idx) => {
        const startSec = Math.max(line.start_sec, ic.timestamp_sec);
        const nextStart =
          idx + 1 < orderedChords.length
            ? orderedChords[idx + 1].timestamp_sec
            : line.end_sec;
        const endSec = Math.max(
          startSec + 0.12,
          Math.min(line.end_sec, nextStart),
        );
        return {
          ic,
          startSec,
          endSec,
          leftPct: ((startSec - line.start_sec) / lineSpan) * 100,
          widthPct: ((endSec - startSec) / lineSpan) * 100,
          isContinuation: false,
        };
      });

      const syllables =
        showLyrics && line.kind === "lyric" && line.text
          ? alignLineSyllablesToNotes(line)
          : [];

      return renderTimelineRow({
        startSec: line.start_sec,
        endSec: line.end_sec,
        chordBlocks,
        leadJianpuNotes: timedLeadJianpu,
        fillJianpuNotes: timedFillJianpu,
        bassJianpuNotes: timedBassJianpu,
        jianpuText: line.jianpu_text,
        instrumentalJianpuText: line.instrumental_jianpu_text ?? null,
        syllables,
        existingBarlines: line.barlines,
        isActive: isLineActive,
        forceShowGrid: false,
        isInstrumentalLine: line.kind === "instrumental",
      });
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
          {hasLineVocalJianpu && line.jianpu_text && (
            <JianpuRow
              text={line.jianpu_text}
              variant="vocal"
              trackLabel={hasLineInstJianpu ? "人声" : undefined}
            />
          )}
          {hasLineInstJianpu && line.instrumental_jianpu_text && (
            <JianpuRow
              text={line.instrumental_jianpu_text}
              variant="instrumental"
              trackLabel={hasLineVocalJianpu ? "伴奏" : undefined}
            />
          )}
        </div>
      );
    }

    // Lyric line with Jianpu enabled -> clean multi-tier stack (Chords / Vocal & Inst Jianpu / Lyrics)
    if (
      (hasLineVocalJianpu && line.jianpu_text) ||
      (hasLineInstJianpu && line.instrumental_jianpu_text)
    ) {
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
          {hasLineVocalJianpu && line.jianpu_text && (
            <JianpuRow
              text={line.jianpu_text}
              variant="vocal"
              trackLabel={hasLineInstJianpu ? "人声" : undefined}
            />
          )}
          {hasLineInstJianpu && line.instrumental_jianpu_text && (
            <JianpuRow
              text={line.instrumental_jianpu_text}
              variant="instrumental"
              trackLabel={hasLineVocalJianpu ? "伴奏" : undefined}
            />
          )}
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

          {/* Unified Auto-Relay Lead Melody Jianpu toggle ('主旋律简谱') */}
          {(() => {
            const isExtractRunning = Boolean(
              extractJob &&
                (extractJob.status === "queued" ||
                  extractJob.status === "running"),
            );
            const isVocalExtractRunning = Boolean(
              isExtractRunning &&
                extractJob?.job_type === "extract_vocals_and_melody",
            );
            const canExtractInline =
              isAudioSong && !hasLeadJianpu && Boolean(onTriggerExtractVocals);

            if (!canExtractInline) {
              return (
                <button
                  type="button"
                  aria-pressed={showLeadJianpu}
                  disabled={!hasLeadJianpu}
                  onClick={() => setShowLeadJianpu((v) => !v)}
                  className={`rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors disabled:opacity-40 ${
                    showLeadJianpu && hasLeadJianpu
                      ? "border-patina/40 bg-patina-tint text-patina"
                      : "border-stone bg-paper text-muted hover:text-ink"
                  }`}
                >
                  主旋律简谱
                </button>
              );
            }

            return (
              <div className="relative group">
                <button
                  type="button"
                  disabled={Boolean(extracting || isExtractRunning)}
                  onClick={() => onTriggerExtractVocals?.()}
                  className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                    isVocalExtractRunning || extracting
                      ? "border-patina/40 bg-patina-tint text-patina cursor-wait"
                      : "border-dashed border-patina/55 bg-paper text-patina hover:bg-patina-tint"
                  }`}
                >
                  {isVocalExtractRunning || extracting ? (
                    <>
                      <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                      <span className="tabular-nums">
                        主旋律 {isVocalExtractRunning && extractJob ? `${extractJob.progress}%` : "…"}
                      </span>
                    </>
                  ) : (
                    <>
                      <Sparkles className="h-3 w-3" aria-hidden="true" />
                      <span>主旋律 · 提取</span>
                    </>
                  )}
                </button>

                {/* Hover / focus floating popover (pt-2 keeps hover bridge continuous) */}
                <div
                  className="pointer-events-none opacity-0 group-hover:pointer-events-auto group-hover:opacity-100 group-focus-within:pointer-events-auto group-focus-within:opacity-100 transition-opacity duration-150 absolute left-0 top-full z-30 pt-2 w-64"
                >
                  <div className="rounded-xl border border-stone bg-surface p-3 shadow-lg">
                  {isExtractRunning && extractJob ? (
                    <div className="space-y-2">
                      <p className="text-xs font-semibold text-patina">
                        正在提取人声与主旋律简谱…
                      </p>
                      <p className="text-[11px] text-muted">
                        {formatJobStageLabel(extractJob.stage)}
                      </p>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-panel">
                        <div
                          className="h-full bg-patina transition-all duration-300"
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
                        极速入库仅生成和弦与歌词。点击立即在后台分离人声并提取首调主旋律简谱，同时解锁「纯伴奏 / 纯人声」音轨。
                      </p>
                      <button
                        type="button"
                        disabled={extracting}
                        onClick={() => onTriggerExtractVocals?.()}
                        className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-patina px-2.5 py-1.5 text-xs font-medium text-white hover:opacity-90 disabled:opacity-50 transition-opacity"
                      >
                        <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                        {extracting ? "提交中…" : "提取主旋律简谱"}
                      </button>
                    </div>
                  )}
                  </div>
                </div>
              </div>
            );
          })()}

          {/* Vocal-Gap Fill toggle ('句尾加花', shown when fills exist) */}
          {hasFillJianpu && (
            <button
              type="button"
              aria-pressed={showFillJianpu}
              onClick={() => setShowFillJianpu((v) => !v)}
              title="在唱段间歇/句尾空隙内联显示乐器加花旋律"
              className={`rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                showFillJianpu
                  ? "border-[#B37422]/45 bg-[#FDF4E6] text-[#B37422]"
                  : "border-stone bg-paper text-muted hover:text-ink"
              }`}
            >
              句尾加花
            </button>
          )}

          {/* Vocal Nuance View toggle ('唱腔细节', default OFF) */}
          {hasVocalNuance && (
            <button
              type="button"
              aria-pressed={showVocalNuance}
              onClick={() => setShowVocalNuance((v) => !v)}
              title="默认显示骨干目标音（如 5 / 3）与滑音弧线；开启后还原原唱半音趋近（如 #4 / #2）及起音音分偏差"
              className={`rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                showVocalNuance
                  ? "border-dashed border-patina/70 bg-patina-tint text-patina"
                  : "border-stone bg-paper text-muted hover:text-ink"
              }`}
            >
              唱腔细节
            </button>
          )}

          {/* Bassline track toggle ('贝斯线', default OFF) or inline instrumental layer extract */}
          {(() => {
            const isExtractRunning = Boolean(
              extractJob &&
                (extractJob.status === "queued" ||
                  extractJob.status === "running"),
            );
            const isInstExtractRunning = Boolean(
              isExtractRunning &&
                (extractJob?.job_type === "extract_instrumental_melody" ||
                  extractJob?.job_type === "extract_vocals_and_melody"),
            );

            if (hasBassJianpu) {
              return (
                <button
                  type="button"
                  aria-pressed={showBassJianpu}
                  onClick={() => setShowBassJianpu((v) => !v)}
                  title="显示/隐藏歌词下方的单声部低音贝斯简谱线"
                  className={`rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                    showBassJianpu
                      ? "border-[#3B536E]/45 bg-[#EBF0F5] text-[#3B536E]"
                      : "border-stone bg-paper text-muted hover:text-ink"
                  }`}
                >
                  贝斯线
                </button>
              );
            }

            if (
              isAudioSong &&
              sheet.has_jianpu &&
              !hasInstrumentalLayer &&
              Boolean(onTriggerExtractInstrumental)
            ) {
              return (
                <div className="relative group">
                  <button
                    type="button"
                    disabled={Boolean(extractingInstrumental || isExtractRunning)}
                    onClick={() => onTriggerExtractInstrumental?.()}
                    className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                      isInstExtractRunning || extractingInstrumental
                        ? "border-[#3B536E]/45 bg-[#EBF0F5] text-[#3B536E] cursor-wait"
                        : "border-dashed border-[#3B536E]/55 bg-paper text-[#3B536E] hover:bg-[#EBF0F5]"
                    }`}
                  >
                    {isInstExtractRunning || extractingInstrumental ? (
                      <>
                        <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                        <span className="tabular-nums">
                          伴奏分层{" "}
                          {isInstExtractRunning && extractJob
                            ? `${extractJob.progress}%`
                            : "…"}
                        </span>
                      </>
                    ) : (
                      <>
                        <Sparkles className="h-3 w-3" aria-hidden="true" />
                        <span>伴奏分层 · 提取</span>
                      </>
                    )}
                  </button>

                  {/* Hover / focus floating popover */}
                  <div
                    className="pointer-events-none opacity-0 group-hover:pointer-events-auto group-hover:opacity-100 group-focus-within:pointer-events-auto group-focus-within:opacity-100 transition-opacity duration-150 absolute left-0 top-full z-30 pt-2 w-64"
                  >
                    <div className="rounded-xl border border-stone bg-surface p-3 shadow-lg">
                      {isExtractRunning && extractJob ? (
                        <div className="space-y-2">
                          <p className="text-xs font-semibold text-[#3B536E]">
                            正在提取伴奏分层（前奏/间奏/贝斯/织体）…
                          </p>
                          <p className="text-[11px] text-muted">
                            {formatJobStageLabel(extractJob.stage)}
                          </p>
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-panel">
                            <div
                              className="h-full bg-[#3B536E] transition-all duration-300"
                              style={{ width: `${extractJob.progress}%` }}
                            />
                          </div>
                        </div>
                      ) : (
                        <div className="space-y-2">
                          <p className="text-xs font-semibold text-ink">
                            尚未提取伴奏织体与贝斯线
                          </p>
                          <p className="text-[11px] leading-relaxed text-muted">
                            使用 Basic Pitch 识别复调伴奏，自动解锁前奏/间奏接力旋律、句尾加花、和弦织体标签与低音贝斯线。
                          </p>
                          <button
                            type="button"
                            disabled={extractingInstrumental}
                            onClick={() => onTriggerExtractInstrumental?.()}
                            className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-[#3B536E] px-2.5 py-1.5 text-xs font-medium text-white hover:opacity-90 disabled:opacity-50 transition-opacity"
                          >
                            <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                            {extractingInstrumental ? "提交中…" : "提取伴奏分层"}
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              );
            }

            return null;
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

          {canUseMeasureLayout && (
            <div
              role="group"
              aria-label="曲谱视图模式"
              className="ml-1 inline-flex items-center rounded-full border border-stone bg-paper p-0.5 text-[11px]"
            >
              {(
                [
                  { id: "phrase", label: "按乐句" },
                  { id: "2bars", label: "2小节" },
                  { id: "4bars", label: "4小节" },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={effectiveLayoutMode === opt.id}
                  onClick={() => {
                    setLayoutMode(opt.id);
                    lastScrolledIdxRef.current = -1;
                  }}
                  className={`rounded-full px-2.5 py-0.5 font-medium transition-colors ${
                    effectiveLayoutMode === opt.id
                      ? "bg-burgundy text-white"
                      : "text-muted hover:text-ink"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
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
            {(sheet.has_jianpu || sheet.has_instrumental_jianpu) &&
              sheet.jianpu_key_header && (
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
      <div
        ref={scoreSurfaceRef}
        className="rounded-2xl border border-stone/75 bg-surface/95 shadow-2xs overflow-hidden"
      >
        {sheet.lines.length === 0 ? (
          <div className="p-8 text-center text-sm text-muted">
            暂无可展示的曲谱行。
          </div>
        ) : effectiveLayoutMode !== "phrase" ? (
          <div className="divide-y divide-stone/45">
            {measureRows.map((row) => {
              const isActive = row.rowIndex === activeMeasureRowIndex;
              const rowSpan = Math.max(0.01, row.endSec - row.startSec);
              const showPlayhead = isActive && isAudioSong;
              const playheadPct = showPlayhead
                ? Math.max(
                    0,
                    Math.min(100, ((currentTime - row.startSec) / rowSpan) * 100),
                  )
                : 0;
              const seekSec = Math.max(0, row.startSec);

              return (
                <div
                  key={`mrow-${row.rowIndex}-${row.firstBarNumber}`}
                  ref={isActive ? activeLineRef : undefined}
                  className={`group relative px-4 lg:px-5 py-3 transition-colors ${
                    isActive ? "bg-burgundy/[0.035]" : "hover:bg-paper/70"
                  }`}
                >
                  <div className="flex items-start gap-3">
                    {/* Left Timestamp + Measure Range Gutter */}
                    <button
                      type="button"
                      onClick={() => onSeek(seekSec)}
                      aria-label={`从 M${row.firstBarNumber} (${formatDuration(seekSec)}) 开始播放`}
                      className={`mt-0.5 w-11 shrink-0 rounded py-0.5 text-left font-mono text-[11px] leading-tight tabular-nums transition-colors ${
                        isActive
                          ? "text-burgundy font-bold"
                          : "text-muted/75 hover:text-ink"
                      }`}
                    >
                      <div>{formatDuration(seekSec)}</div>
                      <div className="text-[9.5px] opacity-75">
                        M{row.firstBarNumber}–{row.lastBarNumber}
                      </div>
                    </button>

                    {/* Equal-Speed Timeline Lane + Playhead Locator */}
                    <div className="relative min-w-0 flex-1 space-y-1">
                      {showPlayhead && (
                        <>
                          <div
                            aria-hidden="true"
                            style={{ width: `${playheadPct}%` }}
                            className="pointer-events-none absolute inset-y-0 left-0 bg-burgundy/[0.05]"
                          />
                          <div
                            aria-hidden="true"
                            style={{ left: `${playheadPct}%` }}
                            className="pointer-events-none absolute -top-1 -bottom-1 z-20 w-[2px] bg-burgundy shadow-[0_0_6px_rgba(114,47,55,0.45)]"
                          >
                            <span className="absolute -top-1 left-1/2 h-2.5 w-2.5 -translate-x-1/2 rotate-45 rounded-[1px] bg-burgundy" />
                          </div>
                        </>
                      )}

                      {row.labels.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          {row.labels.map((lbl, lIdx) => (
                            <span
                              key={`mlbl-${lIdx}-${lbl.text}`}
                              className={`inline-flex items-center rounded-sm px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                                lbl.kind === "instrumental"
                                  ? "bg-panel text-muted"
                                  : "bg-burgundy-tint text-burgundy"
                              }`}
                            >
                              {lbl.text}
                            </span>
                          ))}
                        </div>
                      )}

                      {renderTimelineRow({
                        startSec: row.startSec,
                        endSec: row.endSec,
                        chordBlocks: row.chords,
                        leadJianpuNotes: row.leadJianpuNotes,
                        fillJianpuNotes: row.fillJianpuNotes,
                        bassJianpuNotes: row.bassJianpuNotes,
                        jianpuText: null,
                        instrumentalJianpuText: null,
                        syllables: row.syllables,
                        isActive,
                        forceShowGrid: true,
                        isInstrumentalLine:
                          row.labels.some((l) => l.kind === "instrumental") &&
                          row.leadJianpuNotes.every(
                            (n) => n.source === "instrumental",
                          ),
                      })}
                    </div>
                  </div>
                </div>
              );
            })}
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
