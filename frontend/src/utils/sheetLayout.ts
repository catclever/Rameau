import type {
  AlignedChordSheetResponse,
  BarlineResponse,
  InlineChordResponse,
  JianpuNoteResponse,
  SheetLineResponse,
} from "../api/types";

export type SheetLayoutMode = "phrase" | "2bars" | "4bars";

export interface JianpuRhythmMeta {
  label: string;
  dashes: number;
  dotted: boolean;
  underline: 0 | 1 | 2;
}

export interface TimedSyllable {
  text: string;
  startSec: number;
  endSec: number;
}

export interface PlacedSyllable extends TimedSyllable {
  leftPct: number;
}

export interface MeasureBand {
  barNumber: number;
  startSec: number;
  endSec: number;
  leftPct: number;
  widthPct: number;
  isEven: boolean;
}

export interface MeasureBarline {
  barNumber: number;
  timeSec: number;
  pct: number;
}

export interface MeasureGrid {
  bands: MeasureBand[];
  barlines: MeasureBarline[];
  beatTicks: number[];
}

export interface MeasureChordBlock {
  ic: InlineChordResponse;
  startSec: number;
  endSec: number;
  leftPct: number;
  widthPct: number;
  isContinuation: boolean;
}

export interface MeasureRow {
  rowIndex: number;
  startSec: number;
  endSec: number;
  firstBarNumber: number;
  lastBarNumber: number;
  labels: { text: string; kind: "lyric" | "instrumental" }[];
  chords: MeasureChordBlock[];
  jianpuNotes: JianpuNoteResponse[];
  instrumentalJianpuNotes: JianpuNoteResponse[];
  leadJianpuNotes: JianpuNoteResponse[];
  fillJianpuNotes: JianpuNoteResponse[];
  bassJianpuNotes: JianpuNoteResponse[];
  syllables: TimedSyllable[];
}

const CJK_CHAR_RE = /[\u3400-\u9FFF\uF900-\uFAFF\u3040-\u30FF\uAC00-\uD7AF]/;
const TRAILING_PUNCT_RE = /^[，。！？、；：”’）】》〉」』~～…,.!?;:)\]]$/;
const LEADING_OPEN_RE = /^[“‘（【《〈「『(\[]$/;
const HYPHEN_CHARS = new Set(["-", "\u2010", "\u2011"]);

/**
 * Classify a note's beat duration into standard printed Jianpu rhythm metadata.
 */
export function classifyJianpuRhythm(beats: number): JianpuRhythmMeta {
  const b = Number.isFinite(beats) ? beats : 1;
  if (b >= 3.5) {
    return {
      label: "四拍长音",
      dashes: 3,
      dotted: false,
      underline: 0,
    };
  }
  if (b >= 2.5) {
    return {
      label: "三拍长音",
      dashes: 2,
      dotted: false,
      underline: 0,
    };
  }
  if (b >= 1.75) {
    return {
      label: "二拍长音",
      dashes: 1,
      dotted: false,
      underline: 0,
    };
  }
  if (b >= 1.25) {
    return {
      label: "附点一拍",
      dashes: 0,
      dotted: true,
      underline: 0,
    };
  }
  if (b >= 0.875) {
    return {
      label: "一拍音符",
      dashes: 0,
      dotted: false,
      underline: 0,
    };
  }
  if (b >= 0.625) {
    return {
      label: "附点半拍",
      dashes: 0,
      dotted: true,
      underline: 1,
    };
  }
  if (b >= 0.375) {
    return {
      label: "半拍音符",
      dashes: 0,
      dotted: false,
      underline: 1,
    };
  }
  return {
    label: "四分之一拍",
    dashes: 0,
    dotted: false,
    underline: 2,
  };
}

export function parseBeatsPerBar(timeSignature: string | null | undefined): number {
  if (!timeSignature) return 4;
  const parts = timeSignature.trim().split("/");
  const num = Number.parseInt(parts[0] ?? "", 10);
  return Number.isFinite(num) && num >= 1 && num <= 12 ? num : 4;
}

/**
 * Tokenize lyrics into singable syllable tokens:
 * - Splits Latin/English words on BOTH whitespace and internal hyphens ("-"),
 *   keeping each hyphen attached to the preceding syllable (e.g. "Pia-pia-pia-no" ->
 *   ["Pia-", "pia-", "pia-", "no"], "Um-pa-pa" -> ["Um-", "pa-", "pa"]).
 * - Splits CJK text into individual characters with trailing punctuation attached.
 */
export function tokenizeLyricForTimeline(text: string): string[] {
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
    if (HYPHEN_CHARS.has(ch)) {
      if (currentLatin) {
        currentLatin += ch;
        flushLatin();
      } else if (tokens.length > 0 && CJK_CHAR_RE.test(tokens[tokens.length - 1])) {
        tokens[tokens.length - 1] += ch;
      } else {
        currentLatin += ch;
      }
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

/**
 * Resolve active vocal span `[vocalStart, vocalEnd]` for a sheet line.
 */
export function resolveLineVocalSpan(line: SheetLineResponse): {
  vocalStart: number;
  vocalEnd: number;
} {
  let vocalStart = line.start_sec;
  let vocalEnd = Math.max(line.start_sec + 0.1, line.end_sec);
  const notes = line.jianpu_notes ?? [];
  if (notes.length > 0) {
    const minStart = Math.min(...notes.map((n) => n.start_sec));
    const maxEnd = Math.max(...notes.map((n) => n.end_sec));
    vocalStart = Math.max(line.start_sec, Math.min(line.end_sec, minStart));
    vocalEnd = Math.max(vocalStart + 0.1, Math.min(line.end_sec, maxEnd));
  }
  return { vocalStart, vocalEnd };
}

/**
 * Estimate singable syllable weight of a lyric token so multi-syllable English words
 * (e.g. "music" = 2, "piano" = 3) consume proportionally more notes than monosyllables ("I", "man").
 */
export function estimateTokenSyllableCount(token: string): number {
  const cleaned = token.trim();
  if (!cleaned) return 1;
  if (CJK_CHAR_RE.test(cleaned)) {
    let cjkCount = 0;
    for (const ch of cleaned) {
      if (CJK_CHAR_RE.test(ch)) cjkCount += 1;
    }
    return Math.max(1, cjkCount);
  }
  const letters = cleaned.toLowerCase().replace(/[^a-z]/g, "");
  if (letters.length <= 3) return 1;

  // Count vowel groups (a, e, i, o, u, y)
  let base = letters;
  // Strip silent trailing 'e' unless preceded by consonant + 'le' (e.g. "little", "table")
  if (base.endsWith("e") && !/[^aeiouy]le$/.test(base) && !base.endsWith("ee")) {
    base = base.slice(0, -1);
  }
  const groups = base.match(/[aeiouy]+/g);
  let count = groups ? groups.length : 1;
  // Common hiatus vowel pairs pronounced as two syllables ("pi-a-no", "ra-di-o", "vi-o-lin")
  const hiatus = base.match(/(ia|io|ua|uo|eo)/g);
  if (hiatus) {
    count += hiatus.length;
  }
  return Math.max(1, Math.min(6, count));
}

/**
 * Map a lyric line's tokens monotonically onto its timed Jianpu note onsets using
 * syllable-count weighting (so "music" = 2 syllables spans 2 notes and "man" = 1 lands on the next),
 * falling back to uniform distribution across the active vocal span when no notes exist.
 */
export function alignLineSyllablesToNotes(
  line: SheetLineResponse,
): TimedSyllable[] {
  if (line.kind !== "lyric" || !line.text.trim()) return [];
  const tokens = tokenizeLyricForTimeline(line.text);
  if (tokens.length === 0) return [];

  const notes = [...(line.jianpu_notes ?? [])].sort(
    (a, b) => a.start_sec - b.start_sec,
  );
  const n = tokens.length;
  const m = notes.length;

  const weights = tokens.map((tok) => estimateTokenSyllableCount(tok));
  const cumStarts: number[] = [];
  let totalSyllables = 0;
  for (let i = 0; i < n; i += 1) {
    cumStarts.push(totalSyllables);
    totalSyllables += weights[i];
  }

  if (m > 0) {
    const starts: number[] = [];
    if (n === 1) {
      starts.push(notes[0].start_sec);
    } else if (totalSyllables === m) {
      // Exact syllable-to-note match: every word starts on its exact cumulative syllable note!
      for (let i = 0; i < n; i += 1) {
        starts.push(notes[Math.min(m - 1, cumStarts[i])].start_sec);
      }
    } else if (n === m && totalSyllables === n) {
      for (let i = 0; i < n; i += 1) {
        starts.push(notes[i].start_sec);
      }
    } else if (m === 1) {
      const span = Math.max(
        0.15,
        notes[0].end_sec - notes[0].start_sec,
        line.end_sec - notes[0].start_sec,
      );
      for (let i = 0; i < n; i += 1) {
        starts.push(notes[0].start_sec + (cumStarts[i] / totalSyllables) * span);
      }
    } else if (m >= n) {
      // At least as many notes as tokens: ALWAYS snap every token cleanly to the exact
      // left edge (start_sec) of a distinct note, weighted by cumulative syllable count
      // so multi-syllable words ("music"=2, "piano"=3) naturally span their extra notes!
      let prevIdx = -1;
      for (let i = 0; i < n; i += 1) {
        const remainingTokens = n - 1 - i;
        const minIdx = prevIdx + 1;
        const maxIdx = m - 1 - remainingTokens;
        const idealIdx = Math.round((cumStarts[i] / totalSyllables) * m);
        const chosenIdx = Math.max(minIdx, Math.min(maxIdx, idealIdx));
        starts.push(notes[chosenIdx].start_sec);
        prevIdx = chosenIdx;
      }
    } else {
      // Fewer notes than tokens (e.g. a long sustained note carrying 2 fast words):
      // smoothly subdivide across note spans with light onset snapping.
      for (let i = 0; i < n; i += 1) {
        const u = (cumStarts[i] / totalSyllables) * m;
        const idx = Math.min(m - 1, Math.max(0, Math.floor(u)));
        const frac = u - idx;
        const note = notes[idx];
        const nextOnset = idx + 1 < m ? notes[idx + 1].start_sec : note.end_sec;
        const noteSpan = Math.max(0.04, Math.min(note.end_sec, nextOnset) - note.start_sec);
        const candidate = frac <= 0.22 ? note.start_sec : note.start_sec + frac * noteSpan;
        const prevStart = starts.length > 0 ? starts[starts.length - 1] : -Infinity;
        starts.push(candidate > prevStart + 0.02 ? candidate : note.start_sec + frac * noteSpan);
      }
    }

    const lastEnd = Math.max(
      starts[n - 1] + 0.12,
      notes[m - 1].end_sec,
    );

    return tokens.map((text, idx) => {
      const startSec = starts[idx];
      const nextStart = idx + 1 < n ? starts[idx + 1] : lastEnd;
      const endSec = Math.max(startSec + 0.04, nextStart);
      return { text, startSec, endSec };
    });
  }

  const { vocalStart, vocalEnd } = resolveLineVocalSpan(line);
  const span = Math.max(0.1, vocalEnd - vocalStart);
  return tokens.map((text, idx) => ({
    text,
    startSec: vocalStart + (cumStarts[idx] / totalSyllables) * span,
    endSec: vocalStart + ((cumStarts[idx] + weights[idx]) / totalSyllables) * span,
  }));
}

let measureCanvasCtx: CanvasRenderingContext2D | null | undefined;

function estimateTokenWidthPx(token: string): number {
  if (typeof document !== "undefined") {
    if (measureCanvasCtx === undefined) {
      const canvas = document.createElement("canvas");
      measureCanvasCtx = canvas.getContext("2d");
      if (measureCanvasCtx) {
        measureCanvasCtx.font =
          '600 15.5px system-ui, -apple-system, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif';
      }
    }
    if (measureCanvasCtx) {
      const pad = token.endsWith("-") ? 2 : 5;
      return Math.ceil(measureCanvasCtx.measureText(token).width) + pad;
    }
  }
  let px = token.endsWith("-") ? 2 : 5;
  for (const ch of token) {
    px += CJK_CHAR_RE.test(ch) ? 16.5 : 9.5;
  }
  return Math.ceil(px);
}

/**
 * Position timed syllables along `[rowStartSec, rowEndSec]` underneath their target notes
 * using a two-pass collision-safe solver so adjacent syllables never overlap.
 */
export function layoutSyllablesCollisionSafe(
  syllables: TimedSyllable[],
  rowStartSec: number,
  rowEndSec: number,
  containerWidthPx: number,
): { placed: PlacedSyllable[]; overflowed: boolean } {
  const n = syllables.length;
  if (n === 0) return { placed: [], overflowed: false };

  const rowSpan = Math.max(0.01, rowEndSec - rowStartSec);
  const safeWidthPx = Math.max(240, containerWidthPx);

  const widthPcts = syllables.map((s) =>
    Math.min(45, (estimateTokenWidthPx(s.text) / safeWidthPx) * 100),
  );
  const totalWidthPct = widthPcts.reduce((acc, w) => acc + w, 0);
  if (totalWidthPct > 99) {
    return {
      placed: syllables.map((s) => ({
        ...s,
        leftPct: Math.max(
          0,
          Math.min(96, ((s.startSec - rowStartSec) / rowSpan) * 100),
        ),
      })),
      overflowed: true,
    };
  }

  const placedPcts = syllables.map((s, idx) => {
    const rawPct = ((s.startSec - rowStartSec) / rowSpan) * 100;
    return Math.max(0, Math.min(100 - widthPcts[idx], rawPct));
  });

  // Forward pass: push overlapping neighbors rightward
  for (let i = 1; i < n; i += 1) {
    const minAllowed = placedPcts[i - 1] + widthPcts[i - 1];
    if (placedPcts[i] < minAllowed) {
      placedPcts[i] = minAllowed;
    }
  }

  // Backward pass: if pushed past 100%, pull rightward-to-leftward within bounds
  const overflowRight = placedPcts[n - 1] + widthPcts[n - 1] - 100;
  if (overflowRight > 0) {
    placedPcts[n - 1] = Math.max(0, 100 - widthPcts[n - 1]);
    for (let i = n - 2; i >= 0; i -= 1) {
      const maxAllowed = placedPcts[i + 1] - widthPcts[i];
      if (placedPcts[i] > maxAllowed) {
        placedPcts[i] = maxAllowed;
      }
    }
  }

  if (placedPcts[0] < -0.5) {
    return {
      placed: syllables.map((s, idx) => ({
        ...s,
        leftPct: Math.max(0, Math.min(96, placedPcts[idx])),
      })),
      overflowed: true,
    };
  }

  return {
    placed: syllables.map((s, idx) => ({
      ...s,
      leftPct: Math.max(0, placedPcts[idx]),
    })),
    overflowed: false,
  };
}

/**
 * Compute normalized bar phase `phase` in `[0, barSec)` matching backend barline numbering.
 */
export function resolveBarPhase(
  beatOffsetSec: number | null | undefined,
  barSec: number,
): number {
  const rawPhase =
    beatOffsetSec !== null &&
    beatOffsetSec !== undefined &&
    Number.isFinite(beatOffsetSec)
      ? beatOffsetSec
      : 0;
  let phase = ((rawPhase % barSec) + barSec) % barSec;
  if (Math.abs(phase - barSec) < 1e-6) {
    phase = 0;
  }
  return phase;
}

/**
 * Compute measure bands (even/odd shading), vertical barlines with measure tags,
 * and quarter-beat ticks inside `[startSec, endSec]`.
 */
export function computeMeasureGrid(
  startSec: number,
  endSec: number,
  tempoBpm: number | null | undefined,
  beatOffsetSec: number | null | undefined,
  timeSignature: string | null | undefined,
  existingBarlines?: BarlineResponse[],
): MeasureGrid {
  const span = endSec - startSec;
  if (span <= 0.01) {
    return { bands: [], barlines: [], beatTicks: [] };
  }

  if (!tempoBpm || !Number.isFinite(tempoBpm) || tempoBpm <= 0) {
    const fallbackBars = (existingBarlines ?? []).map((b) => ({
      barNumber: b.bar_number,
      timeSec: b.time_sec,
      pct: Math.max(0, Math.min(100, ((b.time_sec - startSec) / span) * 100)),
    }));
    return { bands: [], barlines: fallbackBars, beatTicks: [] };
  }

  const beatsPerBar = parseBeatsPerBar(timeSignature);
  const beatSec = 60.0 / tempoBpm;
  const barSec = beatsPerBar * beatSec;
  if (!Number.isFinite(barSec) || barSec <= 0.1) {
    return { bands: [], barlines: [], beatTicks: [] };
  }

  const phase = resolveBarPhase(beatOffsetSec, barSec);

  // Measure bands covering every sub-segment in [startSec, endSec]
  const kBandMin = Math.floor((startSec + 1e-4 - phase) / barSec);
  const kBandMax = Math.floor((endSec - 1e-4 - phase) / barSec);
  const bands: MeasureBand[] = [];
  if (kBandMax >= kBandMin && kBandMax - kBandMin <= 64) {
    for (let k = kBandMin; k <= kBandMax; k += 1) {
      const bStart = Math.max(startSec, phase + k * barSec);
      const bEnd = Math.min(endSec, phase + (k + 1) * barSec);
      if (bEnd <= bStart + 1e-4) continue;
      const barNumber = k + 1;
      bands.push({
        barNumber,
        startSec: bStart,
        endSec: bEnd,
        leftPct: ((bStart - startSec) / span) * 100,
        widthPct: ((bEnd - bStart) / span) * 100,
        isEven: Math.abs(barNumber % 2) === 0,
      });
    }
  }

  // Barlines falling inside [startSec, endSec]
  const kLineMin = Math.ceil((startSec - 1e-4 - phase) / barSec);
  const kLineMax = Math.floor((endSec + 1e-4 - phase) / barSec);
  const barlines: MeasureBarline[] = [];
  if (kLineMax >= kLineMin && kLineMax - kLineMin <= 64) {
    for (let k = kLineMin; k <= kLineMax; k += 1) {
      const t = phase + k * barSec;
      if (t < startSec - 1e-4 || t > endSec + 1e-4) continue;
      barlines.push({
        barNumber: k + 1,
        timeSec: t,
        pct: Math.max(0, Math.min(100, ((t - startSec) / span) * 100)),
      });
    }
  }

  // Quarter-beat ticks strictly inside (startSec, endSec) excluding barlines
  const beatTicks: number[] = [];
  if (beatSec > 0.15) {
    const bMin = Math.ceil((startSec + 1e-4 - phase) / beatSec);
    const bMax = Math.floor((endSec - 1e-4 - phase) / beatSec);
    if (bMax >= bMin && bMax - bMin <= 128) {
      for (let b = bMin; b <= bMax; b += 1) {
        if (((b % beatsPerBar) + beatsPerBar) % beatsPerBar === 0) continue;
        const t = phase + b * beatSec;
        if (t > startSec + 1e-4 && t < endSec - 1e-4) {
          beatTicks.push(t);
        }
      }
    }
  }

  return { bands, barlines, beatTicks };
}

function collectDedupedJianpuNotes(
  lines: SheetLineResponse[],
  pick: (line: SheetLineResponse) => JianpuNoteResponse[] | undefined,
): JianpuNoteResponse[] {
  const rawNotes: JianpuNoteResponse[] = [];
  for (const line of lines) {
    for (const note of pick(line) ?? []) {
      rawNotes.push(note);
    }
  }
  rawNotes.sort((a, b) => a.start_sec - b.start_sec);
  const deduped: JianpuNoteResponse[] = [];
  for (const note of rawNotes) {
    const prev = deduped[deduped.length - 1];
    if (
      prev &&
      Math.abs(note.start_sec - prev.start_sec) < 0.02 &&
      note.midi === prev.midi
    ) {
      continue;
    }
    deduped.push(note);
  }
  return deduped;
}

function sliceJianpuNotesForRow(
  notes: JianpuNoteResponse[],
  rowStartSec: number,
  rowEndSec: number,
): JianpuNoteResponse[] {
  const rowNotes: JianpuNoteResponse[] = [];
  for (const note of notes) {
    if (note.start_sec >= rowStartSec - 0.02 && note.start_sec < rowEndSec - 0.02) {
      const clampedStart = Math.max(rowStartSec, note.start_sec);
      const clampedEnd = Math.min(
        rowEndSec,
        Math.max(clampedStart + 0.04, note.end_sec),
      );
      rowNotes.push({
        ...note,
        start_sec: clampedStart,
        end_sec: clampedEnd,
      });
    }
  }
  return rowNotes;
}

/**
 * Build uniform equal-duration measure rows (`barsPerRow` measures per row)
 * so playhead velocity is 100% constant and barlines align vertically across the song.
 */
export function buildMeasureLockedRows(
  sheet: AlignedChordSheetResponse,
  barsPerRow: 2 | 4,
): MeasureRow[] {
  const tempoBpm = sheet.tempo_bpm;
  if (!tempoBpm || !Number.isFinite(tempoBpm) || tempoBpm <= 0 || sheet.lines.length === 0) {
    return [];
  }

  const beatsPerBar = parseBeatsPerBar(sheet.time_signature);
  const beatSec = 60.0 / tempoBpm;
  const barSec = beatsPerBar * beatSec;
  if (!Number.isFinite(barSec) || barSec <= 0.1) return [];

  const phase = resolveBarPhase(sheet.beat_offset_sec, barSec);
  const rawBeatOffset =
    sheet.beat_offset_sec !== null &&
    sheet.beat_offset_sec !== undefined &&
    Number.isFinite(sheet.beat_offset_sec)
      ? sheet.beat_offset_sec
      : phase;

  // 1. Collect & deduplicate chords
  const rawChords: InlineChordResponse[] = [];
  for (const line of sheet.lines) {
    for (const ic of line.chords) {
      if (!ic.chord || ic.chord === "N") continue;
      rawChords.push(ic);
    }
  }
  rawChords.sort((a, b) => a.timestamp_sec - b.timestamp_sec);
  const dedupChords: InlineChordResponse[] = [];
  for (const ic of rawChords) {
    const prev = dedupChords[dedupChords.length - 1];
    if (prev && Math.abs(ic.timestamp_sec - prev.timestamp_sec) < 0.05) {
      if (ic.chord !== prev.chord) {
        dedupChords[dedupChords.length - 1] = ic;
      }
      continue;
    }
    dedupChords.push(ic);
  }

  // 2. Collect & deduplicate vocal, instrumental, lead, fill & bass Jianpu notes
  const dedupNotes = collectDedupedJianpuNotes(
    sheet.lines,
    (line) => line.jianpu_notes,
  );
  const dedupInstNotes = collectDedupedJianpuNotes(
    sheet.lines,
    (line) => line.instrumental_jianpu_notes,
  );
  const dedupLeadNotes = collectDedupedJianpuNotes(
    sheet.lines,
    (line) =>
      line.lead_jianpu_notes ??
      (line.kind === "lyric"
        ? (line.jianpu_notes ?? []).map((n) => ({
            ...n,
            source: "vocal" as const,
          }))
        : (line.instrumental_jianpu_notes ?? []).map((n) => ({
            ...n,
            source: "instrumental" as const,
          }))),
  );
  const dedupFillNotes = collectDedupedJianpuNotes(
    sheet.lines,
    (line) => line.fill_jianpu_notes,
  );
  const dedupBassNotes = collectDedupedJianpuNotes(
    sheet.lines,
    (line) => line.bass_jianpu_notes,
  );

  // 3. Resolve all lyric syllables with note-snapped timestamps
  const allSyllables: TimedSyllable[] = [];
  for (const line of sheet.lines) {
    allSyllables.push(...alignLineSyllablesToNotes(line));
  }
  allSyllables.sort((a, b) => a.startSec - b.startSec);

  // 4. Collect section labels anchored at line start_sec
  const sectionLabels: { timeSec: number; text: string; kind: "lyric" | "instrumental" }[] = [];
  for (const line of sheet.lines) {
    if (line.label || line.kind === "instrumental") {
      sectionLabels.push({
        timeSec: line.start_sec,
        text: line.label || "Instrumental",
        kind: line.kind,
      });
    }
  }

  // 5. Determine bar range including pickup bar M0 if chords/notes start > 0.25s before beat_offset_sec
  const chordNoteStarts: number[] = [];
  if (dedupChords.length > 0) chordNoteStarts.push(dedupChords[0].timestamp_sec);
  if (dedupNotes.length > 0) chordNoteStarts.push(dedupNotes[0].start_sec);
  if (dedupInstNotes.length > 0) chordNoteStarts.push(dedupInstNotes[0].start_sec);
  if (dedupLeadNotes.length > 0) chordNoteStarts.push(dedupLeadNotes[0].start_sec);
  if (dedupBassNotes.length > 0) chordNoteStarts.push(dedupBassNotes[0].start_sec);
  const earliestEventSec =
    chordNoteStarts.length > 0 ? Math.min(...chordNoteStarts) : phase;
  const pickupAnchor = Math.min(phase, rawBeatOffset);
  const hasPickup = earliestEventSec < pickupAnchor - 0.25;
  const firstBarK = hasPickup ? -1 : 0;

  const lastContentSec = Math.max(
    ...sheet.lines.map((l) => l.end_sec),
    dedupNotes.length > 0 ? dedupNotes[dedupNotes.length - 1].end_sec : 0,
    dedupInstNotes.length > 0 ? dedupInstNotes[dedupInstNotes.length - 1].end_sec : 0,
    dedupLeadNotes.length > 0 ? dedupLeadNotes[dedupLeadNotes.length - 1].end_sec : 0,
    dedupFillNotes.length > 0 ? dedupFillNotes[dedupFillNotes.length - 1].end_sec : 0,
    dedupBassNotes.length > 0 ? dedupBassNotes[dedupBassNotes.length - 1].end_sec : 0,
    dedupChords.length > 0 ? dedupChords[dedupChords.length - 1].timestamp_sec + barSec : 0,
  );
  const lastBarK = Math.max(
    firstBarK,
    Math.ceil((lastContentSec - phase - 1e-4) / barSec) - 1,
  );

  const chordSegments = dedupChords.map((ic, idx) => {
    const startSec = ic.timestamp_sec;
    const endSec =
      idx + 1 < dedupChords.length
        ? Math.max(startSec + 0.12, dedupChords[idx + 1].timestamp_sec)
        : Math.max(startSec + barSec, lastContentSec);
    return { ic, startSec, endSec };
  });

  const rowDuration = barsPerRow * barSec;
  const rows: MeasureRow[] = [];

  for (let k = firstBarK, rowIndex = 0; k <= lastBarK; k += barsPerRow, rowIndex += 1) {
    const rowStartSec = phase + k * barSec;
    const rowEndSec = rowStartSec + rowDuration;

    const rowChords: MeasureChordBlock[] = [];
    for (const seg of chordSegments) {
      if (seg.endSec <= rowStartSec + 0.02 || seg.startSec >= rowEndSec - 0.02) {
        continue;
      }
      const clampedStart = Math.max(rowStartSec, seg.startSec);
      const clampedEnd = Math.min(rowEndSec, seg.endSec);
      if (clampedEnd <= clampedStart + 0.02) continue;
      rowChords.push({
        ic: seg.ic,
        startSec: clampedStart,
        endSec: clampedEnd,
        leftPct: ((clampedStart - rowStartSec) / rowDuration) * 100,
        widthPct: ((clampedEnd - clampedStart) / rowDuration) * 100,
        isContinuation: seg.startSec < rowStartSec - 0.02,
      });
    }

    const rowNotes = sliceJianpuNotesForRow(dedupNotes, rowStartSec, rowEndSec);
    const rowInstrumentalNotes = sliceJianpuNotesForRow(
      dedupInstNotes,
      rowStartSec,
      rowEndSec,
    );
    const rowLeadNotes = sliceJianpuNotesForRow(
      dedupLeadNotes,
      rowStartSec,
      rowEndSec,
    );
    const rowFillNotes = sliceJianpuNotesForRow(
      dedupFillNotes,
      rowStartSec,
      rowEndSec,
    );
    const rowBassNotes = sliceJianpuNotesForRow(
      dedupBassNotes,
      rowStartSec,
      rowEndSec,
    );

    const rowSyllables = allSyllables.filter(
      (s) => s.startSec >= rowStartSec - 0.02 && s.startSec < rowEndSec - 0.02,
    );

    const rowLabels: { text: string; kind: "lyric" | "instrumental" }[] = [];
    for (const lbl of sectionLabels) {
      const inRow =
        rowIndex === 0
          ? lbl.timeSec < rowEndSec - 0.02
          : lbl.timeSec >= rowStartSec - 0.02 && lbl.timeSec < rowEndSec - 0.02;
      if (inRow) {
        const alreadyAdded = rowLabels.some(
          (existing) => existing.text === lbl.text && existing.kind === lbl.kind,
        );
        if (!alreadyAdded) {
          rowLabels.push({ text: lbl.text, kind: lbl.kind });
        }
      }
    }

    rows.push({
      rowIndex,
      startSec: rowStartSec,
      endSec: rowEndSec,
      firstBarNumber: k + 1,
      lastBarNumber: k + barsPerRow,
      labels: rowLabels,
      chords: rowChords,
      jianpuNotes: rowNotes,
      instrumentalJianpuNotes: rowInstrumentalNotes,
      leadJianpuNotes: rowLeadNotes,
      fillJianpuNotes: rowFillNotes,
      bassJianpuNotes: rowBassNotes,
      syllables: rowSyllables,
    });
  }

  return rows;
}
