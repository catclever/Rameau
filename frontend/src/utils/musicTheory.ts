import type {
  AssetResponse,
  IntonationReportResponse,
  KeySignatureResponse,
  NoteIntonationStatus,
  SongDetailResponse,
} from "../api/types";

export const CANONICAL_MAJOR_KEYS = [
  "C Major",
  "Db Major",
  "D Major",
  "Eb Major",
  "E Major",
  "F Major",
  "F# Major",
  "G Major",
  "Ab Major",
  "A Major",
  "Bb Major",
  "B Major",
] as const;

export const CANONICAL_MINOR_KEYS = [
  "C Minor",
  "C# Minor",
  "D Minor",
  "Eb Minor",
  "E Minor",
  "F Minor",
  "F# Minor",
  "G Minor",
  "G# Minor",
  "A Minor",
  "Bb Minor",
  "B Minor",
] as const;

const PITCH_CLASS_MAP: Record<string, number> = {
  C: 0,
  "B#": 0,
  "C#": 1,
  Db: 1,
  D: 2,
  "D#": 3,
  Eb: 3,
  E: 4,
  Fb: 4,
  F: 5,
  "E#": 5,
  "F#": 6,
  Gb: 6,
  G: 7,
  "G#": 8,
  Ab: 8,
  A: 9,
  "A#": 10,
  Bb: 10,
  B: 11,
  Cb: 11,
};

export function parseKeyParts(
  keyStr: string | null | undefined,
): { tonic: string; mode: "major" | "minor"; pc: number } | null {
  if (!keyStr) return null;
  const trimmed = keyStr.trim();
  if (!trimmed) return null;
  const match = /^([A-Ga-g])([#b]?)\s*(major|minor|maj|min|m)?$/i.exec(trimmed);
  if (!match) return null;
  const tonic = `${match[1].toUpperCase()}${match[2]}`;
  const rawMode = (match[3] || "").toLowerCase();
  const mode: "major" | "minor" =
    rawMode === "minor" || rawMode === "min" || rawMode === "m"
      ? "minor"
      : "major";
  const pc = PITCH_CLASS_MAP[tonic];
  if (pc === undefined) return null;
  return { tonic, mode, pc };
}

export function getSelectableKeysForOriginal(
  originalKey: string | null | undefined,
): readonly string[] {
  const parsed = parseKeyParts(originalKey);
  if (parsed?.mode === "minor") {
    return CANONICAL_MINOR_KEYS;
  }
  return CANONICAL_MAJOR_KEYS;
}

export function toCanonicalKeyOption(
  keyStr: string | null | undefined,
  originalKey: string | null | undefined,
): string {
  const options = getSelectableKeysForOriginal(originalKey);
  const parsed = parseKeyParts(keyStr);
  if (!parsed) return "";
  const match = options.find((opt) => {
    const p = parseKeyParts(opt);
    return p && p.pc === parsed.pc && p.mode === parsed.mode;
  });
  return match ?? "";
}

export function computeSemitoneShift(
  originalKey: string | null | undefined,
  targetKey: string,
): number {
  const orig = parseKeyParts(originalKey);
  const target = parseKeyParts(targetKey);
  if (!orig || !target) return 0;
  let diff = (target.pc - orig.pc + 12) % 12;
  if (diff > 6) diff -= 12;
  return diff;
}

export function formatKeySignatureBadge(
  sig: KeySignatureResponse | null | undefined,
): string {
  if (!sig || sig.count === 0 || sig.type === "none") {
    return "0 升降号";
  }
  const symbol = sig.type === "sharp" ? "♯" : "♭";
  return `${sig.count}${symbol}: ${sig.accidentals.join(", ")}`;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return "--:--";
  }
  const clamped = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function formatJobStageLabel(stage: string): string {
  const labels: Record<string, string> = {
    queued: "排队等待 Worker",
    resolve_audio: "获取音频与歌词",
    normalize_audio: "音频标准化",
    extract_chords: "提取和弦进行",
    estimate_key: "分析原曲调性",
    persist_assets: "保存曲谱资产",
    separate_vocals: "MDX 人声分离",
    track_vocal_pitch: "CREPE 追踪人声音高",
    quantize_melody: "量化生成人声简谱",
    transcribe_instrumental: "Basic Pitch 扒取伴奏主旋律",
    quantize_instrumental: "量化伴奏简谱",
  };
  return labels[stage] ?? stage;
}

export function getSongAsset(
  songDetail: SongDetailResponse | null | undefined,
  assetType: string,
): AssetResponse | undefined {
  return songDetail?.assets.find((asset) => asset.asset_type === assetType);
}

export function sanitizeSvgMarkup(rawSvg: string | null | undefined): string | null {
  if (!rawSvg) return null;
  const trimmed = rawSvg.trim();
  if (!trimmed.startsWith("<svg")) return null;
  // Defensive sanitization: backend generates static SVG strings, strip any script/event handlers if present
  return trimmed
    .replace(/<script[\s\S]*?>[\s\S]*?<\/script>/gi, "")
    .replace(/\son\w+=(?:"[^"]*"|'[^']*')/gi, "");
}

export const ALL_24_KEYS: readonly string[] = [
  ...CANONICAL_MAJOR_KEYS,
  ...CANONICAL_MINOR_KEYS,
];

const NOTE_NAMES_SHARP = [
  "C",
  "C#",
  "D",
  "D#",
  "E",
  "F",
  "F#",
  "G",
  "G#",
  "A",
  "A#",
  "B",
] as const;

const NOTE_NAMES_FLAT = [
  "C",
  "Db",
  "D",
  "Eb",
  "E",
  "F",
  "Gb",
  "G",
  "Ab",
  "A",
  "Bb",
  "B",
] as const;

export function midiToNoteName(
  midi: number | null | undefined,
  preferFlats = false,
): string {
  if (midi === null || midi === undefined || !Number.isFinite(midi)) {
    return "—";
  }
  const rounded = Math.round(midi);
  const pc = ((rounded % 12) + 12) % 12;
  const octave = Math.floor(rounded / 12) - 1;
  const table = preferFlats ? NOTE_NAMES_FLAT : NOTE_NAMES_SHARP;
  return `${table[pc]}${octave}`;
}

export function keyPrefersFlats(keyStr: string | null | undefined): boolean {
  const parsed = parseKeyParts(keyStr);
  if (!parsed) return false;
  const flatTonics = new Set(["F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb"]);
  if (parsed.mode === "major") {
    return flatTonics.has(parsed.tonic);
  }
  const minorFlatTonics = new Set(["D", "G", "C", "F", "Bb", "Eb", "Ab"]);
  return minorFlatTonics.has(parsed.tonic);
}

export function resolveMovableDoForKey(keyStr: string | null | undefined): {
  doPc: number;
  preferFlats: boolean;
} {
  const parsed = parseKeyParts(keyStr);
  if (!parsed) {
    return { doPc: 0, preferFlats: false };
  }
  const doPc = parsed.mode === "major" ? parsed.pc : (parsed.pc + 3) % 12;
  return {
    doPc,
    preferFlats: keyPrefersFlats(keyStr),
  };
}

const MAJOR_SCALE_DEGREE_BY_SEMITONE: Record<number, string> = {
  0: "1",
  2: "2",
  4: "3",
  5: "4",
  7: "5",
  9: "6",
  11: "7",
};

export function getMovableDoDegreeForMidi(
  midi: number,
  baseTonicMidi: number,
): { degree: string; octaveShift: number } | null {
  const rel = Math.round(midi) - baseTonicMidi;
  const octaveShift = Math.floor(rel / 12);
  const semitone = ((rel % 12) + 12) % 12;
  const degree = MAJOR_SCALE_DEGREE_BY_SEMITONE[semitone];
  if (!degree) return null;
  return { degree, octaveShift };
}

export function classifyCentsWithTolerance(
  centsError: number,
  toleranceCents: number,
): NoteIntonationStatus {
  const absErr = Math.abs(centsError);
  if (absErr <= toleranceCents) {
    return "in_tune";
  }
  const moderateCutoff = Math.max(50, toleranceCents + 15);
  if (absErr <= moderateCutoff) {
    return centsError > 0 ? "slightly_sharp" : "slightly_flat";
  }
  if (absErr < 150) {
    return centsError > 0 ? "sharp" : "flat";
  }
  return "wrong_note";
}

export function formatIntonationStatusLabel(status: NoteIntonationStatus): string {
  switch (status) {
    case "in_tune":
      return "音准";
    case "slightly_sharp":
      return "略偏高";
    case "slightly_flat":
      return "略偏低";
    case "sharp":
      return "偏高";
    case "flat":
      return "偏低";
    case "wrong_note":
      return "错音/跑偏";
  }
}

export function recomputeReportTolerance(
  report: IntonationReportResponse,
  toleranceCents: number,
): {
  inTuneCount: number;
  inTuneRatio: number;
  noteStatuses: NoteIntonationStatus[];
} {
  const noteStatuses = report.notes.map((note) =>
    classifyCentsWithTolerance(note.cents_error, toleranceCents),
  );
  const inTuneCount = noteStatuses.filter((s) => s === "in_tune").length;
  const inTuneRatio =
    noteStatuses.length > 0 ? inTuneCount / noteStatuses.length : 0;
  return { inTuneCount, inTuneRatio, noteStatuses };
}
