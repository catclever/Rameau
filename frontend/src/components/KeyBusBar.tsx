import { useId } from "react";
import {
  BookOpen,
  Mic,
  Minus,
  Plus,
  RotateCcw,
  Sparkles,
  Wand2,
} from "lucide-react";
import type {
  AlignedChordSheetResponse,
  JobResponse,
  SongDetailResponse,
} from "../api/types";
import {
  computeSemitoneShift,
  formatJobStageLabel,
  formatKeySignatureBadge,
  getSelectableKeysForOriginal,
  getSongAsset,
  toCanonicalKeyOption,
} from "../utils/musicTheory";

export type WorkbenchView = "sheet" | "intonation";

interface KeyBusBarProps {
  songDetail: SongDetailResponse | null;
  sheet: AlignedChordSheetResponse | null;
  activeView: WorkbenchView;
  onChangeView: (view: WorkbenchView) => void;
  semitoneShift: number;
  onChangeSemitoneShift: (shift: number) => void;
  capo: number;
  onChangeCapo: (capo: number) => void;
  onOpenVocalAlign: () => void;
  extractJob: JobResponse | null;
  extracting: boolean;
  onTriggerExtractVocals: () => void;
}

export function KeyBusBar({
  songDetail,
  sheet,
  activeView,
  onChangeView,
  semitoneShift,
  onChangeSemitoneShift,
  capo,
  onChangeCapo,
  onOpenVocalAlign,
  extractJob,
  extracting,
  onTriggerExtractVocals,
}: KeyBusBarProps) {
  const keySelectId = useId();

  if (!songDetail) {
    return null;
  }

  const originalKey = sheet?.original_key ?? songDetail.original_key;
  const targetKey = sheet?.target_key ?? originalKey;
  const selectableKeys = getSelectableKeysForOriginal(originalKey);
  const keySigText = formatKeySignatureBadge(sheet?.key_signature);

  const isAudioReady =
    songDetail.source_type === "audio" && songDetail.status === "ready";
  const hasMelody = Boolean(getSongAsset(songDetail, "melody_notes_json"));
  const hasVocals = Boolean(getSongAsset(songDetail, "stem_vocals"));
  const needsVocalExtract = isAudioReady && (!hasMelody || !hasVocals);
  const isJobRunning =
    extractJob &&
    (extractJob.status === "queued" || extractJob.status === "running");

  const capoRecs = sheet?.capo_recommendations ?? [];
  const topCapoChips = (() => {
    const seen = new Set<number>();
    const list: { capo: number; playKey: string | null }[] = [];
    for (const rec of capoRecs) {
      if (!seen.has(rec.capo)) {
        seen.add(rec.capo);
        list.push({ capo: rec.capo, playKey: rec.play_key });
      }
      if (list.length >= 4) break;
    }
    if (!seen.has(0) && list.length > 0) {
      list.unshift({ capo: 0, playKey: targetKey });
    }
    return list;
  })();

  const isModified = semitoneShift !== 0 || capo !== 0;

  return (
    <header className="sticky top-0 z-20 border-b border-stone bg-paper/95 backdrop-blur-xs">
      {/* Primary compact single-row workbench bar */}
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-4 lg:px-6 py-2.5">
        {/* Left: Title + View Tabs */}
        <div className="flex items-center gap-4 min-w-0">
          <div className="min-w-0">
            <h1 className="truncate font-serif text-lg lg:text-xl font-bold tracking-tight text-ink leading-snug">
              {songDetail.title}
            </h1>
            <p className="truncate text-xs text-muted">
              {songDetail.artist || (songDetail.source_type === "chordpro" ? "ChordPro 曲谱" : "音频扒谱")}
            </p>
          </div>

          <div
            role="tablist"
            aria-label="工作台视图切换"
            className="hidden sm:inline-flex items-center rounded-lg border border-stone bg-panel p-0.5 text-xs"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeView === "sheet"}
              onClick={() => onChangeView("sheet")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition-colors ${
                activeView === "sheet"
                  ? "bg-surface text-burgundy shadow-2xs"
                  : "text-muted hover:text-ink"
              }`}
            >
              <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
              弹唱看谱
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeView === "intonation"}
              onClick={() => onChangeView("intonation")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition-colors ${
                activeView === "intonation"
                  ? "bg-surface text-burgundy shadow-2xs"
                  : "text-muted hover:text-ink"
              }`}
            >
              <Mic className="h-3.5 w-3.5" aria-hidden="true" />
              音准练唱
            </button>
          </div>
        </div>

        {/* Right: Key Bus Controls & Actions */}
        <div className="flex flex-wrap items-center gap-2">
          {/* Original -> Target Key & Stepper */}
          <div className="inline-flex items-center gap-1.5 rounded-lg border border-stone bg-surface px-2 py-1 text-xs shadow-2xs">
            <span className="hidden md:inline text-[11px] text-muted">
              原调{" "}
              <strong className="font-mono font-semibold text-ink">
                {originalKey || "—"}
              </strong>
              <span className="mx-1 text-stone">→</span>
            </span>

            <label htmlFor={keySelectId} className="visually-hidden">
              目标调性
            </label>
            <select
              id={keySelectId}
              disabled={!originalKey}
              value={toCanonicalKeyOption(targetKey, originalKey)}
              onChange={(e) => {
                if (!originalKey) return;
                const nextShift = computeSemitoneShift(
                  originalKey,
                  e.target.value,
                );
                onChangeSemitoneShift(nextShift);
              }}
              className="rounded bg-transparent font-mono text-xs font-semibold text-burgundy disabled:text-muted focus:outline-none"
            >
              {!originalKey && <option value="">未定调</option>}
              {originalKey &&
                selectableKeys.map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
            </select>

            <div className="h-3.5 w-px bg-stone mx-0.5" />

            <button
              type="button"
              onClick={() =>
                onChangeSemitoneShift(Math.max(-12, semitoneShift - 1))
              }
              disabled={semitoneShift <= -12}
              aria-label="降半音 (-1)"
              title="降半音 (-1)"
              className="inline-flex h-6 w-6 items-center justify-center rounded hover:bg-panel text-ink disabled:opacity-35 transition-colors"
            >
              <Minus className="h-3 w-3" aria-hidden="true" />
            </button>

            <span className="min-w-[2.4rem] text-center font-mono text-[11px] font-semibold text-ink tabular-nums">
              {semitoneShift > 0 ? `+${semitoneShift}` : semitoneShift} st
            </span>

            <button
              type="button"
              onClick={() =>
                onChangeSemitoneShift(Math.min(12, semitoneShift + 1))
              }
              disabled={semitoneShift >= 12}
              aria-label="升半音 (+1)"
              title="升半音 (+1)"
              className="inline-flex h-6 w-6 items-center justify-center rounded hover:bg-panel text-ink disabled:opacity-35 transition-colors"
            >
              <Plus className="h-3 w-3" aria-hidden="true" />
            </button>

            {isModified && (
              <button
                type="button"
                onClick={() => {
                  onChangeSemitoneShift(0);
                  onChangeCapo(0);
                }}
                aria-label="重置调性与变调夹"
                title="重置回原调与 Capo 0"
                className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[11px] text-muted hover:bg-panel hover:text-burgundy transition-colors"
              >
                <RotateCcw className="h-3 w-3" aria-hidden="true" />
                重置
              </button>
            )}
          </div>

          {/* Key Signature Accidentals Badge */}
          {sheet?.key_signature && (
            <span className="hidden xl:inline-flex items-center rounded-full border border-stone bg-panel px-2.5 py-1 font-mono text-[11px] text-muted tabular-nums">
              {keySigText}
            </span>
          )}

          {/* Sing-a-phrase Vocal Key Alignment */}
          <button
            type="button"
            onClick={onOpenVocalAlign}
            className="inline-flex items-center gap-1.5 rounded-lg border border-patina/35 bg-patina-tint px-2.5 py-1.5 text-xs font-medium text-patina hover:bg-patina hover:text-white transition-colors"
          >
            <Wand2 className="h-3.5 w-3.5" aria-hidden="true" />
            唱一句定调
          </button>

          {/* On-demand Extract Vocals & Jianpu */}
          {needsVocalExtract && !isJobRunning && (
            <button
              type="button"
              disabled={extracting}
              onClick={onTriggerExtractVocals}
              className="inline-flex items-center gap-1.5 rounded-lg bg-burgundy px-2.5 py-1.5 text-xs font-medium text-white hover:bg-burgundy-hover disabled:opacity-50 transition-colors shadow-2xs"
            >
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              {extracting ? "提交中…" : "提取人声与简谱"}
            </button>
          )}
        </div>
      </div>

      {/* Compact Secondary Strip: Mobile View Tabs / Capo Chips / Live Vocal Extraction Progress */}
      {(topCapoChips.length > 0 || isJobRunning) && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-stone/60 bg-panel/50 px-4 lg:px-6 py-1.5 text-xs">
          {/* Smart Capo Chips */}
          {topCapoChips.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] font-medium text-muted">
                变调夹建议:
              </span>
              {topCapoChips.map((chip) => {
                const active = capo === chip.capo;
                const shortPlay = chip.playKey
                  ? chip.playKey.replace(/\s+Major$/i, "大调").replace(/\s+Minor$/i, "小调")
                  : null;
                return (
                  <button
                    key={chip.capo}
                    type="button"
                    aria-pressed={active}
                    onClick={() => onChangeCapo(chip.capo)}
                    className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium tabular-nums transition-colors ${
                      active
                        ? "border-burgundy bg-burgundy text-white"
                        : "border-stone bg-surface text-ink hover:border-burgundy/50 hover:text-burgundy"
                    }`}
                  >
                    <span>Capo {chip.capo}</span>
                    {shortPlay && (
                      <span
                        className={
                          active ? "text-white/85" : "text-muted"
                        }
                      >
                        · {shortPlay}指法
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          )}

          {/* Live Extract Job Progress */}
          {isJobRunning && extractJob && (
            <div className="flex items-center gap-2.5 ml-auto">
              <span className="text-[11px] font-medium text-burgundy">
                {formatJobStageLabel(extractJob.stage)}
              </span>
              <div className="h-1.5 w-28 overflow-hidden rounded-full bg-stone">
                <div
                  className="h-full bg-burgundy transition-all duration-300"
                  style={{ width: `${extractJob.progress}%` }}
                />
              </div>
              <span className="font-mono text-[11px] text-burgundy tabular-nums">
                {extractJob.progress}%
              </span>
            </div>
          )}
        </div>
      )}

      {/* Mobile-only view switcher */}
      <div className="flex sm:hidden border-t border-stone/60 bg-surface px-4 py-1.5 gap-2">
        <button
          type="button"
          onClick={() => onChangeView("sheet")}
          className={`flex-1 rounded-md py-1 text-xs font-medium ${
            activeView === "sheet"
              ? "bg-burgundy-tint text-burgundy"
              : "text-muted"
          }`}
        >
          弹唱看谱
        </button>
        <button
          type="button"
          onClick={() => onChangeView("intonation")}
          className={`flex-1 rounded-md py-1 text-xs font-medium ${
            activeView === "intonation"
              ? "bg-burgundy-tint text-burgundy"
              : "text-muted"
          }`}
        >
          音准练唱
        </button>
      </div>
    </header>
  );
}
