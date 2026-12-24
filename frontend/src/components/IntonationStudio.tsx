import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  ChevronRight,
  Compass,
  FileAudio,
  Loader2,
  Mic,
  Play,
  Sliders,
  Sparkles,
  Trash2,
  Wand2,
} from "lucide-react";
import {
  alignSongVocal,
  alignVocalStandalone,
  analyzeIntonationStandalone,
  analyzeSongIntonation,
  resolveApiError,
} from "../api/client";
import type {
  IntonationReportResponse,
  NoteIntonationStatus,
  PitchTendency,
  SongDetailResponse,
  VocalAlignmentResponse,
} from "../api/types";
import {
  ALL_24_KEYS,
  formatIntonationStatusLabel,
  formatKeySignatureBadge,
  getSongAsset,
  recomputeReportTolerance,
  toCanonicalKeyOption,
} from "../utils/musicTheory";
import { PitchContourCanvas } from "./PitchContourCanvas";
import { VocalRecorder, type VocalRecorderHandle } from "./VocalRecorder";

export type IntonationSubTab = "intonation" | "align";

export interface IntonationStudioProps {
  songDetail: SongDetailResponse | null;
  activeKey: string | null;
  semitoneShift: number;
  onApplySemitoneShift: (shift: number) => void;
  onBackToSheet?: () => void;
  initialSubTab?: IntonationSubTab;
  subTabTriggerNonce?: number;
}

const TOLERANCE_PRESETS = [
  { value: 25, label: "严格 (±25c)" },
  { value: 35, label: "练唱 (±35c)" },
  { value: 40, label: "宽松 (±40c)" },
] as const;

function getStatusBadgeClasses(status: NoteIntonationStatus): string {
  switch (status) {
    case "in_tune":
      return "border-patina/30 bg-patina-tint text-patina";
    case "slightly_sharp":
    case "slightly_flat":
      return "border-[#C78A28]/35 bg-[#FDF7EC] text-[#9A6712]";
    case "sharp":
    case "flat":
    case "wrong_note":
      return "border-burgundy/30 bg-burgundy-tint text-burgundy";
  }
}

function formatPitchTendency(tendency: PitchTendency): {
  label: string;
  tone: string;
} {
  switch (tendency) {
    case "tends_sharp":
      return { label: "整体偏高", tone: "text-[#9A6712]" };
    case "tends_flat":
      return { label: "整体偏低", tone: "text-burgundy" };
    case "balanced":
      return { label: "音心均衡", tone: "text-patina" };
  }
}

export function IntonationStudio({
  songDetail,
  activeKey,
  semitoneShift,
  onApplySemitoneShift,
  onBackToSheet,
  initialSubTab = "intonation",
  subTabTriggerNonce = 0,
}: IntonationStudioProps) {
  const isStandalone = songDetail === null;
  const hasSongReference = Boolean(
    songDetail &&
      (songDetail.source_type === "audio" ||
        getSongAsset(songDetail, "vocal_pitch_npy")),
  );

  const keySelectId = useId();
  const alignOrigKeyId = useId();
  const refUploadId = useId();
  const compensateCheckboxId = useId();

  const vocalRecorderRef = useRef<VocalRecorderHandle>(null);

  // Sub-tab navigation synced with KeyBusBar triggers
  const [subTab, setSubTab] = useState<IntonationSubTab>(initialSubTab);
  useEffect(() => {
    setSubTab(initialSubTab);
  }, [initialSubTab, subTabTriggerNonce]);

  // Shared vocal recording / upload state across both sub-tabs
  const [vocalFile, setVocalFile] = useState<File | null>(null);
  const [vocalCurrentTime, setVocalCurrentTime] = useState(0);
  const [vocalIsPlaying, setVocalIsPlaying] = useState(false);

  // Optional reference audio file in standalone mode
  const [referenceFile, setReferenceFile] = useState<File | null>(null);

  // Intonation analysis parameters
  const [songEvalMode, setSongEvalMode] = useState<"dtw" | "key_scale">(
    hasSongReference ? "dtw" : "key_scale",
  );
  const [selectedKey, setSelectedKey] = useState<string>(() => {
    const canonical = toCanonicalKeyOption(activeKey, activeKey);
    return canonical || "";
  });
  const [compensateTuning, setCompensateTuning] = useState<boolean>(
    hasSongReference,
  );
  const [toleranceCents, setToleranceCents] = useState<number>(25);

  // Intonation report state
  const [analyzingIntonation, setAnalyzingIntonation] = useState(false);
  const [intonationError, setIntonationError] = useState<string | null>(null);
  const [report, setReport] = useState<IntonationReportResponse | null>(null);
  const [activeWindow, setActiveWindow] = useState<{
    startSec: number;
    endSec: number;
  } | null>(null);

  // Sing-a-phrase key alignment state
  const [alignOriginalKey, setAlignOriginalKey] = useState<string>(() => {
    const canonical = toCanonicalKeyOption(
      songDetail?.original_key ?? activeKey,
      songDetail?.original_key ?? activeKey,
    );
    return canonical || "";
  });
  const [aligningKey, setAligningKey] = useState(false);
  const [alignError, setAlignError] = useState<string | null>(null);
  const [alignResult, setAlignResult] = useState<VocalAlignmentResponse | null>(
    null,
  );

  // Reset song-scoped state cleanly when switching songs
  useEffect(() => {
    const defaultDtw = Boolean(
      songDetail &&
        (songDetail.source_type === "audio" ||
          getSongAsset(songDetail, "vocal_pitch_npy")),
    );
    setSongEvalMode(defaultDtw ? "dtw" : "key_scale");
    setCompensateTuning(defaultDtw);
    const nextKey = toCanonicalKeyOption(activeKey, activeKey);
    setSelectedKey(nextKey || "");
    const nextOrig = toCanonicalKeyOption(
      songDetail?.original_key ?? activeKey,
      songDetail?.original_key ?? activeKey,
    );
    setAlignOriginalKey(nextOrig || "");
    setReport(null);
    setIntonationError(null);
    setAlignResult(null);
    setAlignError(null);
    setActiveWindow(null);
  }, [songDetail?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // Determine effective DTW vs key_scale mode for current controls
  const usingDtwMode = isStandalone
    ? referenceFile !== null
    : hasSongReference && songEvalMode === "dtw";

  const handleToggleSongEvalMode = (nextMode: "dtw" | "key_scale") => {
    setSongEvalMode(nextMode);
    // Explicitly match backend defaults: reference_dtw -> ON, key_scale -> OFF
    setCompensateTuning(nextMode === "dtw");
  };

  const handleReferenceFileChange = (file: File | null) => {
    setReferenceFile(file);
    if (isStandalone) {
      setCompensateTuning(file !== null);
    }
  };

  const runIntonationAnalysis = useCallback(
    async (overrideCompensate?: boolean) => {
      if (!vocalFile) {
        setIntonationError("请先录制或上传一段清唱音频。");
        return;
      }

      const compValue =
        overrideCompensate !== undefined
          ? overrideCompensate
          : compensateTuning;

      setAnalyzingIntonation(true);
      setIntonationError(null);
      setActiveWindow(null);

      try {
        let nextReport: IntonationReportResponse;
        if (!isStandalone && songDetail && songEvalMode === "dtw" && hasSongReference) {
          nextReport = await analyzeSongIntonation(songDetail.id, {
            vocal_file: vocalFile,
            original_key: songDetail.original_key ?? undefined,
            compensate_tuning: compValue,
            include_contour: true,
            use_song_audio: true,
          });
        } else {
          nextReport = await analyzeIntonationStandalone({
            vocal_file: vocalFile,
            reference_file: isStandalone ? referenceFile ?? undefined : undefined,
            key: selectedKey || undefined,
            original_key: songDetail?.original_key ?? undefined,
            compensate_tuning: compValue,
            include_contour: true,
          });
        }
        setReport(nextReport);
      } catch (err) {
        setIntonationError(resolveApiError(err));
      } finally {
        setAnalyzingIntonation(false);
      }
    },
    [
      compensateTuning,
      hasSongReference,
      isStandalone,
      referenceFile,
      selectedKey,
      songDetail,
      songEvalMode,
      vocalFile,
    ],
  );

  const handleToggleCompensate = (nextChecked: boolean) => {
    setCompensateTuning(nextChecked);
    if (report && vocalFile && !analyzingIntonation) {
      void runIntonationAnalysis(nextChecked);
    }
  };

  const runKeyAlignment = useCallback(async () => {
    if (!vocalFile) {
      setAlignError("请先录制或上传一段清唱音频（建议 5–15 秒主歌或副歌）。");
      return;
    }

    setAligningKey(true);
    setAlignError(null);

    try {
      let res: VocalAlignmentResponse;
      if (!isStandalone && songDetail) {
        res = await alignSongVocal(songDetail.id, {
          vocal_file: vocalFile,
          original_key: songDetail.original_key ?? undefined,
          use_song_audio: hasSongReference,
        });
      } else {
        res = await alignVocalStandalone({
          vocal_file: vocalFile,
          reference_file: referenceFile ?? undefined,
          original_key: alignOriginalKey || undefined,
        });
      }
      setAlignResult(res);
    } catch (err) {
      setAlignError(resolveApiError(err));
    } finally {
      setAligningKey(false);
    }
  }, [
    alignOriginalKey,
    hasSongReference,
    isStandalone,
    referenceFile,
    songDetail,
    vocalFile,
  ]);

  // Zero-latency client-side tolerance recalculation
  const liveTolerance = useMemo(() => {
    if (!report) return null;
    return recomputeReportTolerance(report, toleranceCents);
  }, [report, toleranceCents]);

  const handleVocalFileChanged = (nextFile: File | null) => {
    setVocalFile(nextFile);
    setIntonationError(null);
    setAlignError(null);
    if (!nextFile) {
      setReport(null);
      setAlignResult(null);
      setActiveWindow(null);
    }
  };

  const handleFocusAndReplay = (startSec: number, endSec: number, durationSec: number) => {
    setActiveWindow({ startSec, endSec });
    vocalRecorderRef.current?.seekAndPlay(Math.max(0, startSec - 0.5), durationSec);
  };

  const handleApplyAndReturn = (shift: number) => {
    onApplySemitoneShift(shift);
    onBackToSheet?.();
  };

  return (
    <div className="mx-auto max-w-5xl px-4 lg:px-8 py-6 space-y-5">
      <div className="rounded-2xl border border-stone bg-surface p-5 lg:p-6 shadow-xs space-y-5">
        {/* Studio Header */}
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-stone/70 pb-4">
          <div className="space-y-1">
            <div className="inline-flex items-center gap-1.5 rounded-full bg-patina-tint px-2.5 py-0.5 text-[11px] font-semibold text-patina">
              <Mic className="h-3.5 w-3.5" aria-hidden="true" />
              {isStandalone ? "独立清唱测评工作台" : "随曲音准练唱与智能定调"}
            </div>
            {isStandalone ? (
              <h1 className="font-serif text-xl font-bold text-ink">
                独立清唱音准测评 (Intonation Studio)
              </h1>
            ) : (
              <h2 className="font-serif text-xl font-bold text-ink">
                《{songDetail.title}》· 音准练唱与唱一句定调
              </h2>
            )}
            <p className="text-xs text-muted">
              {isStandalone
                ? "一次录音或上传，即可同时用于逐音音准可视化分析（支持首调简谱标尺）与调式音域识别。"
                : "录制或上传清唱片段，可与原曲人声旋律 DTW 精准比对，或一键匹配最适合你音域的移调方案。"}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {!isStandalone && (
              <div className="inline-flex items-center gap-1.5 rounded-lg border border-stone bg-paper px-2.5 py-1.5 text-xs">
                <span className="text-muted">当前调性:</span>
                <span className="font-mono font-semibold text-ink">
                  {activeKey || "自动"}
                </span>
                {semitoneShift !== 0 && (
                  <span className="rounded bg-burgundy-tint px-1.5 py-0.5 font-mono text-[11px] font-semibold text-burgundy tabular-nums">
                    {semitoneShift > 0 ? `+${semitoneShift}` : semitoneShift} st
                  </span>
                )}
              </div>
            )}

            {!isStandalone && onBackToSheet && (
              <button
                type="button"
                onClick={onBackToSheet}
                className="inline-flex items-center gap-1.5 rounded-lg border border-stone bg-paper px-3 py-1.5 text-xs font-medium text-ink hover:border-burgundy hover:text-burgundy transition-colors"
              >
                <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
                返回弹唱谱
              </button>
            )}
          </div>
        </div>

        {/* Shared VocalRecorder at top */}
        <VocalRecorder
          ref={vocalRecorderRef}
          vocalFile={vocalFile}
          onVocalFileChange={handleVocalFileChanged}
          onTimeUpdate={setVocalCurrentTime}
          onPlayStateChange={setVocalIsPlaying}
          disabled={analyzingIntonation || aligningKey}
        />

        {/* Sub-Tab Switcher */}
        <div
          role="tablist"
          aria-label="Intonation Studio 功能子页"
          className="inline-flex w-full sm:w-auto items-center rounded-xl border border-stone bg-panel p-1 text-xs"
        >
          <button
            type="button"
            role="tab"
            aria-selected={subTab === "intonation"}
            onClick={() => setSubTab("intonation")}
            className={`flex-1 sm:flex-initial inline-flex items-center justify-center gap-1.5 rounded-lg px-4 py-2 font-semibold transition-colors ${
              subTab === "intonation"
                ? "bg-surface text-burgundy shadow-2xs"
                : "text-muted hover:text-ink"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
            音准可视化分析
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subTab === "align"}
            onClick={() => setSubTab("align")}
            className={`flex-1 sm:flex-initial inline-flex items-center justify-center gap-1.5 rounded-lg px-4 py-2 font-semibold transition-colors ${
              subTab === "align"
                ? "bg-surface text-patina shadow-2xs"
                : "text-muted hover:text-ink"
            }`}
          >
            <Wand2 className="h-3.5 w-3.5" aria-hidden="true" />
            唱一句定调
          </button>
        </div>

        {/* ==================== SUB-TAB 1: INTONATION VISUALIZATION ==================== */}
        {subTab === "intonation" && (
          <div className="space-y-5">
            {/* Analysis Controls Bar */}
            <div className="rounded-xl border border-stone/85 bg-paper/65 p-4 space-y-3.5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                {/* Mode / Key Controls */}
                <div className="flex flex-wrap items-center gap-3">
                  {!isStandalone && hasSongReference && (
                    <div
                      role="group"
                      aria-label="随曲音准评判基准"
                      className="inline-flex items-center rounded-lg border border-stone bg-panel p-0.5 text-xs"
                    >
                      <button
                        type="button"
                        aria-pressed={songEvalMode === "dtw"}
                        onClick={() => handleToggleSongEvalMode("dtw")}
                        className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                          songEvalMode === "dtw"
                            ? "bg-surface text-burgundy shadow-2xs"
                            : "text-muted hover:text-ink"
                        }`}
                      >
                        原曲旋律对位 (DTW)
                      </button>
                      <button
                        type="button"
                        aria-pressed={songEvalMode === "key_scale"}
                        onClick={() => handleToggleSongEvalMode("key_scale")}
                        className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                          songEvalMode === "key_scale"
                            ? "bg-surface text-burgundy shadow-2xs"
                            : "text-muted hover:text-ink"
                        }`}
                      >
                        仅按调式评判 (key_scale)
                      </button>
                    </div>
                  )}

                  {/* Key Picker for key_scale mode */}
                  {(isStandalone ||
                    !hasSongReference ||
                    songEvalMode === "key_scale") && (
                    <div className="inline-flex items-center gap-2 rounded-lg border border-stone bg-surface px-2.5 py-1 text-xs">
                      <label
                        htmlFor={keySelectId}
                        className="text-muted font-medium"
                      >
                        评判调性:
                      </label>
                      <select
                        id={keySelectId}
                        value={selectedKey}
                        onChange={(e) => setSelectedKey(e.target.value)}
                        className="rounded bg-transparent font-mono text-xs font-semibold text-burgundy focus:outline-none"
                      >
                        <option value="">自动识别 (Auto)</option>
                        {ALL_24_KEYS.map((k) => (
                          <option key={k} value={k}>
                            {k}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}

                  {/* Optional Reference Track Upload in Standalone Mode */}
                  {isStandalone && (
                    <div className="inline-flex items-center gap-1.5">
                      {!referenceFile ? (
                        <>
                          <label
                            htmlFor={refUploadId}
                            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-stone bg-surface px-2.5 py-1.5 text-xs font-medium text-ink hover:border-patina hover:text-patina transition-colors"
                          >
                            <FileAudio
                              className="h-3.5 w-3.5 text-patina"
                              aria-hidden="true"
                            />
                            可选：上传参考原唱 (DTW)
                          </label>
                          <input
                            id={refUploadId}
                            type="file"
                            accept=".wav,.mp3,.m4a,.webm,.ogg,.flac,audio/*"
                            onChange={(e) => {
                              handleReferenceFileChange(
                                e.target.files?.[0] ?? null,
                              );
                              e.target.value = "";
                            }}
                            className="visually-hidden"
                          />
                        </>
                      ) : (
                        <div className="inline-flex items-center gap-1.5 rounded-lg border border-patina/35 bg-patina-tint px-2.5 py-1 text-xs text-patina">
                          <FileAudio className="h-3.5 w-3.5" aria-hidden="true" />
                          <span className="max-w-[160px] truncate font-medium">
                            参考: {referenceFile.name}
                          </span>
                          <button
                            type="button"
                            aria-label="移除参考原唱音频"
                            onClick={() => handleReferenceFileChange(null)}
                            className="rounded p-0.5 hover:bg-surface/60 text-burgundy"
                          >
                            <Trash2 className="h-3 w-3" aria-hidden="true" />
                          </button>
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {/* Analyze Action Button */}
                <button
                  type="button"
                  disabled={!vocalFile || analyzingIntonation}
                  onClick={() => void runIntonationAnalysis()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-burgundy px-4 py-2 text-xs font-semibold text-white hover:bg-burgundy-hover disabled:opacity-45 disabled:cursor-not-allowed transition-colors shadow-xs"
                >
                  {analyzingIntonation ? (
                    <Loader2
                      className="h-3.5 w-3.5 animate-spin"
                      aria-hidden="true"
                    />
                  ) : (
                    <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  {analyzingIntonation
                    ? "正在追踪音高曲线…"
                    : report
                      ? "重新分析音准"
                      : "开始音准分析"}
                </button>
              </div>

              {/* Second row: Tuning Compensation + Zero-Latency Tolerance Preset */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-stone/60 pt-3">
                <div className="flex flex-wrap items-center gap-3">
                  <label
                    htmlFor={compensateCheckboxId}
                    className="inline-flex cursor-pointer items-center gap-2 text-xs text-ink"
                  >
                    <input
                      id={compensateCheckboxId}
                      type="checkbox"
                      checked={compensateTuning}
                      onChange={(e) => handleToggleCompensate(e.target.checked)}
                      disabled={analyzingIntonation}
                      className="h-4 w-4 rounded border-stone accent-burgundy"
                    />
                    <span className="font-medium">
                      补偿全局音准中心偏移
                    </span>
                    <span className="text-[11px] text-muted">
                      (
                      {usingDtwMode
                        ? "DTW 默认开启"
                        : "清唱默认关闭 · A4=440Hz"}
                      )
                    </span>
                  </label>

                  {report && (
                    <span
                      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium tabular-nums ${
                        Math.abs(report.tuning_offset_cents) >= 15
                          ? "border-[#C78A28]/40 bg-[#FDF7EC] text-[#9A6712]"
                          : "border-stone bg-surface text-muted"
                      }`}
                    >
                      A4 偏移{" "}
                      {report.tuning_offset_cents > 0 ? "+" : ""}
                      {report.tuning_offset_cents.toFixed(1)}c ·{" "}
                      {report.tuning_compensated ? "已补偿" : "未补偿"}
                    </span>
                  )}
                </div>

                {/* Zero-Latency Client-Side Tolerance Preset Switch */}
                <div className="flex items-center gap-2">
                  <span className="inline-flex items-center gap-1 text-[11px] font-medium text-muted">
                    <Sliders className="h-3 w-3" aria-hidden="true" />
                    容差预设 (即时重算):
                  </span>
                  <div
                    role="group"
                    aria-label="音准容差预设"
                    className="inline-flex items-center rounded-lg border border-stone bg-panel p-0.5 text-[11px]"
                  >
                    {TOLERANCE_PRESETS.map((preset) => {
                      const active = toleranceCents === preset.value;
                      return (
                        <button
                          key={preset.value}
                          type="button"
                          aria-pressed={active}
                          onClick={() => setToleranceCents(preset.value)}
                          className={`rounded-md px-2.5 py-1 font-medium tabular-nums transition-colors ${
                            active
                              ? "bg-surface text-patina shadow-2xs font-semibold"
                              : "text-muted hover:text-ink"
                          }`}
                        >
                          {preset.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            </div>

            {intonationError && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-xl border border-burgundy/35 bg-burgundy-tint px-4 py-3 text-xs text-burgundy"
              >
                <AlertCircle
                  className="mt-0.5 h-4 w-4 shrink-0"
                  aria-hidden="true"
                />
                <span>{intonationError}</span>
              </div>
            )}

            {/* Empty Prompt before analysis */}
            {!report && !analyzingIntonation && (
              <div className="rounded-2xl border border-dashed border-stone bg-paper/50 px-6 py-10 text-center space-y-2">
                <p className="font-serif text-base font-semibold text-ink">
                  {vocalFile
                    ? "清唱音频已就绪，点击右上角「开始音准分析」"
                    : "请先在上方录制或上传一段清唱音频"}
                </p>
                <p className="mx-auto max-w-lg text-xs leading-relaxed text-muted">
                  分析完成后将呈现高分屏音高轮廓图（附带首调简谱标尺）、逐音 cents 偏差、全局音心偏移诊断与可直接点击回听的高亮教练卡片。
                </p>
              </div>
            )}

            {/* Results Dashboard */}
            {report && liveTolerance && (
              <div className="space-y-5">
                {/* KPI Summary Grid */}
                <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2.5">
                  <div className="rounded-xl border border-stone bg-paper/75 p-3">
                    <div className="text-[11px] text-muted">综合评分</div>
                    <div className="mt-1 font-mono text-2xl font-bold text-burgundy tabular-nums">
                      {report.overall_score.toFixed(1)}
                    </div>
                    <div className="text-[10px] text-muted">满分 100</div>
                  </div>

                  <div className="rounded-xl border border-patina/30 bg-patina-tint/60 p-3">
                    <div className="text-[11px] text-patina font-medium">
                      音准命中率 (±{toleranceCents}c)
                    </div>
                    <div className="mt-1 font-mono text-2xl font-bold text-patina tabular-nums">
                      {Math.round(liveTolerance.inTuneRatio * 100)}%
                    </div>
                    <div className="font-mono text-[10px] text-patina/85 tabular-nums">
                      {liveTolerance.inTuneCount}/{report.note_count} 音合格
                    </div>
                  </div>

                  <div className="rounded-xl border border-stone bg-paper/75 p-3">
                    <div className="text-[11px] text-muted">调内音比例</div>
                    <div className="mt-1 font-mono text-xl font-bold text-ink tabular-nums">
                      {Math.round(report.scale_adherence_ratio * 100)}%
                    </div>
                    <div className="font-mono text-[10px] text-muted truncate">
                      {report.jianpu_key_header}
                    </div>
                  </div>

                  <div className="rounded-xl border border-stone bg-paper/75 p-3">
                    <div className="text-[11px] text-muted">平均绝对误差</div>
                    <div className="mt-1 font-mono text-xl font-bold text-ink tabular-nums">
                      ±{report.mean_abs_cents_error.toFixed(1)}c
                    </div>
                    <div className="text-[10px] text-muted">cents</div>
                  </div>

                  <div className="rounded-xl border border-stone bg-paper/75 p-3">
                    <div className="text-[11px] text-muted">音稳中位抖动</div>
                    <div className="mt-1 font-mono text-xl font-bold text-ink tabular-nums">
                      ±{report.median_stability_cents.toFixed(1)}c
                    </div>
                    <div className="text-[10px] text-muted">核心稳定性</div>
                  </div>

                  <div className="rounded-xl border border-stone bg-paper/75 p-3">
                    <div className="text-[11px] text-muted">音高倾向</div>
                    <div
                      className={`mt-1 text-base font-bold ${
                        formatPitchTendency(report.pitch_tendency).tone
                      }`}
                    >
                      {formatPitchTendency(report.pitch_tendency).label}
                    </div>
                    <div className="font-mono text-[10px] text-muted">
                      {report.mode === "reference_dtw"
                        ? "DTW 对位"
                        : "调式音阶"}
                    </div>
                  </div>

                  <div className="col-span-2 sm:col-span-4 lg:col-span-1 rounded-xl border border-stone bg-paper/75 p-3">
                    <div className="text-[11px] text-muted">实唱音域</div>
                    <div className="mt-1 font-mono text-base font-bold text-ink tabular-nums">
                      {report.vocal_range.min_note}–{report.vocal_range.max_note}
                    </div>
                    <div className="font-mono text-[10px] text-muted tabular-nums">
                      有效 {report.vocal_range.voiced_duration_sec.toFixed(1)}s
                    </div>
                  </div>
                </div>

                {/* Backend Coaching Summary */}
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-stone bg-panel/60 px-4 py-2.5 text-xs text-ink">
                  <div className="flex items-start gap-2">
                    <CheckCircle2
                      className="mt-0.5 h-4 w-4 shrink-0 text-patina"
                      aria-hidden="true"
                    />
                    <p className="leading-relaxed">{report.summary}</p>
                  </div>
                  {report.pitch_engine && (
                    <span className="rounded-full border border-stone bg-surface px-2 py-0.5 font-mono text-[10px] text-muted">
                      Engine: {report.pitch_engine}
                    </span>
                  )}
                </div>

                {/* Interactive Pitch Contour Canvas */}
                <PitchContourCanvas
                  report={report}
                  toleranceCents={toleranceCents}
                  currentTime={vocalCurrentTime}
                  isPlaying={vocalIsPlaying}
                  activeWindow={activeWindow}
                  onSeekAndPlay={(timeSec) => {
                    setActiveWindow(null);
                    vocalRecorderRef.current?.seekAndPlay(timeSec);
                  }}
                />

                {/* Top Coaching Highlights */}
                {report.highlights.length > 0 && (
                  <section
                    aria-label="重点改进建议片段"
                    className="space-y-2.5"
                  >
                    <div className="flex items-center justify-between">
                      <h3 className="font-serif text-sm font-bold text-ink">
                        重点偏音片段（点击立即定位并试听 ~2.5s）
                      </h3>
                      {activeWindow && (
                        <button
                          type="button"
                          onClick={() => setActiveWindow(null)}
                          className="text-[11px] text-muted hover:text-burgundy"
                        >
                          清除画布聚焦框
                        </button>
                      )}
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                      {report.highlights.map((hl, idx) => {
                        const isFocused =
                          activeWindow?.startSec === hl.start_sec &&
                          activeWindow?.endSec === hl.end_sec;
                        return (
                          <button
                            key={`${hl.start_sec}-${idx}`}
                            type="button"
                            onClick={() =>
                              handleFocusAndReplay(
                                hl.start_sec,
                                hl.end_sec,
                                2.5,
                              )
                            }
                            className={`text-left rounded-xl border p-3 transition-colors space-y-1.5 ${
                              isFocused
                                ? "border-burgundy bg-burgundy-tint/60 shadow-2xs"
                                : "border-stone bg-paper/75 hover:border-burgundy/60 hover:bg-surface"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2 text-xs">
                              <div className="flex items-center gap-2">
                                <span className="inline-flex h-6 w-6 items-center justify-center rounded-full bg-burgundy-tint text-burgundy">
                                  <Play
                                    className="h-3 w-3 translate-x-[1px]"
                                    aria-hidden="true"
                                  />
                                </span>
                                <span className="font-mono font-semibold text-ink tabular-nums">
                                  {hl.start_sec.toFixed(1)}s –{" "}
                                  {hl.end_sec.toFixed(1)}s
                                </span>
                                <span className="rounded bg-panel px-1.5 py-0.5 font-mono text-[11px] font-bold text-patina">
                                  简谱 {hl.jianpu_degree}
                                </span>
                              </div>

                              <span
                                className={`rounded-full border px-2 py-0.5 font-mono text-[11px] font-semibold tabular-nums ${getStatusBadgeClasses(
                                  hl.status,
                                )}`}
                              >
                                {hl.cents_error > 0 ? "+" : ""}
                                {hl.cents_error.toFixed(0)}c
                              </span>
                            </div>

                            <div className="flex items-center gap-1.5 font-mono text-xs text-ink pl-8">
                              <span className="text-patina font-semibold">
                                目标 {hl.expected_note}
                              </span>
                              <ArrowRight
                                className="h-3 w-3 text-muted"
                                aria-hidden="true"
                              />
                              <span className="text-burgundy font-semibold">
                                实唱 {hl.sung_note}
                              </span>
                            </div>

                            <p className="text-[11px] text-muted pl-8 leading-snug">
                              {hl.message}
                            </p>
                          </button>
                        );
                      })}
                    </div>
                  </section>
                )}

                {/* Accessible Collapsible Semantic Note Table */}
                <details className="group rounded-xl border border-stone bg-paper/60">
                  <summary className="flex cursor-pointer list-none items-center gap-2 px-4 py-3 text-xs font-semibold text-ink hover:bg-panel/60 rounded-xl transition-colors">
                    <ChevronRight
                      className="h-4 w-4 text-muted transition-transform group-open:rotate-90"
                      aria-hidden="true"
                    />
                    <span>
                      展开逐音音准明细表（共 {report.notes.length} 音 · 容差 ±
                      {toleranceCents}c 下 {liveTolerance.inTuneCount} 音合格）
                    </span>
                  </summary>

                  <div className="border-t border-stone/70 p-3">
                    <div
                      tabIndex={0}
                      role="region"
                      aria-label="逐音音准明细表"
                      className="max-h-96 overflow-auto rounded-lg border border-stone bg-surface"
                    >
                      <table className="w-full border-collapse text-left text-xs">
                        <caption className="visually-hidden">
                          逐音音准分析明细，包含起止时间、简谱音级、目标音、实唱音、音分偏差与当前容差状态
                        </caption>
                        <thead className="sticky top-0 z-10 bg-panel text-[11px] font-semibold text-muted border-b border-stone">
                          <tr>
                            <th scope="col" className="px-3 py-2">
                              时间段
                            </th>
                            <th scope="col" className="px-3 py-2">
                              简谱
                            </th>
                            <th scope="col" className="px-3 py-2">
                              目标音高
                            </th>
                            <th scope="col" className="px-3 py-2">
                              实唱音高
                            </th>
                            <th scope="col" className="px-3 py-2">
                              音分偏差
                            </th>
                            <th scope="col" className="px-3 py-2">
                              稳定度
                            </th>
                            <th scope="col" className="px-3 py-2">
                              判定 (±{toleranceCents}c)
                            </th>
                            <th scope="col" className="px-3 py-2 text-right">
                              试听
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-stone/60">
                          {report.notes.map((note, idx) => {
                            const liveStatus = liveTolerance.noteStatuses[idx];
                            const isRowActive =
                              activeWindow?.startSec === note.start_sec &&
                              activeWindow?.endSec === note.end_sec;
                            return (
                              <tr
                                key={`${note.start_sec}-${idx}`}
                                className={`transition-colors ${
                                  isRowActive
                                    ? "bg-burgundy-tint/50"
                                    : "hover:bg-paper/70"
                                }`}
                              >
                                <td className="px-3 py-2 font-mono tabular-nums text-ink whitespace-nowrap">
                                  {note.start_sec.toFixed(2)}s –{" "}
                                  {note.end_sec.toFixed(2)}s
                                </td>
                                <td className="px-3 py-2 font-mono font-bold text-patina">
                                  {note.jianpu_degree}
                                </td>
                                <td className="px-3 py-2 font-mono text-ink">
                                  {note.expected_note}
                                </td>
                                <td className="px-3 py-2 font-mono text-ink">
                                  {note.sung_note}
                                </td>
                                <td
                                  className={`px-3 py-2 font-mono font-semibold tabular-nums ${
                                    liveStatus === "in_tune"
                                      ? "text-patina"
                                      : liveStatus === "slightly_sharp" ||
                                          liveStatus === "slightly_flat"
                                        ? "text-[#9A6712]"
                                        : "text-burgundy"
                                  }`}
                                >
                                  {note.cents_error > 0 ? "+" : ""}
                                  {note.cents_error.toFixed(1)}c
                                </td>
                                <td className="px-3 py-2 font-mono text-muted tabular-nums">
                                  ±{note.stability_cents.toFixed(1)}c
                                </td>
                                <td className="px-3 py-2">
                                  <span
                                    className={`inline-flex rounded-full border px-2 py-0.5 text-[11px] font-medium ${getStatusBadgeClasses(
                                      liveStatus,
                                    )}`}
                                  >
                                    {formatIntonationStatusLabel(liveStatus)}
                                  </span>
                                </td>
                                <td className="px-3 py-2 text-right">
                                  <button
                                    type="button"
                                    aria-label={`试听 ${note.start_sec.toFixed(2)} 秒处音符 ${note.expected_note}`}
                                    onClick={() =>
                                      handleFocusAndReplay(
                                        note.start_sec,
                                        note.end_sec,
                                        Math.max(
                                          1.2,
                                          note.end_sec - note.start_sec + 0.6,
                                        ),
                                      )
                                    }
                                    className="inline-flex items-center gap-1 rounded-lg border border-stone bg-paper px-2 py-1 text-[11px] font-medium text-ink hover:border-burgundy hover:text-burgundy transition-colors"
                                  >
                                    <Play
                                      className="h-3 w-3"
                                      aria-hidden="true"
                                    />
                                    试听
                                  </button>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </details>
              </div>
            )}
          </div>
        )}

        {/* ==================== SUB-TAB 2: SING-A-PHRASE KEY ALIGNMENT ==================== */}
        {subTab === "align" && (
          <div className="space-y-5">
            {/* Alignment Controls */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-stone/85 bg-paper/65 p-4">
              <div className="flex flex-wrap items-center gap-3">
                {isStandalone ? (
                  <>
                    <div className="inline-flex items-center gap-2 rounded-lg border border-stone bg-surface px-2.5 py-1 text-xs">
                      <label
                        htmlFor={alignOrigKeyId}
                        className="text-muted font-medium"
                      >
                        原曲基准调 (可选):
                      </label>
                      <select
                        id={alignOrigKeyId}
                        value={alignOriginalKey}
                        onChange={(e) => setAlignOriginalKey(e.target.value)}
                        className="rounded bg-transparent font-mono text-xs font-semibold text-burgundy focus:outline-none"
                      >
                        <option value="">不指定（仅识别实唱调性）</option>
                        {ALL_24_KEYS.map((k) => (
                          <option key={k} value={k}>
                            {k}
                          </option>
                        ))}
                      </select>
                    </div>

                    {!referenceFile ? (
                      <label
                        htmlFor={refUploadId}
                        className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-stone bg-surface px-2.5 py-1.5 text-xs font-medium text-ink hover:border-patina hover:text-patina transition-colors"
                      >
                        <FileAudio
                          className="h-3.5 w-3.5 text-patina"
                          aria-hidden="true"
                        />
                        可选：上传原曲片段 (DTW 对齐)
                        <input
                          id={refUploadId}
                          type="file"
                          accept=".wav,.mp3,.m4a,.webm,.ogg,.flac,audio/*"
                          onChange={(e) => {
                            handleReferenceFileChange(
                              e.target.files?.[0] ?? null,
                            );
                            e.target.value = "";
                          }}
                          className="visually-hidden"
                        />
                      </label>
                    ) : (
                      <div className="inline-flex items-center gap-1.5 rounded-lg border border-patina/35 bg-patina-tint px-2.5 py-1 text-xs text-patina">
                        <FileAudio className="h-3.5 w-3.5" aria-hidden="true" />
                        <span className="max-w-[160px] truncate font-medium">
                          参考: {referenceFile.name}
                        </span>
                        <button
                          type="button"
                          aria-label="移除参考原唱音频"
                          onClick={() => handleReferenceFileChange(null)}
                          className="rounded p-0.5 hover:bg-surface/60 text-burgundy"
                        >
                          <Trash2 className="h-3 w-3" aria-hidden="true" />
                        </button>
                      </div>
                    )}
                  </>
                ) : (
                  <div className="flex flex-wrap items-center gap-2 text-xs text-ink">
                    <Compass
                      className="h-4 w-4 text-patina"
                      aria-hidden="true"
                    />
                    <span>
                      将清唱旋律与《{songDetail.title}》
                      {hasSongReference
                        ? "原曲人声主旋律进行 DTW 精准比对"
                        : "当前调性色度特征进行匹配"}
                    </span>
                  </div>
                )}
              </div>

              <button
                type="button"
                disabled={!vocalFile || aligningKey}
                onClick={() => void runKeyAlignment()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-patina px-4 py-2 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-45 disabled:cursor-not-allowed transition-opacity shadow-xs"
              >
                {aligningKey ? (
                  <Loader2
                    className="h-3.5 w-3.5 animate-spin"
                    aria-hidden="true"
                  />
                ) : (
                  <Wand2 className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                {aligningKey
                  ? "正在匹配调性…"
                  : alignResult
                    ? "重新唱一句定调"
                    : "开始智能定调"}
              </button>
            </div>

            {alignError && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-xl border border-burgundy/35 bg-burgundy-tint px-4 py-3 text-xs text-burgundy"
              >
                <AlertCircle
                  className="mt-0.5 h-4 w-4 shrink-0"
                  aria-hidden="true"
                />
                <span>{alignError}</span>
              </div>
            )}

            {!alignResult && !aligningKey && (
              <div className="rounded-2xl border border-dashed border-stone bg-paper/50 px-6 py-10 text-center space-y-2">
                <p className="font-serif text-base font-semibold text-ink">
                  {vocalFile
                    ? "清唱音频已就绪，点击「开始智能定调」匹配最适调性"
                    : "用你最舒服的音域清唱一句副歌，AI 自动帮你定调"}
                </p>
                <p className="mx-auto max-w-lg text-xs leading-relaxed text-muted">
                  系统将返回你的音域范围、最佳匹配乐句时间段、目标调性、升降半音数与八度差，并可一键应用至弹唱谱。
                </p>
              </div>
            )}

            {alignResult && (
              <div className="rounded-2xl border border-stone bg-paper/75 p-5 space-y-5">
                {/* Top Mode & Confidence Header */}
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-stone/70 pb-4">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${
                        alignResult.mode === "dtw"
                          ? "border-patina/35 bg-patina-tint text-patina"
                          : "border-[#C78A28]/35 bg-[#FDF7EC] text-[#9A6712]"
                      }`}
                    >
                      {alignResult.mode === "dtw"
                        ? "DTW 精准对齐"
                        : "色度兜底 (Chroma Fallback)"}
                    </span>
                    {alignResult.pitch_engine && (
                      <span className="rounded-full border border-stone bg-surface px-2.5 py-0.5 font-mono text-[11px] text-muted">
                        {alignResult.pitch_engine}
                      </span>
                    )}
                  </div>

                  {/* Confidence Meter */}
                  <div className="flex items-center gap-2.5 min-w-[200px]">
                    <span className="text-xs text-muted">定调置信度</span>
                    <div className="h-2 w-28 overflow-hidden rounded-full bg-panel">
                      <div
                        className="h-full bg-patina transition-all duration-300"
                        style={{
                          width: `${Math.round(
                            Math.max(0, Math.min(1, alignResult.confidence)) *
                              100,
                          )}%`,
                        }}
                      />
                    </div>
                    <span className="font-mono text-xs font-bold text-patina tabular-nums">
                      {Math.round(alignResult.confidence * 100)}%
                    </span>
                  </div>
                </div>

                {/* Key Transformation + Shift + Vocal Range Cards */}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
                  {/* Original -> Target Key */}
                  <div className="rounded-xl border border-stone bg-surface p-4 space-y-2">
                    <div className="text-[11px] font-medium text-muted">
                      推荐调性转换
                    </div>
                    <div className="flex flex-wrap items-center gap-2 font-mono text-lg font-bold text-ink">
                      <span className="text-muted">
                        {alignResult.original_key || "清唱基准"}
                      </span>
                      <ArrowRight
                        className="h-4 w-4 text-burgundy"
                        aria-hidden="true"
                      />
                      <span className="text-burgundy">
                        {alignResult.target_key || "未定"}
                      </span>
                    </div>
                    {alignResult.key_signature && (
                      <div className="inline-flex items-center rounded-full border border-stone bg-panel px-2.5 py-0.5 font-mono text-[11px] text-ink">
                        调号:{" "}
                        {formatKeySignatureBadge(alignResult.key_signature)}
                      </div>
                    )}
                  </div>

                  {/* Semitone Shift & Octave Offset */}
                  <div className="rounded-xl border border-stone bg-surface p-4 space-y-2">
                    <div className="text-[11px] font-medium text-muted">
                      建议移调参数
                    </div>
                    <div className="flex items-baseline gap-3">
                      <span className="font-mono text-2xl font-bold text-burgundy tabular-nums">
                        {alignResult.semitone_shift !== null
                          ? `${alignResult.semitone_shift > 0 ? "+" : ""}${alignResult.semitone_shift} 半音`
                          : "—"}
                      </span>
                      <span className="rounded bg-panel px-2 py-0.5 font-mono text-xs text-ink tabular-nums">
                        八度差{" "}
                        {alignResult.octave_offset > 0
                          ? `+${alignResult.octave_offset}`
                          : alignResult.octave_offset}
                      </span>
                    </div>
                    {alignResult.raw_semitone_diff !== null && (
                      <p className="font-mono text-[11px] text-muted tabular-nums">
                        连续半音差:{" "}
                        {alignResult.raw_semitone_diff > 0 ? "+" : ""}
                        {alignResult.raw_semitone_diff.toFixed(2)} st
                      </p>
                    )}
                  </div>

                  {/* Vocal Range & Matched Segment */}
                  <div className="rounded-xl border border-stone bg-surface p-4 space-y-2">
                    <div className="text-[11px] font-medium text-muted">
                      实唱音域与匹配段落
                    </div>
                    <div className="font-mono text-lg font-bold text-ink tabular-nums">
                      {alignResult.vocal_range.min_note} –{" "}
                      {alignResult.vocal_range.max_note}
                    </div>
                    <div className="text-[11px] text-muted space-y-0.5 font-mono tabular-nums">
                      <div>
                        中位音 {alignResult.vocal_range.median_note} · 发声{" "}
                        {alignResult.vocal_range.voiced_duration_sec.toFixed(1)}s
                      </div>
                      {alignResult.matched_segment && (
                        <div className="text-patina font-medium">
                          匹配原曲{" "}
                          {alignResult.matched_segment.start_sec.toFixed(1)}s –{" "}
                          {alignResult.matched_segment.end_sec.toFixed(1)}s (距离{" "}
                          {alignResult.matched_segment.distance.toFixed(2)})
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                {/* Candidate Keys Chips */}
                {alignResult.candidate_keys.length > 0 && (
                  <div className="space-y-2">
                    <div className="text-xs font-medium text-muted">
                      候选调性列表
                      {!isStandalone && "（点击可直接应用该候选移调）"}
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {alignResult.candidate_keys.map((cand) => {
                        const isPrimary =
                          cand.key === alignResult.target_key;
                        const canApply =
                          !isStandalone && cand.suggested_shift !== null;
                        return canApply ? (
                          <button
                            key={cand.key}
                            type="button"
                            onClick={() =>
                              handleApplyAndReturn(cand.suggested_shift!)
                            }
                            className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs transition-colors ${
                              isPrimary
                                ? "border-burgundy bg-burgundy-tint text-burgundy font-semibold"
                                : "border-stone bg-surface text-ink hover:border-burgundy hover:text-burgundy"
                            }`}
                          >
                            <span className="font-mono">{cand.key}</span>
                            <span className="font-mono text-[11px] text-muted tabular-nums">
                              {Math.round(cand.confidence * 100)}%
                            </span>
                            {cand.suggested_shift !== null && (
                              <span className="rounded bg-panel px-1.5 py-0.5 font-mono text-[10px] font-semibold tabular-nums">
                                {cand.suggested_shift > 0
                                  ? `+${cand.suggested_shift}`
                                  : cand.suggested_shift}
                                st
                              </span>
                            )}
                          </button>
                        ) : (
                          <span
                            key={cand.key}
                            className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs ${
                              isPrimary
                                ? "border-patina bg-patina-tint text-patina font-semibold"
                                : "border-stone bg-surface text-ink"
                            }`}
                          >
                            <span className="font-mono">{cand.key}</span>
                            <span className="font-mono text-[11px] text-muted tabular-nums">
                              {Math.round(cand.confidence * 100)}%
                            </span>
                            {cand.suggested_shift !== null && (
                              <span className="rounded bg-panel px-1.5 py-0.5 font-mono text-[10px] text-muted tabular-nums">
                                {cand.suggested_shift > 0
                                  ? `+${cand.suggested_shift}`
                                  : cand.suggested_shift}
                                st
                              </span>
                            )}
                          </span>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Song Mode Prominent Burgundy CTA */}
                {!isStandalone && alignResult.semitone_shift !== null && (
                  <div className="flex flex-wrap items-center justify-between gap-3 border-t border-stone/70 pt-4">
                    <p className="text-xs text-muted">
                      应用后将自动把弹唱谱移调至{" "}
                      <strong className="font-mono text-ink">
                        {alignResult.target_key || "目标调"}
                      </strong>
                      （
                      {alignResult.semitone_shift > 0
                        ? `+${alignResult.semitone_shift}`
                        : alignResult.semitone_shift}{" "}
                      半音）并重新计算最佳变调夹方案。
                    </p>
                    <button
                      type="button"
                      onClick={() =>
                        handleApplyAndReturn(alignResult.semitone_shift!)
                      }
                      className="inline-flex items-center gap-2 rounded-xl bg-burgundy px-5 py-2.5 text-xs font-semibold text-white hover:bg-burgundy-hover transition-colors shadow-sm"
                    >
                      <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
                      应用此移调并返回弹唱谱
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
