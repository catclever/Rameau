import { ArrowLeft, Mic, Music2, Sparkles, Sliders } from "lucide-react";
import type { SongDetailResponse } from "../api/types";

export interface IntonationStudioProps {
  songDetail: SongDetailResponse | null;
  activeKey: string | null;
  semitoneShift: number;
  onApplySemitoneShift: (shift: number) => void;
  onBackToSheet?: () => void;
}

export function IntonationStudio({
  songDetail,
  activeKey,
  semitoneShift,
  onApplySemitoneShift,
  onBackToSheet,
}: IntonationStudioProps) {
  const isStandalone = songDetail === null;

  return (
    <div className="mx-auto max-w-4xl px-4 lg:px-8 py-6">
      <div className="rounded-2xl border border-stone bg-surface p-6 shadow-xs space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-stone/70 pb-4">
          <div className="space-y-1">
            <div className="inline-flex items-center gap-1.5 rounded-full bg-patina-tint px-2.5 py-0.5 text-[11px] font-semibold text-patina">
              <Mic className="h-3.5 w-3.5" aria-hidden="true" />
              {isStandalone ? "独立清唱测评模式" : "随曲练唱与定调工作台"}
            </div>
            {isStandalone ? (
              <h1 className="font-serif text-xl font-bold text-ink">
                独立清唱音准测评 (Intonation Studio)
              </h1>
            ) : (
              <h2 className="font-serif text-xl font-bold text-ink">
                {songDetail.title} · 音准练唱与唱一句定调
              </h2>
            )}
            <p className="text-xs text-muted">
              {isStandalone
                ? "无需导入伴奏，直接清唱即可检测音域、调式与逐音 cents 偏差。"
                : "通过麦克风清唱一句副歌，即可自动匹配原曲主旋律并推荐最顺手的移调/变调夹方案。"}
            </p>
          </div>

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

        {/* Status Summary Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div className="rounded-xl border border-stone/80 bg-paper/70 p-3.5">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-muted">
              <Music2 className="h-3.5 w-3.5 text-burgundy" aria-hidden="true" />
              当前参考调性
            </div>
            <div className="mt-1.5 font-mono text-base font-bold text-ink">
              {activeKey || "自动识别 (Auto)"}
            </div>
          </div>

          <div className="rounded-xl border border-stone/80 bg-paper/70 p-3.5">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-muted">
              <Sliders className="h-3.5 w-3.5 text-patina" aria-hidden="true" />
              当前移调偏移
            </div>
            <div className="mt-1.5 flex items-center justify-between">
              <span className="font-mono text-base font-bold text-ink tabular-nums">
                {semitoneShift > 0 ? `+${semitoneShift}` : semitoneShift} 半音
              </span>
              {!isStandalone && semitoneShift !== 0 && (
                <button
                  type="button"
                  onClick={() => onApplySemitoneShift(0)}
                  className="text-[11px] text-burgundy hover:underline"
                >
                  归零
                </button>
              )}
            </div>
          </div>

          <div className="rounded-xl border border-stone/80 bg-paper/70 p-3.5">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-muted">
              <Sparkles className="h-3.5 w-3.5 text-burgundy" aria-hidden="true" />
              音高引擎通道
            </div>
            <div className="mt-1.5 font-mono text-xs font-semibold text-patina">
              CREPE ONNX / DTW Ready
            </div>
          </div>
        </div>

        {/* Phase 3 Studio Placeholder Canvas Surface */}
        <div className="rounded-2xl border border-dashed border-stone bg-paper/60 px-6 py-10 text-center space-y-2">
          <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-full bg-burgundy-tint text-burgundy">
            <Mic className="h-5 w-5" aria-hidden="true" />
          </div>
          <p className="font-serif text-base font-semibold text-ink">
            Phase 3 音高曲线画布与麦克风测评接口已就绪
          </p>
          <p className="mx-auto max-w-md text-xs leading-relaxed text-muted">
            已绑定{" "}
            <code className="rounded bg-panel px-1 py-0.5 font-mono">
              {isStandalone
                ? "/api/v1/analyze/intonation"
                : `/api/v1/songs/${songDetail.id}/align-vocal`}
            </code>{" "}
            与{" "}
            <code className="rounded bg-panel px-1 py-0.5 font-mono">
              onApplySemitoneShift
            </code>{" "}
            回调，后续将在此挂载实时录音器、Canvas 音高轮廓对比图与逐音偏差卡片。
          </p>
        </div>
      </div>
    </div>
  );
}
