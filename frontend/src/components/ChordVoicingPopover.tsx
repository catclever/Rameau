import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Volume2, X, Pin, Clock } from "lucide-react";
import { getChordVoicing, resolveApiError } from "../api/client";
import type { ChordVoicingResponse } from "../api/types";
import { playVoicing } from "../utils/audioPreview";
import { formatDuration, sanitizeSvgMarkup } from "../utils/musicTheory";

export type VoicingTab = "guitar" | "ukulele" | "piano";

interface ChordVoicingPopoverProps {
  chord: string | null;
  anchorRect: DOMRect | null;
  pinned: boolean;
  instrument: VoicingTab;
  onInstrumentChange: (inst: VoicingTab) => void;
  onClose: () => void;
  onMouseEnter?: () => void;
  onMouseLeave?: () => void;
  timestampSec?: number | null;
  onSeekToChord?: (sec: number) => void;
}

const INSTRUMENT_LABELS: Record<VoicingTab, string> = {
  guitar: "吉他",
  ukulele: "乌克丽丽",
  piano: "钢琴",
};

export function ChordVoicingPopover({
  chord,
  anchorRect,
  pinned,
  instrument,
  onInstrumentChange,
  onClose,
  onMouseEnter,
  onMouseLeave,
  timestampSec,
  onSeekToChord,
}: ChordVoicingPopoverProps) {
  const popoverRef = useRef<HTMLDivElement>(null);
  const [data, setData] = useState<ChordVoicingResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pos, setPos] = useState<{ top: number; left: number }>({
    top: -9999,
    left: -9999,
  });

  useEffect(() => {
    if (!chord) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    getChordVoicing(chord, "all", true)
      .then((res) => {
        if (!cancelled) {
          setData(res);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(resolveApiError(err));
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [chord]);

  useLayoutEffect(() => {
    if (!chord || !anchorRect || !popoverRef.current) return;
    const rect = popoverRef.current.getBoundingClientRect();
    const margin = 12;
    const gap = 8;

    let left = anchorRect.left + anchorRect.width / 2 - rect.width / 2;
    left = Math.max(
      margin,
      Math.min(left, window.innerWidth - rect.width - margin),
    );

    let top = anchorRect.bottom + gap;
    if (top + rect.height > window.innerHeight - margin) {
      const aboveTop = anchorRect.top - rect.height - gap;
      if (aboveTop >= margin) {
        top = aboveTop;
      } else {
        top = Math.max(margin, window.innerHeight - rect.height - margin);
      }
    }

    setPos({ top, left });
  }, [chord, anchorRect, data, instrument, loading, error]);

  useEffect(() => {
    if (!chord) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    const handlePointerDown = (e: PointerEvent) => {
      const target = e.target as HTMLElement | null;
      if (!target) return;
      if (popoverRef.current?.contains(target)) return;
      if (target.closest("[data-chord-pill='true']")) return;
      onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("pointerdown", handlePointerDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("pointerdown", handlePointerDown);
    };
  }, [chord, onClose]);

  if (!chord || !anchorRect) return null;

  const activeVoicing =
    instrument === "guitar"
      ? data?.guitar
      : instrument === "ukulele"
        ? data?.ukulele
        : data?.piano;

  const safeSvg = sanitizeSvgMarkup(activeVoicing?.svg);
  const noteNames =
    instrument === "piano"
      ? data?.piano?.note_names ?? []
      : activeVoicing && "notes" in activeVoicing
        ? activeVoicing.notes
        : [];

  return (
    <div
      ref={popoverRef}
      role="dialog"
      aria-label={`${chord} 和弦指法`}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
      style={{
        position: "fixed",
        top: `${pos.top}px`,
        left: `${pos.left}px`,
        zIndex: 60,
      }}
      className="w-[292px] rounded-xl border border-stone bg-surface p-3.5 shadow-lg shadow-ink/10"
    >
      <div className="flex items-center justify-between gap-2 pb-2 border-b border-stone/70">
        <div className="flex items-center gap-2 min-w-0">
          <span className="font-mono text-base font-bold text-burgundy truncate">
            {chord}
          </span>
          {pinned && (
            <span className="inline-flex items-center gap-0.5 rounded-full bg-burgundy-tint px-1.5 py-0.5 text-[11px] font-medium text-burgundy">
              <Pin className="h-2.5 w-2.5" aria-hidden="true" />
              固定
            </span>
          )}
        </div>
        <div className="flex items-center gap-1">
          {timestampSec !== null &&
            timestampSec !== undefined &&
            onSeekToChord && (
              <button
                type="button"
                onClick={() => onSeekToChord(timestampSec)}
                className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 text-xs text-muted hover:bg-panel hover:text-ink transition-colors tabular-nums"
                title="跳转到此和弦时间点"
              >
                <Clock className="h-3 w-3" aria-hidden="true" />
                {formatDuration(timestampSec)}
              </button>
            )}
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭和弦指法弹窗"
            className="inline-flex h-6 w-6 items-center justify-center rounded-md text-muted hover:bg-panel hover:text-ink transition-colors"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* Instrument tabs */}
      <div
        className="mt-2.5 grid grid-cols-3 gap-1 rounded-lg bg-panel p-1"
        role="tablist"
        aria-label="乐器指法切换"
      >
        {(["guitar", "ukulele", "piano"] as const).map((tab) => {
          const active = instrument === tab;
          return (
            <button
              key={tab}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => onInstrumentChange(tab)}
              className={`rounded-md py-1 text-xs font-medium transition-colors ${
                active
                  ? "bg-surface text-burgundy shadow-xs"
                  : "text-muted hover:text-ink"
              }`}
            >
              {INSTRUMENT_LABELS[tab]}
            </button>
          );
        })}
      </div>

      {/* Diagram Body */}
      <div className="mt-3 flex min-h-[146px] flex-col items-center justify-center rounded-lg bg-paper/70 px-2 py-2.5 border border-stone/50">
        {loading && (
          <p className="text-xs text-muted">正在求解和弦指法…</p>
        )}
        {error && (
          <p role="alert" className="text-xs text-burgundy text-center px-2">
            {error}
          </p>
        )}
        {!loading && !error && safeSvg && (
          <div
            className="flex items-center justify-center [&>svg]:max-h-[150px] [&>svg]:w-auto"
            dangerouslySetInnerHTML={{ __html: safeSvg }}
          />
        )}
        {!loading && !error && !safeSvg && (
          <p className="text-xs text-muted">暂无此乐器指法图</p>
        )}
      </div>

      {/* Notes & Preview Button */}
      <div className="mt-2.5 flex items-center justify-between gap-2">
        <div className="min-w-0">
          {noteNames.length > 0 && (
            <p className="truncate font-mono text-xs text-muted tabular-nums">
              {noteNames.join(" · ")}
            </p>
          )}
        </div>
        <button
          type="button"
          disabled={!data || loading}
          onClick={() => {
            if (data) {
              playVoicing(data, instrument);
            }
          }}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-burgundy px-3 py-1.5 text-xs font-medium text-white hover:bg-burgundy-hover disabled:opacity-45 transition-colors"
        >
          <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
          试听和弦
        </button>
      </div>
    </div>
  );
}
