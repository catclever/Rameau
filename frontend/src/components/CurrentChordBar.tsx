import { useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronUp, Volume2 } from "lucide-react";
import { getChordVoicing } from "../api/client";
import type {
  AlignedChordSheetResponse,
  ChordVoicingResponse,
} from "../api/types";
import { playVoicing } from "../utils/audioPreview";
import { sanitizeSvgMarkup } from "../utils/musicTheory";
import type { VoicingTab } from "./ChordVoicingPopover";

interface CurrentChordBarProps {
  sheet: AlignedChordSheetResponse | null;
  currentTime: number;
  isAudioSong: boolean;
  instrument: VoicingTab;
  onInstrumentChange: (inst: VoicingTab) => void;
}

const INSTRUMENT_LABELS: Record<VoicingTab, string> = {
  guitar: "吉他",
  ukulele: "乌克丽丽",
  piano: "钢琴",
};

function VoicingMiniCard({
  label,
  chord,
  voicing,
  instrument,
}: {
  label: string;
  chord: string | null;
  voicing: ChordVoicingResponse | null;
  instrument: VoicingTab;
}) {
  const active =
    instrument === "guitar"
      ? voicing?.guitar
      : instrument === "ukulele"
        ? voicing?.ukulele
        : voicing?.piano;
  const safeSvg = sanitizeSvgMarkup(active?.svg);
  const notes =
    instrument === "piano"
      ? voicing?.piano?.note_names ?? []
      : active && "notes" in active
        ? active.notes
        : [];

  return (
    <div className="flex items-center gap-3 rounded-xl border border-stone/80 bg-surface p-2.5">
      <div className="flex h-[112px] w-[124px] shrink-0 items-center justify-center rounded-lg border border-stone/60 bg-paper/70 p-1">
        {!chord ? (
          <span className="text-[11px] text-muted">—</span>
        ) : safeSvg ? (
          <div
            className="flex items-center justify-center [&>svg]:max-h-[100px] [&>svg]:w-auto"
            dangerouslySetInnerHTML={{ __html: safeSvg }}
          />
        ) : (
          <span className="text-[11px] text-muted">加载指法…</span>
        )}
      </div>

      <div className="min-w-0 flex-1 space-y-1.5">
        <div className="text-[11px] font-medium text-muted">{label}</div>
        <div className="font-mono text-lg font-bold text-burgundy leading-none">
          {chord || "—"}
        </div>
        {notes.length > 0 && (
          <p className="truncate font-mono text-[11px] text-muted tabular-nums">
            {notes.join(" · ")}
          </p>
        )}
        <button
          type="button"
          disabled={!voicing}
          onClick={() => {
            if (voicing) playVoicing(voicing, instrument);
          }}
          className="inline-flex items-center gap-1 rounded-md border border-burgundy/35 bg-burgundy-tint/60 px-2 py-1 text-[11px] font-medium text-burgundy hover:bg-burgundy hover:text-white disabled:opacity-40 transition-colors"
        >
          <Volume2 className="h-3 w-3" aria-hidden="true" />
          试听
        </button>
      </div>
    </div>
  );
}

export function CurrentChordBar({
  sheet,
  currentTime,
  isAudioSong,
  instrument,
  onInstrumentChange,
}: CurrentChordBarProps) {
  const [expanded, setExpanded] = useState(false);
  const [currentVoicing, setCurrentVoicing] =
    useState<ChordVoicingResponse | null>(null);
  const [nextVoicing, setNextVoicing] = useState<ChordVoicingResponse | null>(
    null,
  );

  // Build ordered timeline of played chords from the active sheet
  const chordTimeline = useMemo(() => {
    if (!sheet) return [];
    const items: { chord: string; timestampSec: number }[] = [];
    for (const line of sheet.lines) {
      for (const ic of line.chords) {
        if (!ic.chord || ic.chord === "N") continue;
        items.push({ chord: ic.chord, timestampSec: ic.timestamp_sec });
      }
    }
    items.sort((a, b) => a.timestampSec - b.timestampSec);
    return items;
  }, [sheet]);

  const { currentChord, nextChord } = useMemo(() => {
    if (chordTimeline.length === 0) {
      return { currentChord: null, nextChord: null };
    }
    if (!isAudioSong) {
      return {
        currentChord: chordTimeline[0].chord,
        nextChord: chordTimeline[1]?.chord ?? null,
      };
    }

    let idx = 0;
    for (let i = 0; i < chordTimeline.length; i += 1) {
      if (chordTimeline[i].timestampSec <= currentTime + 0.05) {
        idx = i;
      } else {
        break;
      }
    }

    const curr = chordTimeline[idx]?.chord ?? null;
    let nxt: string | null = null;
    for (let j = idx + 1; j < chordTimeline.length; j += 1) {
      if (chordTimeline[j].chord !== curr) {
        nxt = chordTimeline[j].chord;
        break;
      }
    }
    return { currentChord: curr, nextChord: nxt };
  }, [chordTimeline, isAudioSong, currentTime]);

  // Fetch voicings when expanded or for quick preview
  useEffect(() => {
    if (!currentChord) {
      setCurrentVoicing(null);
      return;
    }
    let cancelled = false;
    getChordVoicing(currentChord, "all", true)
      .then((res) => {
        if (!cancelled) setCurrentVoicing(res);
      })
      .catch(() => {
        if (!cancelled) setCurrentVoicing(null);
      });
    return () => {
      cancelled = true;
    };
  }, [currentChord]);

  useEffect(() => {
    if (!expanded || !nextChord) {
      setNextVoicing(null);
      return;
    }
    let cancelled = false;
    getChordVoicing(nextChord, "all", true)
      .then((res) => {
        if (!cancelled) setNextVoicing(res);
      })
      .catch(() => {
        if (!cancelled) setNextVoicing(null);
      });
    return () => {
      cancelled = true;
    };
  }, [expanded, nextChord]);

  if (!sheet || chordTimeline.length === 0) {
    return null;
  }

  return (
    <section
      aria-label="当前和弦与指法条"
      className="border-t border-stone bg-panel/90 backdrop-blur-xs"
    >
      {/* Collapsed sleek 1-line strip */}
      <div className="mx-auto flex max-w-5xl items-center justify-between gap-3 px-4 lg:px-6 py-1.5 text-xs">
        <div className="flex flex-wrap items-center gap-3 min-w-0">
          <div className="inline-flex items-center gap-1.5">
            <span className="text-muted">当前和弦:</span>
            <span className="rounded-md bg-burgundy px-2 py-0.5 font-mono text-xs font-bold text-white">
              {currentChord || "—"}
            </span>
            {currentVoicing && (
              <button
                type="button"
                onClick={() => playVoicing(currentVoicing, instrument)}
                aria-label={`试听当前和弦 ${currentChord}`}
                title="试听当前和弦"
                className="inline-flex h-6 w-6 items-center justify-center rounded-md text-burgundy hover:bg-burgundy-tint transition-colors"
              >
                <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            )}
          </div>

          <div className="inline-flex items-center gap-1.5">
            <span className="text-muted">下一和弦:</span>
            <span className="rounded-md border border-stone bg-surface px-2 py-0.5 font-mono text-xs font-semibold text-ink">
              {nextChord || "—"}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {expanded && (
            <div
              role="tablist"
              aria-label="指法条乐器"
              className="hidden sm:inline-flex items-center rounded-lg border border-stone bg-surface p-0.5 text-[11px]"
            >
              {(["guitar", "ukulele", "piano"] as const).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  role="tab"
                  aria-selected={instrument === tab}
                  onClick={() => onInstrumentChange(tab)}
                  className={`rounded-md px-2 py-0.5 font-medium transition-colors ${
                    instrument === tab
                      ? "bg-burgundy text-white"
                      : "text-muted hover:text-ink"
                  }`}
                >
                  {INSTRUMENT_LABELS[tab]}
                </button>
              ))}
            </div>
          )}

          <button
            type="button"
            aria-expanded={expanded}
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1 rounded-lg border border-stone bg-surface px-2.5 py-1 text-[11px] font-medium text-ink hover:border-burgundy hover:text-burgundy transition-colors"
          >
            <span>{expanded ? "收起指法" : "展开指法"}</span>
            {expanded ? (
              <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {/* Expanded side-by-side Voicing Diagrams */}
      {expanded && (
        <div className="border-t border-stone/70 bg-paper/90 px-4 lg:px-6 py-3">
          <div className="mx-auto max-w-5xl space-y-2.5">
            <div className="flex sm:hidden items-center gap-1">
              {(["guitar", "ukulele", "piano"] as const).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => onInstrumentChange(tab)}
                  className={`flex-1 rounded-md py-1 text-[11px] font-medium ${
                    instrument === tab
                      ? "bg-burgundy text-white"
                      : "bg-surface border border-stone text-muted"
                  }`}
                >
                  {INSTRUMENT_LABELS[tab]}
                </button>
              ))}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <VoicingMiniCard
                label="当前和弦 (Now)"
                chord={currentChord}
                voicing={currentVoicing}
                instrument={instrument}
              />
              <VoicingMiniCard
                label="下一和弦 (Next)"
                chord={nextChord}
                voicing={nextVoicing}
                instrument={instrument}
              />
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
