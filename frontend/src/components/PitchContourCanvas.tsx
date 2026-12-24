import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { ZoomIn } from "lucide-react";
import type { ContourPointResponse, IntonationReportResponse } from "../api/types";
import {
  formatDuration,
  getMovableDoDegreeForMidi,
  midiToNoteName,
  resolveMovableDoForKey,
} from "../utils/musicTheory";

export interface PitchContourCanvasProps {
  report: IntonationReportResponse;
  toleranceCents: number;
  currentTime: number;
  isPlaying: boolean;
  activeWindow?: { startSec: number; endSec: number } | null;
  onSeekAndPlay: (timeSec: number) => void;
}

const ZOOM_LEVELS = [1, 1.5, 2, 3] as const;
const Y_AXIS_WIDTH = 86;
const CANVAS_HEIGHT = 352;
const PAD_TOP = 24;
const PAD_BOTTOM = 30;
const PAD_LEFT = 14;
const PAD_RIGHT = 18;
const UNVOICED_GAP_SEC = 0.25;

const COLOR_PATINA = "#2F6E62";
const COLOR_AMBER = "#C78A28";
const COLOR_BURGUNDY = "#722F37";
const COLOR_INK = "#241C1B";
const COLOR_MUTED = "#6E625E";
const COLOR_STONE = "#E5DDD0";

interface HoverState {
  x: number;
  y: number;
  timeSec: number;
  point: ContourPointResponse | null;
  expectedMidi: number | null;
  centsError: number | null;
}

function getColorForCents(
  centsError: number | null,
  toleranceCents: number,
): string {
  if (centsError === null || !Number.isFinite(centsError)) {
    return COLOR_MUTED;
  }
  const absErr = Math.abs(centsError);
  if (absErr <= toleranceCents) {
    return COLOR_PATINA;
  }
  if (absErr <= Math.max(50, toleranceCents + 15)) {
    return COLOR_AMBER;
  }
  return COLOR_BURGUNDY;
}

function drawJianpuDegreeLabel(
  ctx: CanvasRenderingContext2D,
  degree: string,
  octaveShift: number,
  x: number,
  y: number,
  color: string,
  fontSize = 11,
) {
  ctx.save();
  ctx.fillStyle = color;
  ctx.font = `700 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(degree, x, y);

  if (octaveShift > 0) {
    const dots = Math.min(2, octaveShift);
    for (let i = 0; i < dots; i += 1) {
      ctx.beginPath();
      ctx.arc(x, y - fontSize * 0.62 - i * 3.5, 1.4, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (octaveShift < 0) {
    const dots = Math.min(2, -octaveShift);
    for (let i = 0; i < dots; i += 1) {
      ctx.beginPath();
      ctx.arc(x, y + fontSize * 0.62 + i * 3.5, 1.4, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

function parseFormattedJianpu(token: string): {
  core: string;
  octaveShift: number;
} {
  let oct = 0;
  let core = token;
  while (core.endsWith("'")) {
    oct += 1;
    core = core.slice(0, -1);
  }
  while (core.endsWith(",")) {
    oct -= 1;
    core = core.slice(0, -1);
  }
  return { core: core || token, octaveShift: oct };
}

export function PitchContourCanvas({
  report,
  toleranceCents,
  currentTime,
  isPlaying,
  activeWindow = null,
  onSeekAndPlay,
}: PitchContourCanvasProps) {
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const yAxisCanvasRef = useRef<HTMLCanvasElement>(null);
  const plotCanvasRef = useRef<HTMLCanvasElement>(null);

  const [zoom, setZoom] = useState<(typeof ZOOM_LEVELS)[number]>(1);
  const [containerWidth, setContainerWidth] = useState(720);
  const [hover, setHover] = useState<HoverState | null>(null);

  // Measure available horizontal plot area responsively
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) return;

    const updateWidth = () => {
      const w = el.clientWidth;
      if (w > 0) setContainerWidth(w);
    };
    updateWidth();

    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(updateWidth);
      ro.observe(el);
      return () => ro.disconnect();
    }
    window.addEventListener("resize", updateWidth);
    return () => window.removeEventListener("resize", updateWidth);
  }, []);

  const tuningCompSemitones = report.tuning_compensated
    ? report.tuning_offset_cents / 100
    : 0;

  const { minMidi, maxMidi, maxTimeSec, baseTonicMidi, preferFlats } =
    useMemo(() => {
      const allMidis: number[] = [];
      let maxT = 0;

      for (const note of report.notes) {
        allMidis.push(note.expected_midi, note.sung_midi - tuningCompSemitones);
        if (note.end_sec > maxT) maxT = note.end_sec;
      }
      for (const pt of report.contour_points) {
        allMidis.push(pt.sung_midi - tuningCompSemitones);
        if (pt.expected_midi !== null) allMidis.push(pt.expected_midi);
        if (pt.time_sec > maxT) maxT = pt.time_sec;
      }

      if (allMidis.length === 0) {
        allMidis.push(60, 72);
      }

      let lo = Math.floor(Math.min(...allMidis)) - 2;
      let hi = Math.ceil(Math.max(...allMidis)) + 2;
      if (hi - lo < 12) {
        const mid = Math.round((lo + hi) / 2);
        lo = mid - 6;
        hi = mid + 6;
      }

      const expectedList = report.notes.map((n) => n.expected_midi).sort((a, b) => a - b);
      const medianExpected =
        expectedList.length > 0
          ? expectedList[Math.floor(expectedList.length / 2)]
          : Math.round((lo + hi) / 2);

      const { doPc, preferFlats: flats } = resolveMovableDoForKey(report.key);
      const octaveFloor = Math.floor((medianExpected - doPc) / 12);
      const baseTonic = octaveFloor * 12 + doPc;

      return {
        minMidi: lo,
        maxMidi: hi,
        maxTimeSec: Math.max(1.5, maxT + 0.35),
        baseTonicMidi: baseTonic,
        preferFlats: flats,
      };
    }, [report, tuningCompSemitones]);

  const basePlotViewportWidth = Math.max(320, containerWidth - Y_AXIS_WIDTH);
  const plotLogicalWidth = Math.max(
    basePlotViewportWidth,
    Math.round(basePlotViewportWidth * zoom),
  );
  const drawableWidth = Math.max(60, plotLogicalWidth - PAD_LEFT - PAD_RIGHT);
  const drawableHeight = CANVAS_HEIGHT - PAD_TOP - PAD_BOTTOM;

  const midiToY = useCallback(
    (midi: number) => {
      const ratio = (midi - minMidi) / Math.max(1, maxMidi - minMidi);
      return PAD_TOP + drawableHeight * (1 - ratio);
    },
    [drawableHeight, maxMidi, minMidi],
  );

  const timeToX = useCallback(
    (timeSec: number) => {
      const ratio = Math.max(0, Math.min(1, timeSec / maxTimeSec));
      return PAD_LEFT + ratio * drawableWidth;
    },
    [drawableWidth, maxTimeSec],
  );

  const xToTime = useCallback(
    (x: number) => {
      const ratio = (x - PAD_LEFT) / Math.max(1, drawableWidth);
      return Math.max(0, Math.min(maxTimeSec, ratio * maxTimeSec));
    },
    [drawableWidth, maxTimeSec],
  );

  // Auto-scroll horizontally when playhead moves outside viewport during playback
  useEffect(() => {
    if (!isPlaying || zoom <= 1) return;
    const container = scrollContainerRef.current;
    if (!container) return;
    const playheadX = Y_AXIS_WIDTH + timeToX(currentTime);
    const viewLeft = container.scrollLeft + Y_AXIS_WIDTH;
    const viewRight = container.scrollLeft + container.clientWidth;
    if (playheadX < viewLeft + 24 || playheadX > viewRight - 36) {
      const targetScroll = Math.max(
        0,
        playheadX - Y_AXIS_WIDTH - container.clientWidth * 0.28,
      );
      container.scrollTo({ left: targetScroll, behavior: "auto" });
    }
  }, [currentTime, isPlaying, timeToX, zoom]);

  // Draw Sticky Y-Axis Canvas
  useEffect(() => {
    const canvas = yAxisCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(Y_AXIS_WIDTH * dpr);
    canvas.height = Math.floor(CANVAS_HEIGHT * dpr);
    canvas.style.width = `${Y_AXIS_WIDTH}px`;
    canvas.style.height = `${CANVAS_HEIGHT}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background
    ctx.fillStyle = "#FAF7F2";
    ctx.fillRect(0, 0, Y_AXIS_WIDTH, CANVAS_HEIGHT);

    // Header hint
    ctx.fillStyle = COLOR_MUTED;
    ctx.font = "600 9px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("音名", 8, 6);
    ctx.textAlign = "right";
    ctx.fillText("首调简谱", Y_AXIS_WIDTH - 8, 6);

    const pxPerSemitone = drawableHeight / Math.max(1, maxMidi - minMidi);
    const showAllNoteNames = pxPerSemitone >= 14;

    for (let midi = minMidi; midi <= maxMidi; midi += 1) {
      const y = midiToY(midi);
      const degreeInfo = getMovableDoDegreeForMidi(midi, baseTonicMidi);
      const noteName = midiToNoteName(midi, preferFlats);
      const isNatural = !noteName.includes("#") && !noteName.includes("b");
      const isTonic = degreeInfo?.degree === "1";

      // Tick line on right border
      ctx.strokeStyle = isTonic ? "rgba(114, 47, 55, 0.45)" : COLOR_STONE;
      ctx.lineWidth = isTonic ? 1.2 : 0.75;
      ctx.beginPath();
      ctx.moveTo(Y_AXIS_WIDTH - 6, y);
      ctx.lineTo(Y_AXIS_WIDTH, y);
      ctx.stroke();

      // MIDI note label (left column)
      if (showAllNoteNames || isNatural || isTonic) {
        ctx.fillStyle = isTonic ? COLOR_BURGUNDY : isNatural ? COLOR_INK : COLOR_MUTED;
        ctx.font = `${isTonic ? "700" : "500"} 10px ui-monospace, SFMono-Regular, Menlo, monospace`;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(noteName, 8, y);
      }

      // Movable-Do Jianpu label (right column)
      if (degreeInfo) {
        drawJianpuDegreeLabel(
          ctx,
          degreeInfo.degree,
          degreeInfo.octaveShift,
          Y_AXIS_WIDTH - 19,
          y,
          isTonic ? COLOR_BURGUNDY : COLOR_PATINA,
          isTonic ? 11 : 10,
        );
      }
    }

    // Right border divider
    ctx.strokeStyle = COLOR_STONE;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(Y_AXIS_WIDTH - 0.5, 0);
    ctx.lineTo(Y_AXIS_WIDTH - 0.5, CANVAS_HEIGHT);
    ctx.stroke();
  }, [baseTonicMidi, drawableHeight, maxMidi, midiToY, minMidi, preferFlats]);

  // Draw Main Interactive Plot Canvas
  useEffect(() => {
    const canvas = plotCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(plotLogicalWidth * dpr);
    canvas.height = Math.floor(CANVAS_HEIGHT * dpr);
    canvas.style.width = `${plotLogicalWidth}px`;
    canvas.style.height = `${CANVAS_HEIGHT}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // 1. Paper Surface
    ctx.fillStyle = "#FFFFFF";
    ctx.fillRect(0, 0, plotLogicalWidth, CANVAS_HEIGHT);

    // 2. Horizontal Gridlines (Diatonic Movable-Do reference lines + subtle semitone lines)
    for (let midi = minMidi; midi <= maxMidi; midi += 1) {
      const y = midiToY(midi);
      const degreeInfo = getMovableDoDegreeForMidi(midi, baseTonicMidi);
      const isTonic = degreeInfo?.degree === "1";
      const isFifthOrThird =
        degreeInfo?.degree === "5" || degreeInfo?.degree === "3";

      ctx.save();
      if (isTonic) {
        ctx.strokeStyle = "rgba(114, 47, 55, 0.20)";
        ctx.lineWidth = 1;
        ctx.setLineDash([5, 4]);
      } else if (isFifthOrThird) {
        ctx.strokeStyle = "rgba(47, 110, 98, 0.16)";
        ctx.lineWidth = 0.9;
        ctx.setLineDash([3, 4]);
      } else if (degreeInfo) {
        ctx.strokeStyle = "rgba(229, 221, 208, 0.85)";
        ctx.lineWidth = 0.75;
      } else {
        ctx.strokeStyle = "rgba(244, 239, 231, 0.75)";
        ctx.lineWidth = 0.5;
      }
      ctx.beginPath();
      ctx.moveTo(PAD_LEFT, y);
      ctx.lineTo(plotLogicalWidth - PAD_RIGHT, y);
      ctx.stroke();
      ctx.restore();
    }

    // 3. Vertical Time Gridlines & Bottom Time Axis
    const pxPerSec = drawableWidth / maxTimeSec;
    const stepSec =
      pxPerSec >= 110 ? 1 : pxPerSec >= 55 ? 2 : pxPerSec >= 25 ? 5 : 10;

    ctx.save();
    ctx.font = "500 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";

    for (let t = 0; t <= maxTimeSec + 0.01; t += stepSec) {
      const x = timeToX(t);
      ctx.strokeStyle = "rgba(229, 221, 208, 0.75)";
      ctx.lineWidth = 0.75;
      ctx.beginPath();
      ctx.moveTo(x, PAD_TOP);
      ctx.lineTo(x, CANVAS_HEIGHT - PAD_BOTTOM);
      ctx.stroke();

      ctx.fillStyle = COLOR_MUTED;
      ctx.fillText(formatDuration(t), x, CANVAS_HEIGHT - PAD_BOTTOM + 7);
    }
    ctx.restore();

    // 4. Active Highlight Time Window (if user clicked a highlight card or note row)
    if (activeWindow) {
      const x1 = timeToX(activeWindow.startSec);
      const x2 = Math.max(x1 + 8, timeToX(activeWindow.endSec));
      ctx.save();
      ctx.fillStyle = "rgba(114, 47, 55, 0.09)";
      ctx.fillRect(x1, PAD_TOP, x2 - x1, drawableHeight);
      ctx.strokeStyle = "rgba(114, 47, 55, 0.45)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(x1, PAD_TOP);
      ctx.lineTo(x1, CANVAS_HEIGHT - PAD_BOTTOM);
      ctx.moveTo(x2, PAD_TOP);
      ctx.lineTo(x2, CANVAS_HEIGHT - PAD_BOTTOM);
      ctx.stroke();
      ctx.restore();
    }

    // 5. Horizontal Tolerance Bands & Quantized Note Target Segments
    const tolSemitones = toleranceCents / 100;
    for (const note of report.notes) {
      const x1 = timeToX(note.start_sec);
      const x2 = Math.max(x1 + 4, timeToX(note.end_sec));
      const yTop = midiToY(note.expected_midi + tolSemitones);
      const yBottom = midiToY(note.expected_midi - tolSemitones);
      const yExpected = midiToY(note.expected_midi);

      // Soft Patina tolerance band
      ctx.save();
      ctx.fillStyle = "rgba(47, 110, 98, 0.13)";
      ctx.fillRect(x1, yTop, x2 - x1, Math.max(2, yBottom - yTop));

      ctx.strokeStyle = "rgba(47, 110, 98, 0.30)";
      ctx.lineWidth = 0.75;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(x1, yTop);
      ctx.lineTo(x2, yTop);
      ctx.moveTo(x1, yBottom);
      ctx.lineTo(x2, yBottom);
      ctx.stroke();
      ctx.restore();

      // Target bar at expected_midi
      ctx.save();
      ctx.strokeStyle = "rgba(47, 110, 98, 0.78)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x1, yExpected);
      ctx.lineTo(x2, yExpected);
      ctx.stroke();

      // Jianpu degree label on target segment if wide enough
      if (x2 - x1 >= 18) {
        const parsedJp = parseFormattedJianpu(note.jianpu_degree);
        const labelX = (x1 + x2) / 2;
        const labelY = Math.max(PAD_TOP + 9, yTop - 9);
        drawJianpuDegreeLabel(
          ctx,
          parsedJp.core,
          parsedJp.octaveShift,
          labelX,
          labelY,
          COLOR_PATINA,
          10,
        );
      }
      ctx.restore();
    }

    // 6. Continuous Sung Pitch Curve (broken across unvoiced gaps > 0.25s, color-coded per segment)
    const pts = report.contour_points;
    if (pts.length > 0) {
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.lineWidth = 2.6;

      for (let i = 0; i < pts.length; i += 1) {
        const curr = pts[i];
        const currX = timeToX(curr.time_sec);
        const currY = midiToY(curr.sung_midi - tuningCompSemitones);
        const currColor = getColorForCents(curr.cents_error, toleranceCents);

        const prev = i > 0 ? pts[i - 1] : null;
        const next = i + 1 < pts.length ? pts[i + 1] : null;
        const connectedFromPrev =
          prev !== null && curr.time_sec - prev.time_sec <= UNVOICED_GAP_SEC;
        const connectedToNext =
          next !== null && next.time_sec - curr.time_sec <= UNVOICED_GAP_SEC;

        if (connectedFromPrev && prev) {
          const prevX = timeToX(prev.time_sec);
          const prevY = midiToY(prev.sung_midi - tuningCompSemitones);
          ctx.strokeStyle = currColor;
          ctx.beginPath();
          ctx.moveTo(prevX, prevY);
          ctx.lineTo(currX, currY);
          ctx.stroke();
        } else if (!connectedToNext) {
          // Isolated single voiced point
          ctx.fillStyle = currColor;
          ctx.beginPath();
          ctx.arc(currX, currY, 2.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    }

    // 7. Hover Crosshair
    if (hover) {
      ctx.save();
      ctx.strokeStyle = "rgba(36, 28, 27, 0.32)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hover.x, PAD_TOP);
      ctx.lineTo(hover.x, CANVAS_HEIGHT - PAD_BOTTOM);
      ctx.stroke();

      if (hover.point) {
        const py = midiToY(hover.point.sung_midi - tuningCompSemitones);
        const px = timeToX(hover.point.time_sec);
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.arc(px, py, 5, 0, Math.PI * 2);
        ctx.fillStyle = "#FFFFFF";
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = getColorForCents(hover.centsError, toleranceCents);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 8. Vertical Playback Playhead
    const clampedTime = Math.max(0, Math.min(maxTimeSec, currentTime));
    const playX = timeToX(clampedTime);
    ctx.save();
    ctx.strokeStyle = COLOR_BURGUNDY;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(playX, PAD_TOP - 4);
    ctx.lineTo(playX, CANVAS_HEIGHT - PAD_BOTTOM);
    ctx.stroke();

    // Small playhead triangle cap at top
    ctx.fillStyle = COLOR_BURGUNDY;
    ctx.beginPath();
    ctx.moveTo(playX - 5, PAD_TOP - 8);
    ctx.lineTo(playX + 5, PAD_TOP - 8);
    ctx.lineTo(playX, PAD_TOP - 1);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // Bottom axis baseline
    ctx.strokeStyle = COLOR_STONE;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(PAD_LEFT, CANVAS_HEIGHT - PAD_BOTTOM);
    ctx.lineTo(plotLogicalWidth - PAD_RIGHT, CANVAS_HEIGHT - PAD_BOTTOM);
    ctx.stroke();
  }, [
    activeWindow,
    baseTonicMidi,
    currentTime,
    drawableHeight,
    drawableWidth,
    hover,
    maxMidi,
    maxTimeSec,
    midiToY,
    minMidi,
    plotLogicalWidth,
    report.contour_points,
    report.notes,
    timeToX,
    toleranceCents,
    tuningCompSemitones,
  ]);

  const handlePointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const canvas = plotCanvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const timeSec = xToTime(x);

    // Find closest voiced contour point within 0.35s
    let closest: ContourPointResponse | null = null;
    let bestDist = 0.35;
    for (const pt of report.contour_points) {
      const dist = Math.abs(pt.time_sec - timeSec);
      if (dist <= bestDist) {
        bestDist = dist;
        closest = pt;
      }
    }

    let expectedMidi = closest?.expected_midi ?? null;
    let centsError = closest?.cents_error ?? null;

    if (expectedMidi === null) {
      const matchingNote = report.notes.find(
        (n) => timeSec >= n.start_sec && timeSec <= n.end_sec,
      );
      if (matchingNote) {
        expectedMidi = matchingNote.expected_midi;
        centsError = matchingNote.cents_error;
      }
    }

    setHover({
      x: Math.max(PAD_LEFT, Math.min(plotLogicalWidth - PAD_RIGHT, x)),
      y,
      timeSec,
      point: closest,
      expectedMidi,
      centsError,
    });
  };

  const handleCanvasClick = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const canvas = plotCanvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const timeSec = xToTime(x);
    onSeekAndPlay(timeSec);
  };

  const moderateLimit = Math.max(50, toleranceCents + 15);

  return (
    <figure className="rounded-2xl border border-stone bg-surface p-4 space-y-3 shadow-2xs">
      {/* Header: Legend & Zoom Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-ink">
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-4 rounded-xs bg-[#2F6E62]/20 border border-[#2F6E62]/50"
              aria-hidden="true"
            />
            目标容差带 (±{toleranceCents}c)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2 w-2 rounded-full bg-patina"
              aria-hidden="true"
            />
            音准 (≤{toleranceCents}c)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2 w-2 rounded-full bg-[#C78A28]"
              aria-hidden="true"
            />
            略偏 ({toleranceCents + 1}–{moderateLimit}c)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2 w-2 rounded-full bg-burgundy"
              aria-hidden="true"
            />
            跑偏/错音 (&gt;{moderateLimit}c)
          </span>
        </div>

        <div
          role="group"
          aria-label="音高画布缩放倍率"
          className="inline-flex items-center gap-1 rounded-lg border border-stone bg-panel p-0.5 text-[11px]"
        >
          <span className="inline-flex items-center gap-1 px-1.5 text-muted">
            <ZoomIn className="h-3.5 w-3.5" aria-hidden="true" />
            缩放
          </span>
          {ZOOM_LEVELS.map((z) => {
            const active = zoom === z;
            return (
              <button
                key={z}
                type="button"
                aria-pressed={active}
                onClick={() => setZoom(z)}
                className={`rounded-md px-2 py-0.5 font-mono font-semibold tabular-nums transition-colors ${
                  active
                    ? "bg-surface text-burgundy shadow-2xs"
                    : "text-muted hover:text-ink"
                }`}
              >
                {z}x
              </button>
            );
          })}
        </div>
      </div>

      {/* Scrollable High-DPI Canvas Viewport */}
      <div className="relative rounded-xl border border-stone overflow-hidden bg-paper">
        <div
          ref={scrollContainerRef}
          className="relative flex overflow-x-auto overflow-y-hidden"
        >
          {/* Sticky left Y-axis */}
          <canvas
            ref={yAxisCanvasRef}
            aria-hidden="true"
            className="sticky left-0 z-10 shrink-0 block bg-paper"
          />

          {/* Main Pitch Contour Plot */}
          <div className="relative shrink-0">
            <canvas
              ref={plotCanvasRef}
              onPointerMove={handlePointerMove}
              onPointerLeave={() => setHover(null)}
              onClick={handleCanvasClick}
              aria-label={`音高轮廓对比图：调性 ${report.key}，点击画布任意位置可跳转播放该时刻人声`}
              className="block cursor-crosshair"
            />
          </div>
        </div>

        {/* Floating Hover Crosshair Tooltip */}
        {hover && (
          <div
            role="status"
            aria-live="off"
            className="pointer-events-none absolute top-2.5 right-2.5 z-20 rounded-xl border border-stone bg-surface/95 px-3 py-2 text-[11px] shadow-md backdrop-blur-xs space-y-1 min-w-[175px]"
          >
            <div className="flex items-center justify-between gap-3 border-b border-stone/70 pb-1">
              <span className="text-muted">时间</span>
              <span className="font-mono font-semibold text-ink tabular-nums">
                {hover.point
                  ? `${hover.point.time_sec.toFixed(2)}s`
                  : `${hover.timeSec.toFixed(2)}s`}
              </span>
            </div>
            <div className="flex items-center justify-between gap-3">
              <span className="text-muted">实唱音高</span>
              <span className="font-mono font-semibold text-ink tabular-nums">
                {hover.point
                  ? `${midiToNoteName(hover.point.sung_midi, preferFlats)} (${hover.point.sung_midi.toFixed(2)})`
                  : "休止/气口"}
              </span>
            </div>
            <div className="flex items-center justify-between gap-3">
              <span className="text-muted">目标音高</span>
              <span className="font-mono font-semibold text-patina tabular-nums">
                {hover.expectedMidi !== null
                  ? `${midiToNoteName(hover.expectedMidi, preferFlats)} (${hover.expectedMidi.toFixed(0)})`
                  : "—"}
              </span>
            </div>
            <div className="flex items-center justify-between gap-3">
              <span className="text-muted">音分偏差</span>
              <span
                className="font-mono font-bold tabular-nums"
                style={{
                  color: getColorForCents(hover.centsError, toleranceCents),
                }}
              >
                {hover.centsError !== null
                  ? `${hover.centsError > 0 ? "+" : ""}${hover.centsError.toFixed(1)}c`
                  : "—"}
              </span>
            </div>
          </div>
        )}
      </div>

      <figcaption className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted">
        <span>
          调性 {report.key} ({report.jianpu_key_header}) · 点击画布任意时间点可跳转并试听清唱片段
        </span>
        <span className="font-mono tabular-nums">
          完整逐音数据见下方折叠明细表 ({report.note_count} 音)
        </span>
      </figcaption>
    </figure>
  );
}
