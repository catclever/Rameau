import { useEffect, useId, useRef, useState } from "react";
import { Pause, Play, Repeat, Volume2, VolumeX } from "lucide-react";
import { getSongAudioUrl, getSongStemUrl } from "../api/client";
import type { SongDetailResponse, StemName } from "../api/types";
import { formatDuration, getSongAsset } from "../utils/musicTheory";

interface BottomPlayerProps {
  songDetail: SongDetailResponse;
  currentTime: number;
  isPlaying: boolean;
  seekTrigger: { sec: number; nonce: number } | null;
  pauseNonce?: number;
  onTimeUpdate: (sec: number) => void;
  onPlayStateChange: (playing: boolean) => void;
  onAnnounce: (msg: string) => void;
}

const PLAYBACK_RATES = [0.75, 0.9, 1.0, 1.1, 1.25] as const;

export function BottomPlayer({
  songDetail,
  currentTime,
  isPlaying,
  seekTrigger,
  pauseNonce,
  onTimeUpdate,
  onPlayStateChange,
  onAnnounce,
}: BottomPlayerProps) {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [duration, setDuration] = useState(0);
  const [playbackRate, setPlaybackRate] = useState<number>(1.0);
  const [volume, setVolume] = useState(0.9);
  const [muted, setMuted] = useState(false);
  const [stem, setStem] = useState<StemName>("mix");
  const [loopA, setLoopA] = useState<number | null>(null);
  const [loopB, setLoopB] = useState<number | null>(null);
  const [audioError, setAudioError] = useState<string | null>(null);

  const seekId = useId();
  const volumeId = useId();

  // Preserve playback time & state when switching stems
  const pendingRestoreRef = useRef<{
    time: number;
    shouldPlay: boolean;
    rate: number;
  } | null>(null);
  const lastHandledSeekNonceRef = useRef<number>(seekTrigger?.nonce ?? 0);
  const onTimeUpdateRef = useRef(onTimeUpdate);
  const onPlayStateChangeRef = useRef(onPlayStateChange);
  useEffect(() => {
    onTimeUpdateRef.current = onTimeUpdate;
    onPlayStateChangeRef.current = onPlayStateChange;
  });

  const hasVocalsStem = Boolean(getSongAsset(songDetail, "stem_vocals"));
  const hasInstrumentalStem = Boolean(
    getSongAsset(songDetail, "stem_instrumental"),
  );

  // Reset player state ONLY when switching to a different song
  useEffect(() => {
    setStem("mix");
    setLoopA(null);
    setLoopB(null);
    setDuration(0);
    setAudioError(null);
    pendingRestoreRef.current = null;
    lastHandledSeekNonceRef.current = seekTrigger?.nonce ?? 0;
    onTimeUpdateRef.current(0);
    onPlayStateChangeRef.current(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [songDetail.id]);

  // Smooth 60fps playhead updates while playing (HTML5 timeupdate only fires ~4Hz)
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    const tick = () => {
      const el = audioRef.current;
      if (el && !el.paused) {
        const t = el.currentTime;
        if (
          loopA !== null &&
          loopB !== null &&
          loopB > loopA + 0.2 &&
          t >= loopB
        ) {
          el.currentTime = loopA;
          onTimeUpdateRef.current(loopA);
        } else {
          onTimeUpdateRef.current(t);
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [isPlaying, loopA, loopB]);

  const audioSrc =
    stem === "mix"
      ? getSongAudioUrl(songDetail.id)
      : getSongStemUrl(songDetail.id, stem);

  // Pause main player when another audio source (e.g. search preview) starts
  useEffect(() => {
    if (!pauseNonce || !audioRef.current) return;
    if (!audioRef.current.paused) {
      audioRef.current.pause();
    }
  }, [pauseNonce]);

  // Handle external seek requests (e.g. clicking a line or chord in ChordSheetView)
  useEffect(() => {
    if (!seekTrigger || !audioRef.current) return;
    if (seekTrigger.nonce === lastHandledSeekNonceRef.current) return;
    lastHandledSeekNonceRef.current = seekTrigger.nonce;
    const clamped = Math.max(
      0,
      duration > 0 ? Math.min(seekTrigger.sec, duration) : seekTrigger.sec,
    );
    audioRef.current.currentTime = clamped;
    onTimeUpdate(clamped);
  }, [seekTrigger, duration, onTimeUpdate]);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate]);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.volume = muted ? 0 : volume;
    }
  }, [volume, muted]);

  const togglePlay = async () => {
    const audio = audioRef.current;
    if (!audio) return;
    setAudioError(null);
    if (audio.paused) {
      try {
        await audio.play();
      } catch {
        setAudioError("无法播放音频，请确认音频文件就绪。");
      }
    } else {
      audio.pause();
    }
  };

  const handleStemSwitch = (nextStem: StemName) => {
    if (nextStem === stem) return;
    if (nextStem === "vocals" && !hasVocalsStem) return;
    if (nextStem === "instrumental" && !hasInstrumentalStem) return;

    const audio = audioRef.current;
    pendingRestoreRef.current = {
      time: audio ? audio.currentTime : currentTime,
      shouldPlay: audio ? !audio.paused : isPlaying,
      rate: playbackRate,
    };
    setAudioError(null);
    setStem(nextStem);
    const labelMap: Record<StemName, string> = {
      mix: "原曲",
      instrumental: "纯伴奏",
      vocals: "纯人声",
    };
    onAnnounce(`音轨已切换为${labelMap[nextStem]}`);
  };

  const cycleRate = () => {
    const idx = PLAYBACK_RATES.indexOf(
      playbackRate as (typeof PLAYBACK_RATES)[number],
    );
    const next = PLAYBACK_RATES[(idx + 1) % PLAYBACK_RATES.length];
    setPlaybackRate(next);
  };

  return (
    <footer
      aria-label="音频播放器"
      className="border-t border-stone bg-surface px-4 lg:px-6 py-2 shadow-[0_-2px_10px_rgba(36,28,27,0.04)]"
    >
      <audio
        ref={audioRef}
        src={audioSrc}
        preload="metadata"
        onLoadedMetadata={(e) => {
          const el = e.currentTarget;
          setDuration(Number.isFinite(el.duration) ? el.duration : 0);
          el.volume = muted ? 0 : volume;
          const restore = pendingRestoreRef.current;
          if (restore) {
            pendingRestoreRef.current = null;
            el.currentTime = Math.min(
              restore.time,
              Number.isFinite(el.duration) ? el.duration : restore.time,
            );
            el.playbackRate = restore.rate;
            if (restore.shouldPlay) {
              void el.play().catch(() => {
                onPlayStateChange(false);
              });
            }
          } else {
            el.playbackRate = playbackRate;
          }
        }}
        onTimeUpdate={(e) => {
          const t = e.currentTarget.currentTime;
          if (
            loopA !== null &&
            loopB !== null &&
            loopB > loopA + 0.2 &&
            t >= loopB
          ) {
            e.currentTarget.currentTime = loopA;
            onTimeUpdate(loopA);
            return;
          }
          onTimeUpdate(t);
        }}
        onPlay={() => onPlayStateChange(true)}
        onPause={() => onPlayStateChange(false)}
        onEnded={() => onPlayStateChange(false)}
        onError={() => {
          onPlayStateChange(false);
          setAudioError("当前音轨加载失败。");
        }}
      />

      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-4 gap-y-2">
        {/* Left: Play/Pause + Seek + Time */}
        <div className="flex flex-1 min-w-[240px] items-center gap-3">
          <button
            type="button"
            onClick={togglePlay}
            aria-label={isPlaying ? "暂停" : "播放"}
            className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-burgundy text-white hover:bg-burgundy-hover transition-colors shadow-xs"
          >
            {isPlaying ? (
              <Pause className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Play className="h-4 w-4 translate-x-0.5" aria-hidden="true" />
            )}
          </button>

          <span className="font-mono text-xs text-ink tabular-nums w-11 text-right shrink-0">
            {formatDuration(currentTime)}
          </span>

          <div className="flex-1 min-w-[100px] flex items-center">
            <label htmlFor={seekId} className="visually-hidden">
              播放进度
            </label>
            <input
              id={seekId}
              type="range"
              min={0}
              max={duration > 0 ? duration : 100}
              step={0.1}
              value={Math.min(currentTime, duration > 0 ? duration : 100)}
              onChange={(e) => {
                const val = Number.parseFloat(e.target.value);
                if (audioRef.current) {
                  audioRef.current.currentTime = val;
                }
                onTimeUpdate(val);
              }}
              className="h-1.5 w-full cursor-pointer accent-burgundy"
            />
          </div>

          <span className="font-mono text-xs text-muted tabular-nums w-11 shrink-0">
            {formatDuration(duration)}
          </span>
        </div>

        {/* Center: Speed + AB Loop */}
        <div className="flex items-center gap-1.5 text-xs">
          <button
            type="button"
            onClick={cycleRate}
            title="切换倍速"
            className="rounded-lg border border-stone bg-paper px-2 py-1 font-mono text-[11px] font-semibold text-ink hover:border-burgundy hover:text-burgundy tabular-nums transition-colors"
          >
            {playbackRate.toFixed(playbackRate === 1 ? 1 : 2).replace(/\.00$/, ".0")}x
          </button>

          <div
            className="inline-flex items-center rounded-lg border border-stone bg-paper p-0.5 text-[11px]"
            role="group"
            aria-label="AB 循环控制"
          >
            <button
              type="button"
              onClick={() => {
                setLoopA(currentTime);
                if (loopB !== null && loopB <= currentTime) {
                  setLoopB(null);
                }
              }}
              title="设定 A 点"
              className={`rounded px-1.5 py-0.5 font-mono tabular-nums transition-colors ${
                loopA !== null
                  ? "bg-burgundy text-white"
                  : "text-muted hover:text-ink"
              }`}
            >
              A{loopA !== null ? ` ${formatDuration(loopA)}` : ""}
            </button>
            <button
              type="button"
              onClick={() => {
                if (loopA === null) {
                  setLoopA(0);
                }
                setLoopB(currentTime);
              }}
              title="设定 B 点"
              className={`rounded px-1.5 py-0.5 font-mono tabular-nums transition-colors ${
                loopB !== null
                  ? "bg-burgundy text-white"
                  : "text-muted hover:text-ink"
              }`}
            >
              B{loopB !== null ? ` ${formatDuration(loopB)}` : ""}
            </button>
            {(loopA !== null || loopB !== null) && (
              <button
                type="button"
                onClick={() => {
                  setLoopA(null);
                  setLoopB(null);
                }}
                aria-label="清除 AB 循环"
                title="清除 AB 循环"
                className="inline-flex items-center px-1 text-burgundy hover:opacity-75"
              >
                <Repeat className="h-3 w-3" aria-hidden="true" />
              </button>
            )}
          </div>
        </div>

        {/* Right: Stem Switcher + Volume */}
        <div className="flex items-center gap-3">
          <div
            role="group"
            aria-label="音轨切换"
            className="inline-flex items-center rounded-lg border border-stone bg-panel p-0.5 text-[11px]"
          >
            {(
              [
                { id: "mix", label: "原曲", ready: true },
                {
                  id: "instrumental",
                  label: "纯伴奏",
                  ready: hasInstrumentalStem,
                },
                { id: "vocals", label: "纯人声", ready: hasVocalsStem },
              ] as const
            ).map((item) => {
              const active = stem === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  disabled={!item.ready}
                  title={
                    item.ready
                      ? `切换至${item.label}`
                      : "点击上方提取人声与简谱后可用"
                  }
                  onClick={() => handleStemSwitch(item.id)}
                  className={`rounded-md px-2 py-1 font-medium transition-colors ${
                    active
                      ? "bg-surface text-burgundy shadow-2xs"
                      : item.ready
                        ? "text-ink hover:text-burgundy"
                        : "text-muted/45 cursor-not-allowed"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </div>

          <div className="hidden sm:flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setMuted((m) => !m)}
              aria-label={muted ? "取消静音" : "静音"}
              className="inline-flex h-7 w-7 items-center justify-center rounded-md text-muted hover:bg-panel hover:text-ink"
            >
              {muted || volume === 0 ? (
                <VolumeX className="h-4 w-4" aria-hidden="true" />
              ) : (
                <Volume2 className="h-4 w-4" aria-hidden="true" />
              )}
            </button>
            <label htmlFor={volumeId} className="visually-hidden">
              音量
            </label>
            <input
              id={volumeId}
              type="range"
              min={0}
              max={1}
              step={0.02}
              value={muted ? 0 : volume}
              onChange={(e) => {
                const v = Number.parseFloat(e.target.value);
                setVolume(v);
                if (v > 0 && muted) setMuted(false);
              }}
              className="h-1.5 w-16 cursor-pointer accent-burgundy"
            />
          </div>
        </div>
      </div>

      {audioError && (
        <p role="alert" className="mt-1 text-center text-[11px] text-burgundy">
          {audioError}
        </p>
      )}
    </footer>
  );
}
