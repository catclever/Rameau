import {
  forwardRef,
  useCallback,
  useEffect,
  useId,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  AlertTriangle,
  FileAudio,
  Mic,
  Pause,
  Play,
  Square,
  Trash2,
  Upload,
} from "lucide-react";
import { formatDuration } from "../utils/musicTheory";
import {
  createMicrophoneRecorder,
  isMicrophoneCaptureSupported,
  type MicrophoneRecorderController,
} from "../utils/wavEncoder";

export interface VocalRecorderHandle {
  seekAndPlay: (startSec: number, durationSec?: number) => void;
  seek: (sec: number) => void;
  pause: () => void;
}

export interface VocalRecorderProps {
  vocalFile: File | null;
  onVocalFileChange: (file: File | null) => void;
  onTimeUpdate?: (sec: number) => void;
  onPlayStateChange?: (playing: boolean) => void;
  disabled?: boolean;
}

function formatRecordingTimer(seconds: number): string {
  const safe = Math.max(0, seconds);
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  const tenths = Math.floor((safe * 10) % 10);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

export const VocalRecorder = forwardRef<
  VocalRecorderHandle,
  VocalRecorderProps
>(function VocalRecorder(
  {
    vocalFile,
    onVocalFileChange,
    onTimeUpdate,
    onPlayStateChange,
    disabled = false,
  },
  ref,
) {
  const uploadInputId = useId();
  const seekSliderId = useId();

  const support = useMemo(() => isMicrophoneCaptureSupported(), []);

  const [isRecording, setIsRecording] = useState(false);
  const [isFinalizing, setIsFinalizing] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [micError, setMicError] = useState<string | null>(null);

  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [audioError, setAudioError] = useState<string | null>(null);

  const recorderRef = useRef<MicrophoneRecorderController | null>(null);
  const recordStartMsRef = useRef<number>(0);
  const timerIdRef = useRef<number | null>(null);
  const audioRef = useRef<HTMLAudioElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const rafRef = useRef<number | null>(null);
  const autoStopAtRef = useRef<number | null>(null);

  // Manage object URL lifecycle cleanly
  useEffect(() => {
    if (!vocalFile) {
      setPreviewUrl(null);
      setCurrentTime(0);
      setDuration(0);
      setIsPlaying(false);
      setAudioError(null);
      onTimeUpdate?.(0);
      onPlayStateChange?.(false);
      return;
    }

    const url = URL.createObjectURL(vocalFile);
    setPreviewUrl(url);
    setCurrentTime(0);
    setDuration(0);
    setIsPlaying(false);
    setAudioError(null);
    autoStopAtRef.current = null;
    onTimeUpdate?.(0);
    onPlayStateChange?.(false);

    return () => {
      URL.revokeObjectURL(url);
    };
  }, [vocalFile, onPlayStateChange, onTimeUpdate]);

  // Cleanup active recorder if unmounted mid-recording
  useEffect(() => {
    return () => {
      if (timerIdRef.current !== null) {
        window.clearInterval(timerIdRef.current);
      }
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
      }
      recorderRef.current?.cancel();
    };
  }, []);

  // High-frequency playhead sync during playback + optional clip auto-stop
  useEffect(() => {
    if (!isPlaying) {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      return;
    }

    const tick = () => {
      const audio = audioRef.current;
      if (!audio || audio.paused) return;
      const t = audio.currentTime;
      setCurrentTime(t);
      onTimeUpdate?.(t);

      const stopAt = autoStopAtRef.current;
      if (stopAt !== null && t >= stopAt) {
        autoStopAtRef.current = null;
        audio.pause();
        return;
      }
      rafRef.current = window.requestAnimationFrame(tick);
    };

    rafRef.current = window.requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [isPlaying, onTimeUpdate]);

  const stopTimer = useCallback(() => {
    if (timerIdRef.current !== null) {
      window.clearInterval(timerIdRef.current);
      timerIdRef.current = null;
    }
  }, []);

  const handleStartRecording = async () => {
    if (disabled || isRecording || isFinalizing) return;
    setMicError(null);

    if (audioRef.current && !audioRef.current.paused) {
      audioRef.current.pause();
    }

    const controller = createMicrophoneRecorder({
      onLevel: (rms) => setMicLevel(rms),
      onError: (err) => setMicError(err.message),
    });
    recorderRef.current = controller;

    try {
      await controller.start();
      recordStartMsRef.current = performance.now();
      setElapsedSec(0);
      setIsRecording(true);
      timerIdRef.current = window.setInterval(() => {
        setElapsedSec((performance.now() - recordStartMsRef.current) / 1000);
      }, 100);
    } catch (err) {
      recorderRef.current = null;
      setIsRecording(false);
      setMicLevel(0);
      const name = err instanceof DOMException ? err.name : "";
      if (name === "NotAllowedError" || name === "PermissionDeniedError") {
        setMicError(
          "浏览器拒绝了麦克风权限。请在地址栏权限设置中允许麦克风，或直接点击右侧「上传本地清唱音频」。",
        );
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        setMicError(
          "未检测到可用麦克风设备，请接入麦克风或直接上传本地清唱音频。",
        );
      } else {
        setMicError(
          err instanceof Error
            ? err.message
            : "无法开启麦克风录音，请改用本地清唱音频上传。",
        );
      }
    }
  };

  const handleStopRecording = async () => {
    const controller = recorderRef.current;
    if (!controller || !isRecording) return;

    stopTimer();
    setIsRecording(false);
    setIsFinalizing(true);
    setMicLevel(0);

    try {
      const wavFile = await controller.stop();
      onVocalFileChange(wavFile);
    } catch (err) {
      setMicError(
        err instanceof Error ? err.message : "录音编码失败，请重试。",
      );
    } finally {
      recorderRef.current = null;
      setIsFinalizing(false);
    }
  };

  const togglePlayback = async () => {
    const audio = audioRef.current;
    if (!audio || !previewUrl) return;
    setAudioError(null);
    autoStopAtRef.current = null;
    if (audio.paused) {
      try {
        await audio.play();
      } catch {
        setAudioError("当前浏览器无法播放此音频格式。");
      }
    } else {
      audio.pause();
    }
  };

  useImperativeHandle(
    ref,
    () => ({
      seekAndPlay(startSec: number, durationSec?: number) {
        const audio = audioRef.current;
        if (!audio || !previewUrl) return;
        setAudioError(null);
        const clampedStart = Math.max(
          0,
          duration > 0 ? Math.min(startSec, Math.max(0, duration - 0.05)) : startSec,
        );
        audio.currentTime = clampedStart;
        setCurrentTime(clampedStart);
        onTimeUpdate?.(clampedStart);
        autoStopAtRef.current =
          durationSec !== undefined && durationSec > 0
            ? clampedStart + durationSec
            : null;
        void audio.play().catch(() => {
          setAudioError("无法播放音频片段，请手动点击播放按钮。");
        });
      },
      seek(sec: number) {
        const audio = audioRef.current;
        if (!audio || !previewUrl) return;
        autoStopAtRef.current = null;
        const clamped = Math.max(
          0,
          duration > 0 ? Math.min(sec, duration) : sec,
        );
        audio.currentTime = clamped;
        setCurrentTime(clamped);
        onTimeUpdate?.(clamped);
      },
      pause() {
        autoStopAtRef.current = null;
        if (audioRef.current && !audioRef.current.paused) {
          audioRef.current.pause();
        }
      },
    }),
    [duration, onTimeUpdate, previewUrl],
  );

  const handleFilePicked = (file: File | undefined) => {
    if (!file) return;
    setMicError(null);
    setAudioError(null);
    onVocalFileChange(file);
  };

  const micUnavailableMessage = !support.supported
    ? support.message
    : micError;

  const takeLengthHint =
    isRecording && elapsedSec > 0
      ? elapsedSec < 5
        ? "继续唱（建议 5–15 秒）"
        : elapsedSec <= 15
          ? "时长理想，可随时停止"
          : "已满 15 秒，可停止录音"
      : "建议录制 5–15 秒清晰人声（自动编码为 16kHz 单声道 WAV）";

  return (
    <section
      aria-label="清唱采集与本地回放"
      className="rounded-2xl border border-stone bg-paper/75 p-4 lg:p-5 space-y-3.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-0.5">
          <div className="flex items-center gap-2">
            <span className="inline-flex h-6 w-6 items-center justify-center rounded-full bg-burgundy-tint text-burgundy">
              <Mic className="h-3.5 w-3.5" aria-hidden="true" />
            </span>
            <h3 className="font-serif text-sm font-bold text-ink">
              清唱音频采集（共用录音槽）
            </h3>
            <span className="rounded-full border border-stone bg-surface px-2 py-0.5 text-[11px] font-medium text-muted">
              支持 音准分析 & 唱一句定调
            </span>
          </div>
          <p className="text-xs text-muted">{takeLengthHint}</p>
        </div>

        {/* Side-by-side Record + Local Upload controls */}
        <div className="flex flex-wrap items-center gap-2">
          {!isRecording ? (
            <button
              type="button"
              disabled={disabled || !support.supported || isFinalizing}
              onClick={handleStartRecording}
              className="inline-flex items-center gap-1.5 rounded-xl bg-burgundy px-3.5 py-2 text-xs font-semibold text-white hover:bg-burgundy-hover disabled:opacity-45 disabled:cursor-not-allowed transition-colors shadow-xs"
            >
              <Mic className="h-3.5 w-3.5" aria-hidden="true" />
              {isFinalizing ? "编码 WAV 中…" : "开始麦克风录音"}
            </button>
          ) : (
            <button
              type="button"
              onClick={handleStopRecording}
              className="inline-flex items-center gap-1.5 rounded-xl bg-burgundy px-3.5 py-2 text-xs font-semibold text-white hover:bg-burgundy-hover transition-colors shadow-xs"
            >
              <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
              停止并生成 WAV ({formatRecordingTimer(elapsedSec)})
            </button>
          )}

          <label
            htmlFor={uploadInputId}
            className={`inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-stone bg-surface px-3.5 py-2 text-xs font-medium text-ink hover:border-patina hover:text-patina transition-colors ${
              disabled || isRecording ? "pointer-events-none opacity-50" : ""
            }`}
          >
            <Upload className="h-3.5 w-3.5 text-patina" aria-hidden="true" />
            上传本地清唱音频
          </label>
          <input
            ref={fileInputRef}
            id={uploadInputId}
            type="file"
            accept=".wav,.mp3,.m4a,.webm,.ogg,.flac,audio/*"
            disabled={disabled || isRecording}
            onChange={(e) => {
              handleFilePicked(e.target.files?.[0]);
              e.target.value = "";
            }}
            className="visually-hidden"
          />
        </div>
      </div>

      {/* Live RMS level & timer bar while recording */}
      {isRecording && (
        <div
          role="status"
          aria-live="polite"
          className="rounded-xl border border-burgundy/25 bg-surface px-3.5 py-2.5 space-y-2"
        >
          <div className="flex items-center justify-between text-xs">
            <span className="inline-flex items-center gap-2 font-medium text-burgundy">
              <span className="inline-block h-2 w-2 rounded-full bg-burgundy animate-pulse" />
              正在录制清唱…
            </span>
            <span className="font-mono font-semibold text-ink tabular-nums">
              {formatRecordingTimer(elapsedSec)}
              <span className="ml-1.5 text-[11px] font-normal text-muted">
                / 建议 00:05.0 – 00:15.0
              </span>
            </span>
          </div>

          <div className="flex items-center gap-2.5">
            <span className="text-[11px] text-muted shrink-0">输入电平</span>
            <div
              className="h-2 flex-1 overflow-hidden rounded-full bg-panel"
              aria-hidden="true"
            >
              <div
                className={`h-full transition-[width] duration-75 ${
                  micLevel > 0.85
                    ? "bg-burgundy"
                    : micLevel > 0.55
                      ? "bg-[#C78A28]"
                      : "bg-patina"
                }`}
                style={{ width: `${Math.round(micLevel * 100)}%` }}
              />
            </div>
            <span className="w-9 text-right font-mono text-[11px] text-muted tabular-nums">
              {Math.round(micLevel * 100)}%
            </span>
          </div>
        </div>
      )}

      {/* Graceful HTTP / permission fallback */}
      {micUnavailableMessage && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#C78A28]/35 bg-[#FDF7EC] px-3.5 py-2.5 text-xs text-ink"
        >
          <div className="flex items-start gap-2 min-w-0 flex-1">
            <AlertTriangle
              className="mt-0.5 h-4 w-4 shrink-0 text-[#C78A28]"
              aria-hidden="true"
            />
            <p className="leading-relaxed">{micUnavailableMessage}</p>
          </div>
          <button
            type="button"
            disabled={disabled || isRecording}
            onClick={() => fileInputRef.current?.click()}
            className="shrink-0 rounded-lg border border-[#C78A28]/40 bg-surface px-2.5 py-1 text-[11px] font-semibold text-ink hover:border-patina hover:text-patina transition-colors"
          >
            选择音频文件 (.wav/.mp3/.m4a)
          </button>
        </div>
      )}

      {/* Preview player for current vocal file */}
      {vocalFile && previewUrl && (
        <div className="rounded-xl border border-stone bg-surface px-3.5 py-2.5 space-y-2">
          <audio
            ref={audioRef}
            src={previewUrl}
            preload="metadata"
            onLoadedMetadata={(e) => {
              const dur = e.currentTarget.duration;
              setDuration(Number.isFinite(dur) ? dur : 0);
            }}
            onTimeUpdate={(e) => {
              const t = e.currentTarget.currentTime;
              setCurrentTime(t);
              onTimeUpdate?.(t);
            }}
            onPlay={() => {
              setIsPlaying(true);
              onPlayStateChange?.(true);
            }}
            onPause={() => {
              setIsPlaying(false);
              onPlayStateChange?.(false);
            }}
            onEnded={() => {
              autoStopAtRef.current = null;
              setIsPlaying(false);
              onPlayStateChange?.(false);
            }}
            onError={() => {
              setIsPlaying(false);
              onPlayStateChange?.(false);
              setAudioError("预览音频加载失败，仍可尝试直接提交后端分析。");
            }}
          />

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 min-w-0">
              <FileAudio
                className="h-4 w-4 shrink-0 text-patina"
                aria-hidden="true"
              />
              <span className="truncate font-medium text-ink">
                {vocalFile.name}
              </span>
              <span className="shrink-0 rounded bg-panel px-1.5 py-0.5 font-mono text-[11px] text-muted tabular-nums">
                {(vocalFile.size / 1024).toFixed(0)} KB
              </span>
            </div>

            <button
              type="button"
              disabled={disabled || isRecording}
              onClick={() => onVocalFileChange(null)}
              aria-label="清除当前清唱音频"
              className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] text-muted hover:bg-panel hover:text-burgundy disabled:opacity-45 transition-colors"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              清除
            </button>
          </div>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={togglePlayback}
              aria-label={isPlaying ? "暂停清唱预览" : "播放清唱预览"}
              className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-patina text-white hover:opacity-90 transition-opacity"
            >
              {isPlaying ? (
                <Pause className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Play
                  className="h-3.5 w-3.5 translate-x-0.5"
                  aria-hidden="true"
                />
              )}
            </button>

            <span className="w-10 text-right font-mono text-[11px] text-ink tabular-nums shrink-0">
              {formatDuration(currentTime)}
            </span>

            <label htmlFor={seekSliderId} className="visually-hidden">
              清唱预览播放进度
            </label>
            <input
              id={seekSliderId}
              type="range"
              min={0}
              max={duration > 0 ? duration : 10}
              step={0.05}
              value={Math.min(currentTime, duration > 0 ? duration : 10)}
              onChange={(e) => {
                const nextTime = Number.parseFloat(e.target.value);
                autoStopAtRef.current = null;
                if (audioRef.current) {
                  audioRef.current.currentTime = nextTime;
                }
                setCurrentTime(nextTime);
                onTimeUpdate?.(nextTime);
              }}
              className="h-1.5 flex-1 cursor-pointer accent-patina"
            />

            <span className="w-10 font-mono text-[11px] text-muted tabular-nums shrink-0">
              {formatDuration(duration)}
            </span>
          </div>

          {audioError && (
            <p className="text-[11px] text-burgundy">{audioError}</p>
          )}
        </div>
      )}
    </section>
  );
});
