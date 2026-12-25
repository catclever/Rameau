import { useEffect, useId, useRef, useState, type DragEvent, type FormEvent } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Disc3,
  FileAudio,
  FileText,
  Globe,
  Loader2,
  Mic,
  Music,
  Pause,
  Play,
  Plus,
  Search,
  Square,
  Trash2,
  Upload,
} from "lucide-react";
import {
  createSongFromAudio,
  createSongFromChordPro,
  getMusicPreviewUrl,
  resolveApiError,
  searchSongs,
  uploadAudioSong,
} from "../api/client";
import type {
  JobResponse,
  SearchSource,
  SongResponse,
  TrackCandidateResponse,
} from "../api/types";
import { formatDuration, formatJobStageLabel } from "../utils/musicTheory";

type IngestTab = "search" | "upload" | "chordpro";

interface SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  songs: SongResponse[];
  selectedSongId: string | null;
  activeJobsBySongId: Record<string, JobResponse>;
  loadingSongs: boolean;
  onSelectSong: (songId: string) => void;
  onDeleteSong: (songId: string) => Promise<void>;
  onSongCreated: (song: SongResponse, job?: JobResponse) => void;
  onOpenStandaloneStudio: () => void;
  isStandaloneStudio: boolean;
  onAnnounce: (msg: string) => void;
  onPreviewStart?: () => void;
  stopPreviewNonce?: number;
}

const SAMPLE_CHORDPRO = `{title: 晴天 (示例弹唱谱)}
{artist: Demo}
{key: G Major}

{comment: Verse}
[G]故事的小黄[D]花 从[Em]出生那年就[Bm]飘着
[C]童年的荡秋[G]千 随[Am]记忆一直晃到[D]现在`;

const SOURCE_OPTIONS: { value: SearchSource; label: string }[] = [
  { value: "qq", label: "QQ 音乐" },
  { value: "netease", label: "网易云音乐" },
  { value: "youtube", label: "YouTube" },
  { value: "all", label: "全部源" },
];

export function Sidebar({
  collapsed,
  onToggleCollapse,
  songs,
  selectedSongId,
  activeJobsBySongId,
  loadingSongs,
  onSelectSong,
  onDeleteSong,
  onSongCreated,
  onOpenStandaloneStudio,
  isStandaloneStudio,
  onAnnounce,
  onPreviewStart,
  stopPreviewNonce,
}: SidebarProps) {
  const [ingestOpen, setIngestOpen] = useState(true);
  const [ingestTab, setIngestTab] = useState<IngestTab>("search");

  // Search state (default source MUST be "qq")
  const [searchQuery, setSearchQuery] = useState("");
  const [searchSource, setSearchSource] = useState<SearchSource>("qq");
  const [searching, setSearching] = useState(false);
  const [searchResults, setSearchResults] = useState<TrackCandidateResponse[]>(
    [],
  );
  const [searchExtractVocals, setSearchExtractVocals] = useState(false);
  const [importingTrackKey, setImportingTrackKey] = useState<string | null>(
    null,
  );

  // Search streaming preview state
  const previewAudioRef = useRef<HTMLAudioElement>(null);
  const [previewKey, setPreviewKey] = useState<string | null>(null);
  const [previewPlaying, setPreviewPlaying] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewTime, setPreviewTime] = useState(0);
  const [previewDuration, setPreviewDuration] = useState(0);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const stopPreview = () => {
    const audio = previewAudioRef.current;
    if (audio) {
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
    }
    setPreviewKey(null);
    setPreviewPlaying(false);
    setPreviewLoading(false);
    setPreviewTime(0);
    setPreviewDuration(0);
    setPreviewError(null);
  };

  useEffect(() => {
    if (!stopPreviewNonce) return;
    if (previewAudioRef.current && !previewAudioRef.current.paused) {
      previewAudioRef.current.pause();
      setPreviewPlaying(false);
    }
  }, [stopPreviewNonce]);

  const handleTogglePreview = async (item: TrackCandidateResponse) => {
    const key = `${item.source}:${item.track_id}`;
    const audio = previewAudioRef.current;
    if (!audio) return;

    setPreviewError(null);
    if (previewKey === key) {
      if (audio.paused) {
        onPreviewStart?.();
        try {
          setPreviewLoading(true);
          await audio.play();
        } catch {
          setPreviewLoading(false);
          setPreviewError("试听播放失败，请稍后重试或切换音源。");
        }
      } else {
        audio.pause();
      }
      return;
    }

    const previewUrl = getMusicPreviewUrl(item, "128k");
    if (!previewUrl) {
      setPreviewError("该候选歌曲暂无可试听地址。");
      return;
    }

    onPreviewStart?.();
    setPreviewKey(key);
    setPreviewTime(0);
    setPreviewDuration(item.duration_sec ?? 0);
    setPreviewPlaying(false);
    setPreviewLoading(true);

    audio.src = previewUrl;
    audio.load();
    try {
      await audio.play();
      onAnnounce(`正在试听《${item.title}》`);
    } catch {
      setPreviewLoading(false);
      setPreviewPlaying(false);
      setPreviewError("该音源暂时无法试听，可尝试切换音源或直接导入。");
    }
  };

  // Upload state
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadTitle, setUploadTitle] = useState("");
  const [uploadArtist, setUploadArtist] = useState("");
  const [uploadExtractVocals, setUploadExtractVocals] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);

  // ChordPro state
  const [cpTitle, setCpTitle] = useState("");
  const [cpArtist, setCpArtist] = useState("");
  const [cpKey, setCpKey] = useState("");
  const [cpText, setCpText] = useState("");
  const [creatingCp, setCreatingCp] = useState(false);

  // Error / Delete confirm
  const [ingestError, setIngestError] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const searchInputId = useId();
  const searchSourceId = useId();
  const searchExtractId = useId();
  const uploadFileId = useId();
  const uploadTitleId = useId();
  const uploadArtistId = useId();
  const uploadExtractId = useId();
  const cpTitleId = useId();
  const cpArtistId = useId();
  const cpKeyId = useId();
  const cpTextId = useId();

  const handleSearch = async (e: FormEvent) => {
    e.preventDefault();
    const q = searchQuery.trim();
    if (!q) return;
    stopPreview();
    setSearching(true);
    setIngestError(null);
    try {
      const res = await searchSongs(q, searchSource, 8);
      setSearchResults(res.items);
      onAnnounce(`搜到 ${res.count} 首候选歌曲`);
    } catch (err) {
      setIngestError(resolveApiError(err));
    } finally {
      setSearching(false);
    }
  };

  const handleImportCandidate = async (candidate: TrackCandidateResponse) => {
    const key = `${candidate.source}:${candidate.track_id}`;
    setImportingTrackKey(key);
    setIngestError(null);
    try {
      let sourceRef: string | null = null;
      if (candidate.source === "youtube") {
        sourceRef = candidate.url;
      } else {
        const lx =
          candidate.lx_source ?? (candidate.source === "qq" ? "tx" : "wy");
        sourceRef = `lx://${lx}/${candidate.track_id}`;
      }

      if (!sourceRef) {
        throw new Error("该候选歌曲缺少可用的音频来源地址。");
      }

      const res = await createSongFromAudio({
        title: candidate.title,
        artist: candidate.artist,
        source_ref: sourceRef,
        extract_vocals: searchExtractVocals,
      });
      onSongCreated(res.song, res.job);
      onAnnounce(`已将《${res.song.title}》加入后台分析队列`);
    } catch (err) {
      setIngestError(resolveApiError(err));
    } finally {
      setImportingTrackKey(null);
    }
  };

  const handleUploadSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!uploadFile) {
      setIngestError("请先选择一个音频文件。");
      return;
    }
    setUploading(true);
    setIngestError(null);
    try {
      const res = await uploadAudioSong({
        file: uploadFile,
        title: uploadTitle || undefined,
        artist: uploadArtist || undefined,
        extract_vocals: uploadExtractVocals,
      });
      setUploadFile(null);
      setUploadTitle("");
      setUploadArtist("");
      onSongCreated(res.song, res.job);
      onAnnounce(`已上传《${res.song.title}》并开始分析`);
    } catch (err) {
      setIngestError(resolveApiError(err));
    } finally {
      setUploading(false);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      setUploadFile(file);
      setIngestError(null);
    }
  };

  const handleChordProSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!cpText.trim()) {
      setIngestError("请输入 ChordPro 谱面文本。");
      return;
    }
    setCreatingCp(true);
    setIngestError(null);
    try {
      const song = await createSongFromChordPro({
        title: cpTitle.trim() || null,
        artist: cpArtist.trim() || null,
        original_key: cpKey.trim() || null,
        chordpro_text: cpText,
      });
      setCpTitle("");
      setCpArtist("");
      setCpKey("");
      setCpText("");
      onSongCreated(song);
      onAnnounce(`已导入 ChordPro 曲谱《${song.title}》`);
    } catch (err) {
      setIngestError(resolveApiError(err));
    } finally {
      setCreatingCp(false);
    }
  };

  if (collapsed) {
    return (
      <aside
        aria-label="曲库侧边栏（已折叠）"
        className="flex w-14 shrink-0 flex-col items-center border-r border-stone bg-panel/80 py-3 gap-3"
      >
        <button
          type="button"
          onClick={onToggleCollapse}
          aria-label="展开曲库侧边栏"
          title="展开曲库与导歌"
          className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-stone bg-surface text-ink hover:border-burgundy hover:text-burgundy transition-colors"
        >
          <ChevronRight className="h-4 w-4" aria-hidden="true" />
        </button>

        <div className="h-px w-7 bg-stone" />

        <button
          type="button"
          onClick={onOpenStandaloneStudio}
          aria-label="独立清唱测评"
          title="独立清唱测评"
          className={`inline-flex h-9 w-9 items-center justify-center rounded-lg transition-colors ${
            isStandaloneStudio
              ? "bg-burgundy text-white"
              : "bg-surface text-burgundy border border-stone hover:bg-burgundy-tint"
          }`}
        >
          <Mic className="h-4 w-4" aria-hidden="true" />
        </button>

        <div className="mt-1 flex flex-1 flex-col items-center gap-2 overflow-y-auto w-full px-2">
          {songs.slice(0, 12).map((song) => {
            const active = song.id === selectedSongId && !isStandaloneStudio;
            return (
              <button
                key={song.id}
                type="button"
                onClick={() => onSelectSong(song.id)}
                title={`${song.title}${song.artist ? ` - ${song.artist}` : ""}`}
                aria-label={`选择歌曲 ${song.title}`}
                className={`inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-xs font-serif font-semibold transition-colors ${
                  active
                    ? "bg-burgundy text-white"
                    : "bg-surface border border-stone text-ink hover:border-burgundy"
                }`}
              >
                {song.title.slice(0, 1)}
              </button>
            );
          })}
        </div>
      </aside>
    );
  }

  return (
    <aside
      aria-label="曲库与导歌"
      className="flex w-80 lg:w-[340px] shrink-0 flex-col border-r border-stone bg-panel/75 h-full overflow-hidden"
    >
      {/* Top Brand & Collapse */}
      <div className="flex items-center justify-between border-b border-stone px-4 py-3 bg-surface/65">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-burgundy text-white shadow-xs">
            <Music className="h-4 w-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="font-serif text-base font-bold tracking-tight text-ink leading-tight">
              Rameau
            </div>
            <div className="text-[11px] text-muted truncate">
              智谱扒谱 · 移调 · 练唱
            </div>
          </div>
        </div>
        <button
          type="button"
          onClick={onToggleCollapse}
          aria-label="折叠侧边栏"
          title="折叠侧边栏"
          className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-muted hover:bg-panel hover:text-ink transition-colors"
        >
          <ChevronLeft className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      {/* Quick Standalone Intonation Studio Button */}
      <div className="px-3.5 pt-3 pb-2">
        <button
          type="button"
          onClick={onOpenStandaloneStudio}
          className={`flex w-full items-center justify-between rounded-xl border px-3 py-2 text-left text-xs font-medium transition-colors ${
            isStandaloneStudio
              ? "border-burgundy bg-burgundy text-white shadow-xs"
              : "border-burgundy/30 bg-burgundy-tint/60 text-burgundy hover:bg-burgundy-tint"
          }`}
        >
          <span className="inline-flex items-center gap-2">
            <Mic className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>独立清唱测评</span>
          </span>
          <span
            className={`rounded-full px-1.5 py-0.5 text-[10px] ${
              isStandaloneStudio
                ? "bg-white/20 text-white"
                : "bg-surface text-burgundy border border-burgundy/20"
            }`}
          >
            无需伴奏
          </span>
        </button>
      </div>

      {/* Dual-track Ingestion Drawer */}
      <div className="mx-3.5 mb-2 rounded-xl border border-stone bg-surface shadow-2xs">
        <button
          type="button"
          aria-expanded={ingestOpen}
          onClick={() => setIngestOpen((prev) => !prev)}
          className="flex w-full items-center justify-between px-3 py-2 text-xs font-semibold text-ink hover:bg-paper/60 rounded-t-xl transition-colors"
        >
          <span className="inline-flex items-center gap-1.5">
            <Plus className="h-3.5 w-3.5 text-burgundy" aria-hidden="true" />
            导入新曲目 / 扒谱
          </span>
          <span className="text-[11px] font-normal text-muted">
            {ingestOpen ? "收起" : "展开"}
          </span>
        </button>

        {ingestOpen && (
          <div className="border-t border-stone/70 px-3 pb-3 pt-2.5">
            {/* Tabs */}
            <div
              role="tablist"
              aria-label="导入方式"
              className="grid grid-cols-3 gap-1 rounded-lg bg-panel p-1 text-[11px]"
            >
              {(
                [
                  { id: "search", label: "联网搜歌", icon: Globe },
                  { id: "upload", label: "本地上传", icon: Upload },
                  { id: "chordpro", label: "ChordPro", icon: FileText },
                ] as const
              ).map(({ id, label, icon: Icon }) => {
                const active = ingestTab === id;
                return (
                  <button
                    key={id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => {
                      setIngestTab(id);
                      setIngestError(null);
                    }}
                    className={`inline-flex items-center justify-center gap-1 rounded-md py-1.5 font-medium transition-colors ${
                      active
                        ? "bg-surface text-burgundy shadow-2xs"
                        : "text-muted hover:text-ink"
                    }`}
                  >
                    <Icon className="h-3 w-3 shrink-0" aria-hidden="true" />
                    <span>{label}</span>
                  </button>
                );
              })}
            </div>

            {ingestError && (
              <div
                role="alert"
                className="mt-2 rounded-lg border border-burgundy/30 bg-burgundy-tint px-2.5 py-1.5 text-xs text-burgundy"
              >
                {ingestError}
              </div>
            )}

            {/* Tab 1: Search */}
            {ingestTab === "search" && (
              <form onSubmit={handleSearch} className="mt-2.5 space-y-2">
                <div className="flex gap-1.5">
                  <div className="flex-1 min-w-0">
                    <label htmlFor={searchInputId} className="visually-hidden">
                      搜索歌名或歌手
                    </label>
                    <input
                      id={searchInputId}
                      type="search"
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      placeholder="搜歌名 / 歌手…"
                      className="w-full rounded-lg border border-stone bg-paper/60 px-2.5 py-1.5 text-xs text-ink placeholder:text-muted/70"
                    />
                  </div>
                  <div>
                    <label htmlFor={searchSourceId} className="visually-hidden">
                      音源选择
                    </label>
                    <select
                      id={searchSourceId}
                      value={searchSource}
                      onChange={(e) =>
                        setSearchSource(e.target.value as SearchSource)
                      }
                      className="rounded-lg border border-stone bg-paper/60 px-2 py-1.5 text-xs text-ink"
                    >
                      {SOURCE_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor={searchExtractId}
                    className="inline-flex items-center gap-1.5 text-[11px] text-muted cursor-pointer select-none"
                  >
                    <input
                      id={searchExtractId}
                      type="checkbox"
                      checked={searchExtractVocals}
                      onChange={(e) => setSearchExtractVocals(e.target.checked)}
                      className="h-3.5 w-3.5 rounded border-stone accent-burgundy"
                    />
                    入库时同时提取人声与简谱
                  </label>
                  <button
                    type="submit"
                    disabled={searching || !searchQuery.trim()}
                    className="inline-flex items-center gap-1 rounded-lg bg-burgundy px-2.5 py-1 text-xs font-medium text-white hover:bg-burgundy-hover disabled:opacity-45 transition-colors"
                  >
                    <Search className="h-3 w-3" aria-hidden="true" />
                    {searching ? "搜索中…" : "搜索"}
                  </button>
                </div>

                {searchResults.length > 0 && (
                  <ul className="max-h-60 space-y-1.5 overflow-y-auto pt-1">
                    {searchResults.map((item) => {
                      const key = `${item.source}:${item.track_id}`;
                      const busy = importingTrackKey === key;
                      const isActivePreview = previewKey === key;
                      const isPreviewingNow = isActivePreview && previewPlaying;
                      const isPreviewLoadingNow = isActivePreview && previewLoading;
                      const effectiveDuration =
                        (isActivePreview && previewDuration > 0
                          ? previewDuration
                          : item.duration_sec) ?? 0;
                      return (
                        <li
                          key={key}
                          className={`rounded-lg border px-2.5 py-1.5 transition-colors ${
                            isActivePreview
                              ? "border-patina/50 bg-patina-tint/45"
                              : "border-stone/70 bg-paper/50"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-1.5">
                            <button
                              type="button"
                              onClick={() => void handleTogglePreview(item)}
                              aria-label={
                                isPreviewingNow
                                  ? `暂停试听 ${item.title}`
                                  : `试听 ${item.title}`
                              }
                              title={isPreviewingNow ? "暂停试听" : "试听 (128k)"}
                              className={`inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-full border transition-colors ${
                                isActivePreview
                                  ? "border-patina bg-patina text-white"
                                  : "border-stone bg-surface text-ink hover:border-patina hover:text-patina"
                              }`}
                            >
                              {isPreviewLoadingNow ? (
                                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                              ) : isPreviewingNow ? (
                                <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                              ) : (
                                <Play className="h-3.5 w-3.5 translate-x-[0.5px]" aria-hidden="true" />
                              )}
                            </button>
                            <div className="min-w-0 flex-1">
                              <p className="truncate text-xs font-medium text-ink">
                                {item.title}
                              </p>
                              <p className="truncate text-[11px] text-muted tabular-nums">
                                {[
                                  item.artist || "未知歌手",
                                  item.album,
                                  item.duration_sec
                                    ? formatDuration(item.duration_sec)
                                    : null,
                                ]
                                  .filter(Boolean)
                                  .join(" · ")}
                              </p>
                            </div>
                            <button
                              type="button"
                              disabled={busy || importingTrackKey !== null}
                              onClick={() => {
                                if (isActivePreview) stopPreview();
                                void handleImportCandidate(item);
                              }}
                              className="shrink-0 rounded-md border border-burgundy/40 bg-surface px-2 py-1 text-[11px] font-medium text-burgundy hover:bg-burgundy hover:text-white disabled:opacity-45 transition-colors"
                            >
                              {busy ? "导入中…" : "导入"}
                            </button>
                          </div>

                          {isActivePreview && (
                            <div className="mt-1.5 flex items-center gap-1.5">
                              <span className="font-mono text-[10px] text-muted tabular-nums w-8">
                                {formatDuration(previewTime)}
                              </span>
                              <input
                                type="range"
                                min={0}
                                max={Math.max(1, effectiveDuration)}
                                step={0.5}
                                value={Math.min(previewTime, Math.max(1, effectiveDuration))}
                                aria-label={`试听进度 ${item.title}`}
                                onChange={(e) => {
                                  const next = Number(e.target.value);
                                  setPreviewTime(next);
                                  if (previewAudioRef.current) {
                                    previewAudioRef.current.currentTime = next;
                                  }
                                }}
                                className="h-1 flex-1 accent-patina cursor-pointer"
                              />
                              <span className="font-mono text-[10px] text-muted tabular-nums w-8 text-right">
                                {effectiveDuration > 0
                                  ? formatDuration(effectiveDuration)
                                  : "--:--"}
                              </span>
                              <button
                                type="button"
                                onClick={stopPreview}
                                aria-label="停止试听"
                                title="停止试听"
                                className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded text-muted hover:bg-panel hover:text-burgundy"
                              >
                                <Square className="h-2.5 w-2.5 fill-current" aria-hidden="true" />
                              </button>
                            </div>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                )}

                {previewError && (
                  <p role="alert" className="text-[11px] text-burgundy">
                    {previewError}
                  </p>
                )}

                <audio
                  ref={previewAudioRef}
                  preload="none"
                  className="hidden"
                  onPlaying={() => {
                    setPreviewLoading(false);
                    setPreviewPlaying(true);
                    setPreviewError(null);
                  }}
                  onPause={() => setPreviewPlaying(false)}
                  onWaiting={() => setPreviewLoading(true)}
                  onCanPlay={() => setPreviewLoading(false)}
                  onTimeUpdate={(e) => setPreviewTime(e.currentTarget.currentTime)}
                  onLoadedMetadata={(e) => {
                    const dur = e.currentTarget.duration;
                    if (Number.isFinite(dur) && dur > 0) {
                      setPreviewDuration(dur);
                    }
                  }}
                  onEnded={() => {
                    setPreviewPlaying(false);
                    setPreviewTime(0);
                  }}
                  onError={() => {
                    if (previewKey) {
                      setPreviewLoading(false);
                      setPreviewPlaying(false);
                      setPreviewError("该音源暂时无法试听，可尝试切换音源或直接导入。");
                    }
                  }}
                />
              </form>
            )}

            {/* Tab 2: Upload */}
            {ingestTab === "upload" && (
              <form onSubmit={handleUploadSubmit} className="mt-2.5 space-y-2">
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={handleDrop}
                  className={`rounded-lg border border-dashed px-3 py-3 text-center transition-colors ${
                    dragOver
                      ? "border-burgundy bg-burgundy-tint/50"
                      : "border-stone bg-paper/50"
                  }`}
                >
                  <label
                    htmlFor={uploadFileId}
                    className="flex flex-col items-center gap-1 cursor-pointer"
                  >
                    <FileAudio
                      className="h-5 w-5 text-burgundy"
                      aria-hidden="true"
                    />
                    <span className="text-xs font-medium text-ink">
                      {uploadFile
                        ? uploadFile.name
                        : "点击选择或拖拽音频文件"}
                    </span>
                    <span className="text-[10px] text-muted">
                      支持 .mp3 .wav .flac .m4a .ogg .webm
                    </span>
                  </label>
                  <input
                    id={uploadFileId}
                    type="file"
                    accept=".mp3,.wav,.flac,.m4a,.ogg,.webm,.aac,.opus"
                    onChange={(e) => {
                      const f = e.target.files?.[0] ?? null;
                      setUploadFile(f);
                    }}
                    className="visually-hidden"
                  />
                </div>

                <div className="grid grid-cols-2 gap-1.5">
                  <div>
                    <label htmlFor={uploadTitleId} className="visually-hidden">
                      歌曲名称（可选）
                    </label>
                    <input
                      id={uploadTitleId}
                      type="text"
                      value={uploadTitle}
                      onChange={(e) => setUploadTitle(e.target.value)}
                      placeholder="歌名（可选）"
                      className="w-full rounded-lg border border-stone bg-paper/60 px-2 py-1 text-xs text-ink"
                    />
                  </div>
                  <div>
                    <label htmlFor={uploadArtistId} className="visually-hidden">
                      歌手（可选）
                    </label>
                    <input
                      id={uploadArtistId}
                      type="text"
                      value={uploadArtist}
                      onChange={(e) => setUploadArtist(e.target.value)}
                      placeholder="歌手（可选）"
                      className="w-full rounded-lg border border-stone bg-paper/60 px-2 py-1 text-xs text-ink"
                    />
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor={uploadExtractId}
                    className="inline-flex items-center gap-1.5 text-[11px] text-muted cursor-pointer select-none"
                  >
                    <input
                      id={uploadExtractId}
                      type="checkbox"
                      checked={uploadExtractVocals}
                      onChange={(e) => setUploadExtractVocals(e.target.checked)}
                      className="h-3.5 w-3.5 rounded border-stone accent-burgundy"
                    />
                    同时提取人声与简谱
                  </label>
                  <button
                    type="submit"
                    disabled={uploading || !uploadFile}
                    className="rounded-lg bg-burgundy px-3 py-1 text-xs font-medium text-white hover:bg-burgundy-hover disabled:opacity-45 transition-colors"
                  >
                    {uploading ? "上传中…" : "上传分析"}
                  </button>
                </div>
              </form>
            )}

            {/* Tab 3: ChordPro */}
            {ingestTab === "chordpro" && (
              <form onSubmit={handleChordProSubmit} className="mt-2.5 space-y-2">
                <div className="grid grid-cols-3 gap-1.5">
                  <div>
                    <label htmlFor={cpTitleId} className="visually-hidden">
                      曲名（可选）
                    </label>
                    <input
                      id={cpTitleId}
                      type="text"
                      value={cpTitle}
                      onChange={(e) => setCpTitle(e.target.value)}
                      placeholder="歌名(可选)"
                      className="w-full rounded-lg border border-stone bg-paper/60 px-2 py-1 text-xs text-ink"
                    />
                  </div>
                  <div>
                    <label htmlFor={cpArtistId} className="visually-hidden">
                      歌手（可选）
                    </label>
                    <input
                      id={cpArtistId}
                      type="text"
                      value={cpArtist}
                      onChange={(e) => setCpArtist(e.target.value)}
                      placeholder="歌手(可选)"
                      className="w-full rounded-lg border border-stone bg-paper/60 px-2 py-1 text-xs text-ink"
                    />
                  </div>
                  <div>
                    <label htmlFor={cpKeyId} className="visually-hidden">
                      原调（可选）
                    </label>
                    <input
                      id={cpKeyId}
                      type="text"
                      value={cpKey}
                      onChange={(e) => setCpKey(e.target.value)}
                      placeholder="原调 如 G"
                      className="w-full rounded-lg border border-stone bg-paper/60 px-2 py-1 text-xs text-ink"
                    />
                  </div>
                </div>
                <div>
                  <div className="flex items-center justify-between mb-1">
                    <label
                      htmlFor={cpTextId}
                      className="text-[11px] text-muted"
                    >
                      ChordPro 谱面文本
                    </label>
                    <button
                      type="button"
                      onClick={() => setCpText(SAMPLE_CHORDPRO)}
                      className="text-[11px] text-burgundy hover:underline"
                    >
                      填入示例
                    </button>
                  </div>
                  <textarea
                    id={cpTextId}
                    rows={4}
                    value={cpText}
                    onChange={(e) => setCpText(e.target.value)}
                    placeholder="{title: 歌名}&#10;[G]第一句歌词 [D]第二段…"
                    className="w-full rounded-lg border border-stone bg-paper/60 px-2.5 py-1.5 font-mono text-[11px] text-ink"
                  />
                </div>
                <div className="flex justify-end">
                  <button
                    type="submit"
                    disabled={creatingCp || !cpText.trim()}
                    className="rounded-lg bg-burgundy px-3 py-1 text-xs font-medium text-white hover:bg-burgundy-hover disabled:opacity-45 transition-colors"
                  >
                    {creatingCp ? "生成中…" : "立即入库"}
                  </button>
                </div>
              </form>
            )}
          </div>
        )}
      </div>

      {/* Song Library List */}
      <div className="flex items-center justify-between px-4 py-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted">
        <span>曲库 ({songs.length})</span>
        {loadingSongs && <span>刷新中…</span>}
      </div>

      <div className="flex-1 overflow-y-auto px-3 pb-4">
        {songs.length === 0 && !loadingSongs ? (
          <div className="mt-4 rounded-xl border border-dashed border-stone bg-surface/60 p-4 text-center text-xs text-muted">
            曲库暂无曲目。可上方搜索导入音频或粘贴 ChordPro 文本。
          </div>
        ) : (
          <ul className="space-y-1.5">
            {songs.map((song) => {
              const selected =
                song.id === selectedSongId && !isStandaloneStudio;
              const activeJob = activeJobsBySongId[song.id];
              const isConfirming = confirmDeleteId === song.id;
              const isDeleting = deletingId === song.id;

              const statusBadge =
                song.status === "ready"
                  ? {
                      text: "就绪",
                      cls: "bg-patina-tint text-patina border-patina/25",
                    }
                  : song.status === "failed"
                    ? {
                        text: "失败",
                        cls: "bg-burgundy-tint text-burgundy border-burgundy/30",
                      }
                    : {
                        text:
                          song.status === "processing" ? "解析中" : "排队中",
                        cls: "bg-burgundy-tint text-burgundy border-burgundy/25",
                      };

              return (
                <li
                  key={song.id}
                  className={`group rounded-xl border transition-colors ${
                    selected
                      ? "border-burgundy bg-surface shadow-xs"
                      : "border-stone/70 bg-surface/70 hover:border-stone hover:bg-surface"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2 p-2.5">
                    <button
                      type="button"
                      onClick={() => onSelectSong(song.id)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="flex items-center gap-1.5">
                        {song.source_type === "audio" ? (
                          <Disc3
                            className={`h-3.5 w-3.5 shrink-0 ${
                              selected ? "text-burgundy" : "text-muted"
                            }`}
                            aria-hidden="true"
                          />
                        ) : (
                          <FileText
                            className={`h-3.5 w-3.5 shrink-0 ${
                              selected ? "text-burgundy" : "text-muted"
                            }`}
                            aria-hidden="true"
                          />
                        )}
                        <span className="truncate font-serif text-sm font-semibold text-ink">
                          {song.title}
                        </span>
                      </div>

                      <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-muted">
                        {song.artist && (
                          <span className="truncate max-w-[115px]">
                            {song.artist}
                          </span>
                        )}
                        <span className="rounded bg-panel px-1.5 py-0.5 text-[10px] font-mono text-ink/80">
                          {song.source_type === "audio" ? "AUDIO" : "CHORDPRO"}
                        </span>
                        {song.original_key && (
                          <span className="rounded bg-panel px-1.5 py-0.5 text-[10px] font-mono text-ink">
                            {song.original_key}
                          </span>
                        )}
                        <span
                          className={`rounded-full border px-1.5 py-0.5 text-[10px] font-medium ${statusBadge.cls}`}
                        >
                          {statusBadge.text}
                        </span>
                      </div>
                    </button>

                    {!isConfirming ? (
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(song.id)}
                        aria-label={`删除歌曲 ${song.title}`}
                        title="删除歌曲"
                        className="mt-0.5 inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-muted/70 opacity-75 hover:bg-burgundy-tint hover:text-burgundy group-hover:opacity-100 transition-colors"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    ) : (
                      <div className="flex shrink-0 items-center gap-1">
                        <button
                          type="button"
                          disabled={isDeleting}
                          onClick={async () => {
                            setDeletingId(song.id);
                            try {
                              await onDeleteSong(song.id);
                            } finally {
                              setDeletingId(null);
                              setConfirmDeleteId(null);
                            }
                          }}
                          className="rounded bg-burgundy px-1.5 py-0.5 text-[10px] font-medium text-white hover:bg-burgundy-hover disabled:opacity-50"
                        >
                          {isDeleting ? "…" : "确认"}
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteId(null)}
                          className="rounded border border-stone bg-surface px-1.5 py-0.5 text-[10px] text-muted hover:text-ink"
                        >
                          取消
                        </button>
                      </div>
                    )}
                  </div>

                  {activeJob &&
                    (activeJob.status === "queued" ||
                      activeJob.status === "running") && (
                      <div className="border-t border-stone/60 px-2.5 py-1.5 bg-paper/60 rounded-b-xl">
                        <div className="flex items-center justify-between text-[10px] text-burgundy tabular-nums">
                          <span>{formatJobStageLabel(activeJob.stage)}</span>
                          <span>{activeJob.progress}%</span>
                        </div>
                        <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-stone/60">
                          <div
                            className="h-full bg-burgundy transition-all duration-300"
                            style={{ width: `${activeJob.progress}%` }}
                          />
                        </div>
                      </div>
                    )}
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </aside>
  );
}
