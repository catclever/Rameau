import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, Disc3, Loader2, Mic, Music } from "lucide-react";
import {
  deleteSong,
  getJobDetail,
  getSongDetail,
  getSongSheet,
  listJobs,
  listSongs,
  resolveApiError,
  triggerExtractInstrumental,
  triggerExtractVocals,
} from "./api/client";
import type {
  AlignedChordSheetResponse,
  JobResponse,
  SongDetailResponse,
  SongResponse,
} from "./api/types";
import { BottomPlayer } from "./components/BottomPlayer";
import { ChordSheetView } from "./components/ChordSheetView";
import type { VoicingTab } from "./components/ChordVoicingPopover";
import { CurrentChordBar } from "./components/CurrentChordBar";
import {
  IntonationStudio,
  type IntonationSubTab,
} from "./components/IntonationStudio";
import { KeyBusBar, type WorkbenchView } from "./components/KeyBusBar";
import { Sidebar } from "./components/Sidebar";
import { formatJobStageLabel } from "./utils/musicTheory";

export function App() {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [songs, setSongs] = useState<SongResponse[]>([]);
  const [loadingSongs, setLoadingSongs] = useState(true);
  const [selectedSongId, setSelectedSongId] = useState<string | null>(null);
  const [standaloneStudio, setStandaloneStudio] = useState(false);

  const [songDetail, setSongDetail] = useState<SongDetailResponse | null>(null);
  const [sheet, setSheet] = useState<AlignedChordSheetResponse | null>(null);
  const [loadingSheet, setLoadingSheet] = useState(false);
  const [sheetError, setSheetError] = useState<string | null>(null);
  const [sheetRefreshNonce, setSheetRefreshNonce] = useState(0);

  const [activeView, setActiveView] = useState<WorkbenchView>("sheet");
  const [intonationSubTab, setIntonationSubTab] =
    useState<IntonationSubTab>("intonation");
  const [intonationSubTabNonce, setIntonationSubTabNonce] = useState(0);
  const [semitoneShift, setSemitoneShift] = useState(0);
  const [capo, setCapo] = useState(0);
  const [preferredInstrument, setPreferredInstrument] =
    useState<VoicingTab>("guitar");

  // Audio playback state
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [seekTrigger, setSeekTrigger] = useState<{
    sec: number;
    nonce: number;
  } | null>(null);
  const seekNonceRef = useRef(0);
  const [pauseMainNonce, setPauseMainNonce] = useState(0);
  const [stopPreviewNonce, setStopPreviewNonce] = useState(0);

  // Active background jobs tracked by song_id
  const [activeJobsBySongId, setActiveJobsBySongId] = useState<
    Record<string, JobResponse>
  >({});
  const [extractingSongId, setExtractingSongId] = useState<string | null>(null);
  const [extractingInstSongId, setExtractingInstSongId] = useState<
    string | null
  >(null);

  // Screen-reader live announcement
  const [announcement, setAnnouncement] = useState("");
  const announce = useCallback((msg: string) => {
    setAnnouncement("");
    window.setTimeout(() => setAnnouncement(msg), 20);
  }, []);

  const refreshSongsAndJobs = useCallback(async () => {
    try {
      const [songList, queuedJobs, runningJobs] = await Promise.all([
        listSongs(100, 0),
        listJobs({ status: "queued", limit: 50 }),
        listJobs({ status: "running", limit: 50 }),
      ]);
      setSongs(songList);

      const jobMap: Record<string, JobResponse> = {};
      for (const job of [...queuedJobs, ...runningJobs]) {
        if (job.song_id) {
          jobMap[job.song_id] = job;
        }
      }
      setActiveJobsBySongId(jobMap);
      return { songList, jobMap };
    } catch {
      return null;
    } finally {
      setLoadingSongs(false);
    }
  }, []);

  // Initial load
  useEffect(() => {
    void refreshSongsAndJobs().then((res) => {
      if (res && res.songList.length > 0) {
        const firstReady =
          res.songList.find((s) => s.status === "ready") ?? res.songList[0];
        setSelectedSongId((prev) => prev ?? firstReady.id);
      }
    });
  }, [refreshSongsAndJobs]);

  // Poll active jobs or pending/processing songs
  const hasActiveWork = useMemo(() => {
    if (Object.keys(activeJobsBySongId).length > 0) return true;
    return songs.some(
      (s) => s.status === "pending" || s.status === "processing",
    );
  }, [activeJobsBySongId, songs]);

  useEffect(() => {
    if (!hasActiveWork) return;
    const timer = window.setInterval(async () => {
      const prevSelectedJob = selectedSongId
        ? activeJobsBySongId[selectedSongId]
        : undefined;

      // Also check direct job detail for selectedSongId in case it just finished
      let finishedSelectedJob: JobResponse | null = null;
      if (prevSelectedJob) {
        try {
          const latest = await getJobDetail(prevSelectedJob.id);
          if (latest.status === "completed" || latest.status === "failed") {
            finishedSelectedJob = latest;
          }
        } catch {
          // ignore
        }
      }

      const res = await refreshSongsAndJobs();
      if (!res || !selectedSongId) return;

      const updatedSong = res.songList.find((s) => s.id === selectedSongId);
      const songBecameReady =
        updatedSong?.status === "ready" && songDetail?.status !== "ready";

      if (finishedSelectedJob || songBecameReady) {
        try {
          const detail = await getSongDetail(selectedSongId);
          setSongDetail(detail);
          setSheetRefreshNonce((n) => n + 1);
          if (finishedSelectedJob?.status === "completed") {
            announce(
              finishedSelectedJob.job_type === "extract_vocals_and_melody"
                ? "人声分离与双轨简谱提取已完成"
                : finishedSelectedJob.job_type === "extract_instrumental_melody"
                  ? "伴奏主旋律简谱提取已完成"
                  : `《${detail.title}》分析完成`,
            );
          } else if (
            finishedSelectedJob?.status === "failed" &&
            detail.status === "ready"
          ) {
            announce(
              `后台提取失败: ${finishedSelectedJob.error || "请检查模型或音频"}`,
            );
          }
        } catch {
          // ignore
        }
      }
    }, 1800);

    return () => window.clearInterval(timer);
  }, [
    hasActiveWork,
    activeJobsBySongId,
    selectedSongId,
    songDetail?.status,
    refreshSongsAndJobs,
    announce,
  ]);

  // Fetch song detail when selectedSongId changes
  useEffect(() => {
    if (!selectedSongId || standaloneStudio) {
      if (!selectedSongId) {
        setSongDetail(null);
        setSheet(null);
      }
      return;
    }

    let cancelled = false;
    setSheetError(null);
    setSheet(null);
    setSemitoneShift(0);
    setCapo(0);
    setCurrentTime(0);
    setIsPlaying(false);

    getSongDetail(selectedSongId)
      .then((detail) => {
        if (!cancelled) {
          setSongDetail(detail);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setSheetError(resolveApiError(err));
        }
      });

    return () => {
      cancelled = true;
    };
  }, [selectedSongId, standaloneStudio]);

  // Fetch aligned sheet whenever song is ready or transposition/capo changes
  useEffect(() => {
    if (standaloneStudio || !songDetail || songDetail.status !== "ready") {
      return;
    }

    let cancelled = false;
    setLoadingSheet(true);
    setSheetError(null);

    getSongSheet(songDetail.id, {
      semitone_shift: semitoneShift,
      capo,
    })
      .then((res) => {
        if (!cancelled) {
          setSheet(res);
          setLoadingSheet(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setSheetError(resolveApiError(err));
          setLoadingSheet(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [
    standaloneStudio,
    songDetail,
    semitoneShift,
    capo,
    sheetRefreshNonce,
  ]);

  const handleSelectSong = useCallback((songId: string) => {
    setStandaloneStudio(false);
    setActiveView("sheet");
    setSelectedSongId(songId);
  }, []);

  const handleSongCreated = useCallback(
    (song: SongResponse, job?: JobResponse) => {
      setSongs((prev) => [song, ...prev.filter((s) => s.id !== song.id)]);
      if (job) {
        setActiveJobsBySongId((prev) => ({ ...prev, [song.id]: job }));
      }
      setStandaloneStudio(false);
      setActiveView("sheet");
      setSelectedSongId(song.id);
    },
    [],
  );

  const handleDeleteSong = useCallback(
    async (songId: string) => {
      await deleteSong(songId);
      setSongs((prev) => {
        const next = prev.filter((s) => s.id !== songId);
        if (selectedSongId === songId) {
          const fallback = next[0]?.id ?? null;
          setSelectedSongId(fallback);
          if (!fallback) {
            setSongDetail(null);
            setSheet(null);
          }
        }
        return next;
      });
      announce("已从曲库删除歌曲");
    },
    [selectedSongId, announce],
  );

  const handleTriggerExtractVocals = useCallback(async () => {
    if (!songDetail) return;
    setExtractingSongId(songDetail.id);
    try {
      const job = await triggerExtractVocals(songDetail.id);
      setActiveJobsBySongId((prev) => ({ ...prev, [songDetail.id]: job }));
      announce("已提交人声分离与简谱提取任务");
    } catch (err) {
      setSheetError(resolveApiError(err));
    } finally {
      setExtractingSongId(null);
    }
  }, [songDetail, announce]);

  const handleTriggerExtractInstrumental = useCallback(async () => {
    if (!songDetail) return;
    setExtractingInstSongId(songDetail.id);
    try {
      const job = await triggerExtractInstrumental(songDetail.id);
      setActiveJobsBySongId((prev) => ({ ...prev, [songDetail.id]: job }));
      announce("已提交伴奏主旋律简谱提取任务");
    } catch (err) {
      setSheetError(resolveApiError(err));
    } finally {
      setExtractingInstSongId(null);
    }
  }, [songDetail, announce]);

  const handleLyricsUpdated = useCallback(async () => {
    if (!songDetail) return;
    const detail = await getSongDetail(songDetail.id);
    setSongDetail(detail);
    setSheetRefreshNonce((n) => n + 1);
  }, [songDetail]);

  const handlePlayStateChange = useCallback((playing: boolean) => {
    setIsPlaying(playing);
    if (playing) setStopPreviewNonce((n) => n + 1);
  }, []);

  const handleSeek = useCallback((sec: number) => {
    seekNonceRef.current += 1;
    setSeekTrigger({ sec, nonce: seekNonceRef.current });
  }, []);

  const currentSongJob = songDetail
    ? activeJobsBySongId[songDetail.id] ??
      songDetail.jobs.find(
        (j) => j.status === "queued" || j.status === "running",
      ) ??
      null
    : null;

  const isAudioReady =
    !standaloneStudio &&
    songDetail?.source_type === "audio" &&
    songDetail.status === "ready";

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-paper text-ink">
      <a
        href="#main-workbench"
        className="visually-hidden focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-lg focus:bg-burgundy focus:px-3 focus:py-2 focus:text-xs focus:font-medium focus:text-white"
      >
        跳转到主工作区
      </a>

      <Sidebar
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        songs={songs}
        selectedSongId={selectedSongId}
        activeJobsBySongId={activeJobsBySongId}
        loadingSongs={loadingSongs}
        onSelectSong={handleSelectSong}
        onDeleteSong={handleDeleteSong}
        onSongCreated={handleSongCreated}
        onOpenStandaloneStudio={() => setStandaloneStudio(true)}
        isStandaloneStudio={standaloneStudio}
        onAnnounce={announce}
        onPreviewStart={() => setPauseMainNonce((n) => n + 1)}
        stopPreviewNonce={stopPreviewNonce}
      />

      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        {!standaloneStudio && songDetail && (
          <KeyBusBar
            songDetail={songDetail}
            sheet={sheet}
            activeView={activeView}
            onChangeView={(view) => {
              if (view === "intonation") {
                setIntonationSubTab("intonation");
                setIntonationSubTabNonce((n) => n + 1);
              }
              setActiveView(view);
            }}
            semitoneShift={semitoneShift}
            onChangeSemitoneShift={setSemitoneShift}
            capo={capo}
            onChangeCapo={setCapo}
            onOpenVocalAlign={() => {
              setIntonationSubTab("align");
              setIntonationSubTabNonce((n) => n + 1);
              setActiveView("intonation");
            }}
            extractJob={currentSongJob}
            extracting={extractingSongId === songDetail.id}
            onTriggerExtractVocals={handleTriggerExtractVocals}
          />
        )}

        <main
          id="main-workbench"
          tabIndex={-1}
          className="flex-1 overflow-y-auto focus:outline-none"
        >
          {standaloneStudio ? (
            <IntonationStudio
              songDetail={null}
              activeKey={null}
              semitoneShift={0}
              onApplySemitoneShift={() => {}}
              initialSubTab="intonation"
            />
          ) : !songDetail ? (
            <div className="mx-auto flex max-w-2xl flex-col items-center justify-center px-6 py-20 text-center">
              <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-burgundy-tint text-burgundy border border-burgundy/20">
                <Music className="h-7 w-7" aria-hidden="true" />
              </div>
              <h1 className="font-serif text-2xl font-bold text-ink">
                Rameau 智谱弹唱工作台
              </h1>
              <p className="mt-2 max-w-md text-sm leading-relaxed text-muted">
                从左侧搜索导入音乐、上传本地音频或粘贴 ChordPro 文本，即可自动扒谱和弦、实时移调、计算变调夹并查看吉他/乌克丽丽/钢琴指法。
              </p>
              <button
                type="button"
                onClick={() => setStandaloneStudio(true)}
                className="mt-6 inline-flex items-center gap-2 rounded-xl border border-patina/35 bg-patina-tint px-4 py-2 text-xs font-semibold text-patina hover:bg-patina hover:text-white transition-colors"
              >
                <Mic className="h-4 w-4" aria-hidden="true" />
                直接进入独立清唱音准测评
              </button>
            </div>
          ) : songDetail.status === "pending" ||
            songDetail.status === "processing" ? (
            <div className="mx-auto max-w-xl px-6 py-16">
              <div className="rounded-2xl border border-stone bg-surface p-7 text-center shadow-xs space-y-4">
                <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-burgundy-tint text-burgundy">
                  <Loader2
                    className="h-6 w-6 animate-spin"
                    aria-hidden="true"
                  />
                </div>
                <div>
                  <h2 className="font-serif text-lg font-bold text-ink">
                    正在后台扒谱《{songDetail.title}》
                  </h2>
                  <p className="mt-1 text-xs text-muted">
                    {currentSongJob
                      ? formatJobStageLabel(currentSongJob.stage)
                      : "等待 Worker 领取分析任务…"}
                  </p>
                </div>
                {currentSongJob && (
                  <div className="mx-auto max-w-xs space-y-1.5">
                    <div className="h-2 w-full overflow-hidden rounded-full bg-panel">
                      <div
                        className="h-full bg-burgundy transition-all duration-300"
                        style={{ width: `${currentSongJob.progress}%` }}
                      />
                    </div>
                    <div className="font-mono text-xs text-burgundy tabular-nums">
                      {currentSongJob.progress}%
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : songDetail.status === "failed" ? (
            <div className="mx-auto max-w-xl px-6 py-16">
              <div
                role="alert"
                className="rounded-2xl border border-burgundy/35 bg-burgundy-tint p-6 space-y-2"
              >
                <div className="flex items-center gap-2 font-serif text-base font-bold text-burgundy">
                  <AlertCircle className="h-5 w-5" aria-hidden="true" />
                  《{songDetail.title}》分析失败
                </div>
                <p className="text-xs text-ink/85">
                  {songDetail.jobs[0]?.error ||
                    "后台解析任务异常终止，请检查音源或删除后重试。"}
                </p>
              </div>
            </div>
          ) : activeView === "intonation" ? (
            <IntonationStudio
              songDetail={songDetail}
              activeKey={sheet?.target_key ?? songDetail.original_key}
              semitoneShift={semitoneShift}
              onApplySemitoneShift={setSemitoneShift}
              onBackToSheet={() => setActiveView("sheet")}
              initialSubTab={intonationSubTab}
              subTabTriggerNonce={intonationSubTabNonce}
            />
          ) : (
            <ChordSheetView
              songId={songDetail.id}
              sheet={sheet}
              loading={loadingSheet}
              error={sheetError}
              currentTime={currentTime}
              isPlaying={isPlaying}
              isAudioSong={songDetail.source_type === "audio"}
              semitoneShift={semitoneShift}
              capo={capo}
              preferredInstrument={preferredInstrument}
              onPreferredInstrumentChange={setPreferredInstrument}
              onSeek={handleSeek}
              onLyricsUpdated={handleLyricsUpdated}
              onAnnounce={announce}
              extractJob={currentSongJob}
              extracting={extractingSongId === songDetail.id}
              onTriggerExtractVocals={handleTriggerExtractVocals}
              extractingInstrumental={extractingInstSongId === songDetail.id}
              onTriggerExtractInstrumental={handleTriggerExtractInstrumental}
            />
          )}
        </main>

        {/* Bottom Current Chord Mini Bar + Audio Player */}
        {!standaloneStudio &&
          songDetail?.status === "ready" &&
          activeView === "sheet" && (
            <CurrentChordBar
              sheet={sheet}
              currentTime={currentTime}
              isAudioSong={songDetail.source_type === "audio"}
              instrument={preferredInstrument}
              onInstrumentChange={setPreferredInstrument}
            />
          )}

        {isAudioReady && songDetail && (
          <BottomPlayer
            songDetail={songDetail}
            currentTime={currentTime}
            isPlaying={isPlaying}
            seekTrigger={seekTrigger}
            pauseNonce={pauseMainNonce}
            onTimeUpdate={setCurrentTime}
            onPlayStateChange={handlePlayStateChange}
            onAnnounce={announce}
          />
        )}

        {!isAudioReady && !standaloneStudio && songDetail?.status === "ready" && (
          <footer className="border-t border-stone bg-panel/60 px-4 py-1.5 text-center text-[11px] text-muted">
            <span className="inline-flex items-center gap-1">
              <Disc3 className="h-3 w-3" aria-hidden="true" />
              纯 ChordPro 文本谱面模式 · 悬停或点击和弦即可查看指法并试听
            </span>
          </footer>
        )}
      </div>

      <div aria-live="polite" className="visually-hidden">
        {announcement}
      </div>
    </div>
  );
}

export default App;
