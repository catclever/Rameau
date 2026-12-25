import type {
  AlignedChordSheetResponse,
  AssetResponse,
  AudioJobCreateRequest,
  ChordProCreateRequest,
  ChordVoicingResponse,
  HealthResponse,
  IntonationReportResponse,
  JianpuDetailLevel,
  JobCreateResponse,
  JobResponse,
  JobStatus,
  PitchBackend,
  RequantizeResponse,
  SearchSource,
  SheetFormat,
  SongChordsResponse,
  SongDeleteResponse,
  SongDetailResponse,
  SongResponse,
  StemName,
  TrackCandidateResponse,
  TrackSearchResponse,
  VocalAlignmentResponse,
  VoicingInstrument,
} from "./types";

const API_BASE = "/api/v1";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

export function resolveApiError(err: unknown): string {
  if (err instanceof ApiError) {
    return err.detail;
  }
  if (err instanceof Error) {
    return err.message;
  }
  return "请求失败，请检查后端服务状态。";
}

async function requestJson<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const data = (await response.json()) as { detail?: unknown };
      if (typeof data?.detail === "string" && data.detail.trim()) {
        detail = data.detail;
      } else if (data?.detail !== undefined) {
        detail = JSON.stringify(data.detail);
      }
    } catch {
      const text = await response.text().catch(() => "");
      if (text.trim()) {
        detail = text.trim();
      }
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

async function requestText(path: string, init?: RequestInit): Promise<string> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const data = (await response.json()) as { detail?: unknown };
      if (typeof data?.detail === "string" && data.detail.trim()) {
        detail = data.detail;
      }
    } catch {
      const text = await response.text().catch(() => "");
      if (text.trim()) {
        detail = text.trim();
      }
    }
    throw new ApiError(response.status, detail);
  }
  return await response.text();
}

export async function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export async function listSongs(limit = 100, offset = 0): Promise<SongResponse[]> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  return requestJson<SongResponse[]>(`/songs?${params.toString()}`);
}

export async function getSongDetail(songId: string): Promise<SongDetailResponse> {
  return requestJson<SongDetailResponse>(`/songs/${encodeURIComponent(songId)}`);
}

export async function createSongFromAudio(
  payload: AudioJobCreateRequest,
): Promise<JobCreateResponse> {
  return requestJson<JobCreateResponse>("/songs/from-audio", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function uploadAudioSong(params: {
  file: File;
  title?: string;
  artist?: string;
  extract_vocals?: boolean;
  lrc_text?: string;
}): Promise<JobCreateResponse> {
  const form = new FormData();
  form.append("file", params.file);
  if (params.title && params.title.trim()) {
    form.append("title", params.title.trim());
  }
  if (params.artist && params.artist.trim()) {
    form.append("artist", params.artist.trim());
  }
  form.append("extract_vocals", params.extract_vocals ? "true" : "false");
  if (params.lrc_text && params.lrc_text.trim()) {
    form.append("lrc_text", params.lrc_text);
  }
  return requestJson<JobCreateResponse>("/songs/upload", {
    method: "POST",
    body: form,
  });
}

export async function createSongFromChordPro(
  payload: ChordProCreateRequest,
): Promise<SongResponse> {
  return requestJson<SongResponse>("/songs/from-chordpro", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function deleteSong(songId: string): Promise<SongDeleteResponse> {
  return requestJson<SongDeleteResponse>(`/songs/${encodeURIComponent(songId)}`, {
    method: "DELETE",
  });
}

export async function getSongSheet(
  songId: string,
  options?: {
    semitone_shift?: number;
    capo?: number;
    line_start_snap_sec?: number;
    lyric_offset_sec?: number;
  },
): Promise<AlignedChordSheetResponse> {
  const params = new URLSearchParams({
    semitone_shift: String(options?.semitone_shift ?? 0),
    capo: String(options?.capo ?? 0),
    format: "json",
  });
  if (options?.line_start_snap_sec !== undefined) {
    params.set("line_start_snap_sec", String(options.line_start_snap_sec));
  }
  if (options?.lyric_offset_sec !== undefined) {
    params.set("lyric_offset_sec", String(options.lyric_offset_sec));
  }
  return requestJson<AlignedChordSheetResponse>(
    `/songs/${encodeURIComponent(songId)}/sheet?${params.toString()}`,
  );
}

export async function exportSongSheetText(
  songId: string,
  format: Exclude<SheetFormat, "json">,
  options?: {
    semitone_shift?: number;
    capo?: number;
  },
): Promise<string> {
  const params = new URLSearchParams({
    semitone_shift: String(options?.semitone_shift ?? 0),
    capo: String(options?.capo ?? 0),
    format,
  });
  return requestText(
    `/songs/${encodeURIComponent(songId)}/sheet?${params.toString()}`,
  );
}

export async function getSongChords(
  songId: string,
  semitoneShift = 0,
): Promise<SongChordsResponse> {
  const params = new URLSearchParams({
    semitone_shift: String(semitoneShift),
  });
  return requestJson<SongChordsResponse>(
    `/songs/${encodeURIComponent(songId)}/chords?${params.toString()}`,
  );
}

export async function triggerExtractVocals(songId: string): Promise<JobResponse> {
  return requestJson<JobResponse>(
    `/songs/${encodeURIComponent(songId)}/extract-vocals`,
    { method: "POST" },
  );
}

export async function triggerExtractInstrumental(songId: string): Promise<JobResponse> {
  return requestJson<JobResponse>(
    `/songs/${encodeURIComponent(songId)}/extract-instrumental`,
    { method: "POST" },
  );
}

export async function requantizeSong(
  songId: string,
  detailLevel: JianpuDetailLevel,
): Promise<RequantizeResponse> {
  return requestJson<RequantizeResponse>(
    `/songs/${encodeURIComponent(songId)}/requantize`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ detail_level: detailLevel }),
    },
  );
}

export async function updateSongLyrics(
  songId: string,
  lrcText: string,
): Promise<AssetResponse> {
  return requestJson<AssetResponse>(
    `/songs/${encodeURIComponent(songId)}/lyrics`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lrc_text: lrcText }),
    },
  );
}

export async function updateSongLyricsOffset(
  songId: string,
  lyricOffsetSec: number,
  manual = true,
): Promise<AssetResponse> {
  return requestJson<AssetResponse>(
    `/songs/${encodeURIComponent(songId)}/lyrics-offset`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        lyric_offset_sec: lyricOffsetSec,
        manual,
      }),
    },
  );
}

export function getSongAudioUrl(songId: string): string {
  return `${API_BASE}/songs/${encodeURIComponent(songId)}/audio`;
}

export function getSongStemUrl(songId: string, stem: StemName): string {
  return `${API_BASE}/songs/${encodeURIComponent(songId)}/stems/${encodeURIComponent(stem)}`;
}

export async function searchSongs(
  query: string,
  source: SearchSource = "qq",
  limit = 8,
): Promise<TrackSearchResponse> {
  const params = new URLSearchParams({
    q: query,
    source,
    limit: String(limit),
  });
  return requestJson<TrackSearchResponse>(`/search/songs?${params.toString()}`);
}

export function getMusicPreviewUrl(
  candidate: TrackCandidateResponse,
  quality = "128k",
): string | null {
  if (candidate.source === "youtube") {
    if (!candidate.url) return null;
    const params = new URLSearchParams({
      source: "youtube",
      url: candidate.url,
    });
    return `${API_BASE}/music/preview?${params.toString()}`;
  }
  const lx = candidate.lx_source ?? (candidate.source === "qq" ? "tx" : "wy");
  const params = new URLSearchParams({
    source: lx,
    song_id: candidate.track_id,
    quality,
  });
  return `${API_BASE}/music/preview?${params.toString()}`;
}

export async function listJobs(options?: {
  status?: JobStatus;
  song_id?: string;
  limit?: number;
}): Promise<JobResponse[]> {
  const params = new URLSearchParams();
  if (options?.status) params.set("status", options.status);
  if (options?.song_id) params.set("song_id", options.song_id);
  if (options?.limit) params.set("limit", String(options.limit));
  const qs = params.toString();
  return requestJson<JobResponse[]>(`/jobs${qs ? `?${qs}` : ""}`);
}

export async function getJobDetail(jobId: string): Promise<JobResponse> {
  return requestJson<JobResponse>(`/jobs/${encodeURIComponent(jobId)}`);
}

// Client-side LRU cache (bounded to 300 entries) + in-flight request deduplication
const VOICING_CACHE_MAX = 300;
const voicingCache = new Map<string, ChordVoicingResponse>();
const voicingInflight = new Map<string, Promise<ChordVoicingResponse>>();

export async function getChordVoicing(
  chord: string,
  instrument: VoicingInstrument = "all",
  includeSvg = true,
): Promise<ChordVoicingResponse> {
  const cacheKey = `${chord.trim()}|${instrument}|${includeSvg ? "1" : "0"}`;
  const cached = voicingCache.get(cacheKey);
  if (cached) {
    // Refresh LRU order
    voicingCache.delete(cacheKey);
    voicingCache.set(cacheKey, cached);
    return cached;
  }

  const pending = voicingInflight.get(cacheKey);
  if (pending) {
    return pending;
  }

  const params = new URLSearchParams({
    chord: chord.trim(),
    instrument,
    include_svg: includeSvg ? "true" : "false",
  });

  const promise = requestJson<ChordVoicingResponse>(
    `/chords/voicing?${params.toString()}`,
  )
    .then((data) => {
      if (voicingCache.size >= VOICING_CACHE_MAX) {
        const oldestKey = voicingCache.keys().next().value;
        if (oldestKey !== undefined) {
          voicingCache.delete(oldestKey);
        }
      }
      voicingCache.set(cacheKey, data);
      return data;
    })
    .finally(() => {
      voicingInflight.delete(cacheKey);
    });

  voicingInflight.set(cacheKey, promise);
  return promise;
}

function resolveUploadFilename(file: File | Blob, fallback: string): string {
  if (file instanceof File && file.name.trim()) {
    return file.name.trim();
  }
  return fallback;
}

export async function alignVocalStandalone(params: {
  vocal_file: File | Blob;
  reference_file?: File | Blob;
  original_key?: string;
  pitch_backend?: PitchBackend;
}): Promise<VocalAlignmentResponse> {
  const form = new FormData();
  form.append(
    "vocal_file",
    params.vocal_file,
    resolveUploadFilename(params.vocal_file, "user_vocal.wav"),
  );
  if (params.reference_file) {
    form.append(
      "reference_file",
      params.reference_file,
      resolveUploadFilename(params.reference_file, "reference_audio.wav"),
    );
  }
  if (params.original_key) {
    form.append("original_key", params.original_key);
  }
  form.append("pitch_backend", params.pitch_backend ?? "auto");
  return requestJson<VocalAlignmentResponse>("/align/vocal", {
    method: "POST",
    body: form,
  });
}

export async function alignSongVocal(
  songId: string,
  params: {
    vocal_file: File | Blob;
    original_key?: string;
    use_song_audio?: boolean;
    pitch_backend?: PitchBackend;
  },
): Promise<VocalAlignmentResponse> {
  const form = new FormData();
  form.append(
    "vocal_file",
    params.vocal_file,
    resolveUploadFilename(params.vocal_file, "user_vocal.wav"),
  );
  if (params.original_key) {
    form.append("original_key", params.original_key);
  }
  form.append("use_song_audio", params.use_song_audio === false ? "false" : "true");
  form.append("pitch_backend", params.pitch_backend ?? "auto");
  return requestJson<VocalAlignmentResponse>(
    `/songs/${encodeURIComponent(songId)}/align-vocal`,
    {
      method: "POST",
      body: form,
    },
  );
}

export async function analyzeIntonationStandalone(params: {
  vocal_file: File | Blob;
  reference_file?: File | Blob;
  key?: string;
  original_key?: string;
  compensate_tuning?: boolean;
  include_contour?: boolean;
  pitch_backend?: PitchBackend;
}): Promise<IntonationReportResponse> {
  const form = new FormData();
  form.append(
    "vocal_file",
    params.vocal_file,
    resolveUploadFilename(params.vocal_file, "user_vocal.wav"),
  );
  if (params.reference_file) {
    form.append(
      "reference_file",
      params.reference_file,
      resolveUploadFilename(params.reference_file, "reference_audio.wav"),
    );
  }
  if (params.key) form.append("key", params.key);
  if (params.original_key) form.append("original_key", params.original_key);
  if (params.compensate_tuning !== undefined) {
    form.append("compensate_tuning", params.compensate_tuning ? "true" : "false");
  }
  form.append("include_contour", params.include_contour === false ? "false" : "true");
  form.append("pitch_backend", params.pitch_backend ?? "auto");
  return requestJson<IntonationReportResponse>("/analyze/intonation", {
    method: "POST",
    body: form,
  });
}

export async function analyzeSongIntonation(
  songId: string,
  params: {
    vocal_file: File | Blob;
    key?: string;
    original_key?: string;
    compensate_tuning?: boolean;
    include_contour?: boolean;
    use_song_audio?: boolean;
    pitch_backend?: PitchBackend;
  },
): Promise<IntonationReportResponse> {
  const form = new FormData();
  form.append(
    "vocal_file",
    params.vocal_file,
    resolveUploadFilename(params.vocal_file, "user_vocal.wav"),
  );
  if (params.key) form.append("key", params.key);
  if (params.original_key) form.append("original_key", params.original_key);
  if (params.compensate_tuning !== undefined) {
    form.append("compensate_tuning", params.compensate_tuning ? "true" : "false");
  }
  form.append("include_contour", params.include_contour === false ? "false" : "true");
  form.append("use_song_audio", params.use_song_audio === false ? "false" : "true");
  form.append("pitch_backend", params.pitch_backend ?? "auto");
  return requestJson<IntonationReportResponse>(
    `/songs/${encodeURIComponent(songId)}/analyze-intonation`,
    {
      method: "POST",
      body: form,
    },
  );
}
