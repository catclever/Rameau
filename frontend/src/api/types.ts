export type SongSourceType = "audio" | "chordpro";
export type JobStatus = "queued" | "running" | "completed" | "failed";
export type SearchSource = "qq" | "netease" | "youtube" | "all";
export type LxSource = "tx" | "wy" | "kw" | "kg" | "mg";
export type StemName = "mix" | "vocals" | "instrumental";
export type SheetFormat = "json" | "chordpro" | "text" | "html";
export type VoicingInstrument = "guitar" | "ukulele" | "piano" | "all";
export type PitchBackend = "auto" | "crepe_onnx" | "pyin";
export type JianpuDetailLevel = "clean" | "detailed";
export type VocalAlignmentMode = "dtw" | "chroma_fallback";
export type IntonationMode = "reference_dtw" | "key_scale";
export type NoteIntonationStatus =
  | "in_tune"
  | "slightly_sharp"
  | "slightly_flat"
  | "sharp"
  | "flat"
  | "wrong_note";
export type PitchTendency = "balanced" | "tends_sharp" | "tends_flat";

export interface HealthResponse {
  status: "ok" | "degraded";
  version: string;
  db_ok: boolean;
  queued_jobs: number;
}

export interface ChordProCreateRequest {
  title?: string | null;
  artist?: string | null;
  original_key?: string | null;
  chordpro_text: string;
}

export interface AudioJobCreateRequest {
  title: string;
  artist?: string | null;
  source_ref: string;
  job_type?: string;
  extract_vocals?: boolean;
  lrc_text?: string | null;
}

export interface LyricsUpdateRequest {
  lrc_text: string;
}

export interface SongDeleteResponse {
  deleted: string;
}

export interface AssetResponse {
  id: string;
  song_id: string;
  asset_type: string;
  rel_path: string;
  semitone_shift: number;
  meta: Record<string, unknown>;
  created_at: string;
}

export interface JobResponse {
  id: string;
  song_id: string | null;
  job_type: string;
  payload: Record<string, unknown>;
  status: JobStatus;
  stage: string;
  progress: number;
  attempts: number;
  max_attempts: number;
  worker_id: string | null;
  locked_at: string | null;
  error: string | null;
  result: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface SongResponse {
  id: string;
  title: string;
  artist: string | null;
  source_type: SongSourceType;
  source_ref: string | null;
  original_key: string | null;
  chordpro_text: string | null;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface SongDetailResponse extends SongResponse {
  assets: AssetResponse[];
  jobs: JobResponse[];
}

export interface JobCreateResponse {
  song: SongResponse;
  job: JobResponse;
}

export interface KeySignatureResponse {
  count: number;
  type: "sharp" | "flat" | "none";
  accidentals: string[];
}

export interface VocalRangeResponse {
  min_midi: number;
  max_midi: number;
  median_midi: number;
  min_note: string;
  max_note: string;
  median_note: string;
  voiced_duration_sec: number;
}

export interface CandidateKeyResponse {
  key: string;
  confidence: number;
  suggested_shift: number | null;
}

export interface MatchedSegmentResponse {
  start_sec: number;
  end_sec: number;
  distance: number;
}

export interface VocalAlignmentResponse {
  mode: VocalAlignmentMode;
  semitone_shift: number | null;
  raw_semitone_diff: number | null;
  octave_offset: number;
  original_key: string | null;
  target_key: string | null;
  key_signature: KeySignatureResponse | null;
  confidence: number;
  vocal_range: VocalRangeResponse;
  matched_segment: MatchedSegmentResponse | null;
  candidate_keys: CandidateKeyResponse[];
  pitch_engine: string | null;
}

export interface NoteIntonationResponse {
  start_sec: number;
  end_sec: number;
  sung_midi: number;
  sung_note: string;
  expected_midi: number;
  expected_note: string;
  jianpu_degree: string;
  cents_error: number;
  raw_cents_error: number;
  stability_cents: number;
  in_scale: boolean;
  status: NoteIntonationStatus;
}

export interface IntonationHighlightResponse {
  start_sec: number;
  end_sec: number;
  sung_note: string;
  expected_note: string;
  jianpu_degree: string;
  cents_error: number;
  status: NoteIntonationStatus;
  message: string;
}

export interface ContourPointResponse {
  time_sec: number;
  sung_midi: number;
  expected_midi: number | null;
  cents_error: number | null;
}

export interface IntonationReportResponse {
  mode: IntonationMode;
  key: string;
  jianpu_key_header: string;
  overall_score: number;
  in_tune_ratio: number;
  scale_adherence_ratio: number;
  mean_abs_cents_error: number;
  median_stability_cents: number;
  tuning_offset_cents: number;
  tuning_compensated: boolean;
  pitch_tendency: PitchTendency;
  vocal_range: VocalRangeResponse;
  semitone_shift: number | null;
  octave_offset: number;
  matched_segment: MatchedSegmentResponse | null;
  note_count: number;
  notes: NoteIntonationResponse[];
  highlights: IntonationHighlightResponse[];
  summary: string;
  contour_points: ContourPointResponse[];
  pitch_engine: string | null;
}

export interface ChordSegmentResponse {
  start_sec: number;
  end_sec: number;
  chord: string;
  original_chord: string;
  confidence: number | null;
}

export interface SongChordsResponse {
  song_id: string;
  title: string;
  original_key: string | null;
  target_key: string | null;
  semitone_shift: number;
  key_signature: KeySignatureResponse | null;
  duration_sec: number | null;
  engine: string | null;
  chords: ChordSegmentResponse[];
}

export interface CapoRecommendationResponse {
  capo: number;
  play_key: string | null;
  open_chord_ratio: number;
  barre_count: number;
  score: number;
}

export interface InlineChordResponse {
  char_index: number;
  chord: string;
  original_chord: string;
  timestamp_sec: number;
  texture?: string | null;
  texture_label?: string | null;
  texture_detail?: string | null;
}

export interface JianpuNoteResponse {
  start_sec: number;
  end_sec: number;
  midi: number;
  degree: string;
  octave_shift: number;
  beats: number;
  text_token: string;
  source?: "vocal" | "instrumental" | "fill" | "bass" | null;
  cents_offset?: number | null;
  style_tag?: "scoop" | "passing" | "flat_onset" | "sharp_onset" | null;
  target_degree?: string | null;
  hint?: string | null;
}

export interface BarlineResponse {
  time_sec: number;
  bar_number: number;
}

export interface RequantizeResponse {
  song_id: string;
  detail_level: JianpuDetailLevel;
  note_count: number;
  tempo_bpm: number;
  beat_offset_sec: number;
  time_signature: string;
}

export interface SheetLineResponse {
  kind: "lyric" | "instrumental";
  label: string | null;
  start_sec: number;
  end_sec: number;
  text: string;
  chords: InlineChordResponse[];
  jianpu_text: string | null;
  jianpu_notes?: JianpuNoteResponse[];
  instrumental_jianpu_text?: string | null;
  instrumental_jianpu_notes?: JianpuNoteResponse[];
  lead_jianpu_notes?: JianpuNoteResponse[];
  fill_jianpu_notes?: JianpuNoteResponse[];
  bass_jianpu_notes?: JianpuNoteResponse[];
  barlines?: BarlineResponse[];
}

export interface AlignedChordSheetResponse {
  title: string;
  artist: string | null;
  original_key: string | null;
  target_key: string | null;
  semitone_shift: number;
  capo: number;
  play_key: string | null;
  key_signature: KeySignatureResponse | null;
  capo_recommendations: CapoRecommendationResponse[];
  credits: string[];
  lines: SheetLineResponse[];
  has_lyrics: boolean;
  jianpu_key_header: string | null;
  has_jianpu: boolean;
  has_instrumental_jianpu?: boolean;
  has_bass_jianpu?: boolean;
  has_fill_jianpu?: boolean;
  has_chord_textures?: boolean;
  instrumental_note_count?: number;
  tempo_bpm?: number | null;
  time_signature?: string | null;
  beat_offset_sec?: number | null;
  jianpu_detail_level?: JianpuDetailLevel | null;
  lyric_offset_sec?: number;
}

export interface FretboardVoicingResponse {
  instrument: "guitar" | "ukulele";
  chord: string;
  tuning: string[];
  frets: (number | null)[];
  fingers: (number | null)[];
  base_fret: number;
  barre: [number, number, number] | null;
  notes: string[];
  svg: string | null;
}

export interface PianoVoicingResponse {
  instrument: "piano";
  chord: string;
  midi_notes: number[];
  note_names: string[];
  root_midi: number;
  svg: string | null;
}

export interface ChordVoicingResponse {
  chord: string;
  guitar: FretboardVoicingResponse | null;
  ukulele: FretboardVoicingResponse | null;
  piano: PianoVoicingResponse | null;
}

export interface TrackCandidateResponse {
  source: "qq" | "netease" | "youtube";
  lx_source: "tx" | "wy" | null;
  track_id: string;
  title: string;
  artist: string | null;
  album: string | null;
  duration_sec: number | null;
  url: string | null;
}

export interface TrackSearchResponse {
  query: string;
  source: SearchSource;
  count: number;
  items: TrackCandidateResponse[];
}
