"""Chordino chord recognition adapter (docs/design.md §2.2).

Target runtime: CPU (traditional DSP via Vamp / `chord-extractor`, with a
librosa CQT-chroma + Viterbi fallback when `chord-extractor` is unavailable).
Heavy imports (`chord_extractor`, `librosa`, `numpy`) remain lazy inside methods.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rameau.engines import EngineInfo, EngineNotInstalledError
from rameau.services.audio_io import probe_audio
from rameau.services.music_theory import SHARP_PITCH_NAMES, normalize_chord_label

ENGINE_INFO = EngineInfo(
    name="chordino",
    target_device="CPU (DSP / Vamp)",
    design_section="docs/design.md §2.2",
    extra_group="audio",
)

ChordBackend = Literal["auto", "chordino", "librosa"]


@dataclass(frozen=True, slots=True)
class ChordSegment:
    """A single contiguous timestamped chord interval."""

    start_sec: float
    end_sec: float
    chord: str
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class ChordExtractionResult:
    """Chord progression output produced by Chordino or its librosa fallback."""

    segments: list[ChordSegment]
    engine: str
    duration_sec: float


def _merge_segments(raw_segments: Sequence[ChordSegment]) -> list[ChordSegment]:
    """Drop zero/negative-length segments and coalesce adjacent identical chord labels."""
    merged: list[ChordSegment] = []
    for seg in raw_segments:
        if seg.end_sec <= seg.start_sec:
            continue
        if merged and merged[-1].chord == seg.chord:
            prev = merged[-1]
            if prev.confidence is not None and seg.confidence is not None:
                prev_dur = prev.end_sec - prev.start_sec
                seg_dur = seg.end_sec - seg.start_sec
                total_dur = prev_dur + seg_dur
                blended = ((prev.confidence * prev_dur) + (seg.confidence * seg_dur)) / total_dur
                merged_conf: float | None = round(blended, 4)
            else:
                merged_conf = prev.confidence if prev.confidence is not None else seg.confidence
            merged[-1] = ChordSegment(
                start_sec=prev.start_sec,
                end_sec=seg.end_sec,
                chord=prev.chord,
                confidence=merged_conf,
            )
        else:
            merged.append(seg)
    return merged


def _segments_from_chord_changes(
    changes: Sequence[Any],
    duration_sec: float,
) -> tuple[list[ChordSegment], float]:
    """Convert Chordino ChordChange(chord, timestamp) items into merged ChordSegments."""
    if not changes:
        if duration_sec > 0.0:
            return [ChordSegment(start_sec=0.0, end_sec=duration_sec, chord="N")], duration_sec
        return [], max(0.0, duration_sec)

    ordered = sorted(
        enumerate(changes),
        key=lambda item: (float(item[1].timestamp), item[0]),
    )
    raw: list[ChordSegment] = []
    count = len(ordered)
    last_timestamp = max(0.0, float(ordered[-1][1].timestamp))
    resolved_duration = max(float(duration_sec), last_timestamp)

    for idx, (_orig_idx, change) in enumerate(ordered):
        start_sec = max(0.0, float(change.timestamp))
        if idx + 1 < count:
            end_sec = max(start_sec, float(ordered[idx + 1][1].timestamp))
        else:
            end_sec = resolved_duration

        label = normalize_chord_label(str(change.chord))
        raw.append(
            ChordSegment(
                start_sec=start_sec,
                end_sec=end_sec,
                chord=label,
                confidence=None,
            )
        )

    merged = _merge_segments(raw)
    final_duration = max(resolved_duration, merged[-1].end_sec if merged else 0.0)
    return merged, final_duration


class ChordinoExtractor:
    """Lazy adapter for CPU-based Chordino chord progression extraction."""

    def _extract_with_chordino(
        self,
        audio_path: Path,
        duration_sec: float,
    ) -> ChordExtractionResult:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                message=r".*pkg_resources.*",
            )
            try:
                from chord_extractor.extractors import Chordino
            except ImportError as exc:
                raise EngineNotInstalledError(
                    "chord-extractor is not installed. Install optional 'audio' extra "
                    "(`uv sync --extra audio`)."
                ) from exc

            extractor = Chordino(roll_on=1)
            changes = extractor.extract(str(audio_path))

        segments, final_duration = _segments_from_chord_changes(changes, duration_sec)
        return ChordExtractionResult(
            segments=segments,
            engine="chordino",
            duration_sec=final_duration,
        )

    def _extract_with_librosa(
        self,
        audio_path: Path,
        duration_sec: float,
    ) -> ChordExtractionResult:
        try:
            import librosa
            import numpy as np
        except ImportError as exc:
            raise EngineNotInstalledError(
                "librosa/numpy are not installed. Install optional 'audio' extra "
                "(`uv sync --extra audio`)."
            ) from exc

        sr_target = 22050
        hop_length = 2048
        y, sr = librosa.load(str(audio_path), sr=sr_target, mono=True)
        resolved_duration = max(float(duration_sec), float(len(y)) / float(sr) if sr > 0 else 0.0)
        if y.size == 0:
            segments = (
                [ChordSegment(start_sec=0.0, end_sec=resolved_duration, chord="N")]
                if resolved_duration > 0.0
                else []
            )
            return ChordExtractionResult(
                segments=segments,
                engine="librosa",
                duration_sec=resolved_duration,
            )

        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
        num_frames = int(chroma.shape[1])
        if num_frames == 0:
            segments = (
                [ChordSegment(start_sec=0.0, end_sec=resolved_duration, chord="N")]
                if resolved_duration > 0.0
                else []
            )
            return ChordExtractionResult(
                segments=segments,
                engine="librosa",
                duration_sec=resolved_duration,
            )

        # Build 24 L2-normalized major/minor triad templates + 1 'N' state.
        labels: list[str] = []
        templates = np.zeros((24, 12), dtype=np.float64)
        for root in range(12):
            labels.append(SHARP_PITCH_NAMES[root])
            templates[root, [root, (root + 4) % 12, (root + 7) % 12]] = [1.0, 0.85, 0.8]
            templates[root] /= np.linalg.norm(templates[root])

        for root in range(12):
            labels.append(f"{SHARP_PITCH_NAMES[root]}m")
            templates[12 + root, [root, (root + 3) % 12, (root + 7) % 12]] = [1.0, 0.85, 0.8]
            templates[12 + root] /= np.linalg.norm(templates[12 + root])
        labels.append("N")

        frame_norms = np.linalg.norm(chroma, axis=0)
        max_norm = float(np.max(frame_norms)) if frame_norms.size else 0.0
        safe_norms = np.where(frame_norms > 1e-8, frame_norms, 1.0)
        chroma_norm = chroma / safe_norms

        # Cosine similarity (24, T) in [0, 1].
        cos_scores = np.clip(templates @ chroma_norm, 0.0, 1.0)

        # Build log-emission matrix (25, T) with silence-aware 'N' state.
        num_states = 25
        emissions = np.zeros((num_states, num_frames), dtype=np.float64)
        emissions[:24, :] = cos_scores
        if max_norm <= 1e-8:
            emissions[:24, :] = 0.0
            emissions[24, :] = 1.0
        else:
            silent_mask = frame_norms < (0.05 * max_norm)
            emissions[24, :] = np.where(silent_mask, 0.95, 0.20)
            emissions[:24, silent_mask] = 0.05

        scale = 8.0
        scaled = scale * emissions
        scaled -= np.max(scaled, axis=0, keepdims=True)
        probs = np.exp(scaled)
        probs /= np.sum(probs, axis=0, keepdims=True)
        log_emit = np.log(np.clip(probs, 1e-12, 1.0))

        # Viterbi decoding with strong self-transition probability (0.92).
        self_prob = 0.92
        switch_prob = (1.0 - self_prob) / float(num_states - 1)
        log_trans = np.full((num_states, num_states), np.log(switch_prob), dtype=np.float64)
        np.fill_diagonal(log_trans, np.log(self_prob))

        dp = np.zeros((num_states, num_frames), dtype=np.float64)
        backptr = np.zeros((num_states, num_frames), dtype=np.int32)
        dp[:, 0] = log_emit[:, 0]

        for t in range(1, num_frames):
            scores_t = dp[:, t - 1][:, None] + log_trans
            best_prev = np.argmax(scores_t, axis=0)
            backptr[:, t] = best_prev
            dp[:, t] = scores_t[best_prev, np.arange(num_states)] + log_emit[:, t]

        path = np.zeros(num_frames, dtype=np.int32)
        path[-1] = int(np.argmax(dp[:, -1]))
        for t in range(num_frames - 2, -1, -1):
            path[t] = backptr[path[t + 1], t + 1]

        frame_times = librosa.frames_to_time(
            np.arange(num_frames + 1), sr=sr, hop_length=hop_length
        )
        raw_segments: list[ChordSegment] = []
        run_start = 0
        for t in range(1, num_frames + 1):
            if t == num_frames or path[t] != path[run_start]:
                state_idx = int(path[run_start])
                start_sec = float(frame_times[run_start])
                end_sec = resolved_duration if t == num_frames else float(frame_times[t])
                end_sec = min(max(end_sec, start_sec), resolved_duration)
                label = labels[state_idx]
                conf: float | None = None
                if state_idx < 24:
                    conf = round(float(np.mean(cos_scores[state_idx, run_start:t])), 4)
                raw_segments.append(
                    ChordSegment(
                        start_sec=start_sec,
                        end_sec=end_sec,
                        chord=label,
                        confidence=conf,
                    )
                )
                run_start = t

        merged = _merge_segments(raw_segments)
        return ChordExtractionResult(
            segments=merged,
            engine="librosa",
            duration_sec=resolved_duration,
        )

    def extract_chords(
        self,
        audio_path: Path,
        *,
        duration_sec: float | None = None,
        backend: ChordBackend = "auto",
    ) -> ChordExtractionResult:
        """Analyze audio and return contiguous timestamped chord segments."""
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if backend not in {"auto", "chordino", "librosa"}:
            raise ValueError(
                f"Unsupported chord extraction backend '{backend}'. "
                "Expected 'auto', 'chordino', or 'librosa'."
            )

        resolved_duration = (
            float(duration_sec) if duration_sec is not None else probe_audio(path).duration_sec
        )

        if backend == "chordino":
            return self._extract_with_chordino(path, resolved_duration)
        if backend == "librosa":
            return self._extract_with_librosa(path, resolved_duration)

        try:
            return self._extract_with_chordino(path, resolved_duration)
        except EngineNotInstalledError:
            return self._extract_with_librosa(path, resolved_duration)
