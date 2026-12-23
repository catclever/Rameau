"""Audio probing, normalization, URL download, and local source resolution utilities."""

from __future__ import annotations

import json
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ALLOWED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".webm"}
)
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MiB


class AudioProcessingError(RuntimeError):
    """Raised when audio probing, transcoding, downloading, or resolution fails."""


@dataclass(frozen=True)
class AudioProbe:
    """Basic audio stream metadata extracted from a media file."""

    duration_sec: float
    sample_rate: int
    channels: int


def is_url(source_ref: str) -> bool:
    """Return True if source_ref is an http:// or https:// URL with a network location."""
    parsed = urlparse(source_ref.strip())
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _probe_wav_stdlib(audio_path: Path) -> AudioProbe:
    """Fallback WAV prober using Python's standard library wave module."""
    try:
        with wave.open(str(audio_path), "rb") as wav_file:
            sample_rate = int(wav_file.getframerate())
            channels = int(wav_file.getnchannels())
            frame_count = int(wav_file.getnframes())
    except (wave.Error, OSError, EOFError) as exc:
        raise AudioProcessingError(
            f"Failed to read WAV metadata for '{audio_path}': {exc}"
        ) from exc

    if sample_rate <= 0 or channels <= 0:
        raise AudioProcessingError(
            f"Invalid WAV stream metadata for '{audio_path}': "
            f"sample_rate={sample_rate}, channels={channels}"
        )
    return AudioProbe(
        duration_sec=frame_count / sample_rate,
        sample_rate=sample_rate,
        channels=channels,
    )


def probe_audio(audio_path: Path) -> AudioProbe:
    """Probe duration, sample rate, and channels via ffprobe, with stdlib WAV fallback."""
    if not audio_path.is_file():
        raise AudioProcessingError(f"Audio file not found: {audio_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels:format=duration",
        "-of",
        "json",
        str(audio_path),
    ]

    ffprobe_error: str | None = None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        ffprobe_error = f"ffprobe is unavailable ({exc})"
    else:
        if proc.returncode == 0:
            try:
                payload = json.loads(proc.stdout)
                streams = payload.get("streams") or []
                fmt = payload.get("format") or {}
                if not streams:
                    raise ValueError("no audio streams found")
                stream0 = streams[0]
                sample_rate = int(stream0["sample_rate"])
                channels = int(stream0["channels"])
                duration_raw = (
                    fmt.get("duration")
                    if fmt.get("duration") is not None
                    else stream0.get("duration")
                )
                if duration_raw is None:
                    raise ValueError("missing duration field")
                duration_sec = float(duration_raw)
                if sample_rate <= 0 or channels <= 0 or duration_sec < 0.0:
                    raise ValueError("non-positive stream parameters")
                return AudioProbe(
                    duration_sec=duration_sec,
                    sample_rate=sample_rate,
                    channels=channels,
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                ffprobe_error = f"invalid ffprobe output: {exc}"
        else:
            ffprobe_error = proc.stderr.strip() or f"ffprobe exited with code {proc.returncode}"

    if audio_path.suffix.lower() == ".wav":
        return _probe_wav_stdlib(audio_path)

    raise AudioProcessingError(f"Failed to probe audio '{audio_path}': {ffprobe_error}")


def normalize_to_wav(
    input_path: Path,
    output_wav_path: Path,
    *,
    sample_rate: int = 44100,
    channels: int = 1,
) -> Path:
    """Decode and resample an input media file to uncompressed 16-bit PCM WAV via ffmpeg."""
    if not input_path.is_file():
        raise AudioProcessingError(f"Input audio file not found: {input_path}")
    if sample_rate <= 0 or channels <= 0:
        raise AudioProcessingError(
            f"Invalid target WAV parameters: sample_rate={sample_rate}, channels={channels}"
        )

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav_path),
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise AudioProcessingError(f"ffmpeg is unavailable: {exc}") from exc

    if proc.returncode != 0 or not output_wav_path.is_file():
        detail = proc.stderr.strip() or f"ffmpeg exited with code {proc.returncode}"
        raise AudioProcessingError(f"Failed to normalize '{input_path}' to WAV: {detail}")

    return output_wav_path


def download_audio_url(
    url: str,
    output_dir: Path,
    *,
    filename_stem: str = "source",
) -> Path:
    """Download the best audio stream from a URL using lazily imported yt-dlp."""
    if not is_url(url):
        raise AudioProcessingError(f"Invalid audio URL: {url}")

    try:
        import yt_dlp
    except ImportError as exc:
        raise AudioProcessingError(
            "yt-dlp is not installed. Install optional audio extras (`uv sync --extra audio`)."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    ydl_opts: dict[str, Any] = {
        "format": "bestaudio/best",
        "outtmpl": str(output_dir / f"{filename_stem}.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if not info:
                raise AudioProcessingError(f"yt-dlp returned empty metadata for URL: {url}")
            if info.get("entries"):
                info = next((entry for entry in info["entries"] if entry), info)
            prepared = Path(ydl.prepare_filename(info))
    except AudioProcessingError:
        raise
    except Exception as exc:
        raise AudioProcessingError(f"Failed to download audio from '{url}': {exc}") from exc

    if prepared.is_file():
        return prepared.resolve()

    matches = sorted(
        (
            path
            for path in output_dir.glob(f"{filename_stem}.*")
            if path.is_file() and path.suffix.lower() not in {".part", ".ytdl"}
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if matches:
        return matches[0].resolve()

    raise AudioProcessingError(
        f"Downloaded audio file '{filename_stem}.*' not found in '{output_dir}' for URL: {url}"
    )


def resolve_audio_source(source_ref: str, song_dir: Path) -> Path:
    """Resolve an audio source reference (URL or local path) to an existing local file path."""
    cleaned = source_ref.strip()
    if not cleaned:
        raise AudioProcessingError("Audio source reference cannot be empty.")

    if is_url(cleaned):
        return download_audio_url(cleaned, song_dir)

    candidate = Path(cleaned)
    if candidate.is_file():
        return candidate.resolve()

    if not candidate.is_absolute():
        rel_candidate = song_dir / candidate
        if rel_candidate.is_file():
            return rel_candidate.resolve()

    raise AudioProcessingError(f"Audio source file not found: {cleaned}")
