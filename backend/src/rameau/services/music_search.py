"""Standalone music search (QQ/NetEase/YouTube) and LX Music resolve/download/lyric service."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote, unquote, urlparse

if TYPE_CHECKING:
    from rameau.config import Settings

LX_SOURCES: frozenset[str] = frozenset({"tx", "wy", "kw", "kg", "mg"})
SEARCH_SOURCES: frozenset[str] = frozenset({"qq", "netease", "youtube", "all"})
ALLOWED_DOWNLOAD_EXTENSIONS: frozenset[str] = frozenset(
    {".flac", ".mp3", ".m4a", ".ogg", ".wav"}
)

_DOWNLOAD_CHUNK_BYTES = 64 * 1024  # 64 KiB
_USER_AGENT = "Rameau/0.1"
_UNSAFE_FILENAME_RE = re.compile(r"[^\w\-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


class MusicSourceError(RuntimeError):
    """Raised when an upstream music search, resolve, lyric, or download request fails."""


@dataclass(frozen=True)
class TrackCandidate:
    """Normalized track metadata returned by a music search provider."""

    source: Literal["qq", "netease", "youtube"]
    lx_source: Literal["tx", "wy"] | None
    track_id: str
    title: str
    artist: str | None = None
    album: str | None = None
    duration_sec: float | None = None
    url: str | None = None


@dataclass(frozen=True)
class ResolvedTrackUrl:
    """Freshly resolved playable/downloadable URL from LX Music API."""

    source: str
    song_id: str
    quality: str
    url: str
    actual_quality: str | None = None
    expire_at: str | None = None


@dataclass(frozen=True)
class DownloadedTrack:
    """Local artifact metadata for a track downloaded via LX Music."""

    source: str
    song_id: str
    quality: str
    actual_quality: str | None
    file_path: Path
    rel_path: str
    size_bytes: int
    lyric_path: Path | None = None
    lyric_rel_path: str | None = None


def _to_non_negative_float(value: Any, *, divisor: float = 1.0) -> float | None:
    """Convert numeric values to a non-negative float, returning None if absent or invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value) / divisor
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0.0 else None


def _clean_optional_str(value: Any) -> str | None:
    """Convert a non-empty scalar value to a stripped string, or None."""
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _validate_lx_source(source: str) -> str:
    """Validate an LX Music platform source identifier."""
    cleaned = source.strip()
    if cleaned not in LX_SOURCES:
        allowed = ", ".join(sorted(LX_SOURCES))
        raise ValueError(f"Unsupported LX Music source '{source}'. Expected one of: {allowed}.")
    return cleaned


def _validate_song_id(song_id: str) -> str:
    """Validate that a track song_id is non-empty."""
    cleaned = song_id.strip()
    if not cleaned:
        raise ValueError("song_id must not be empty.")
    return cleaned


def _http_get_json(url: str, *, timeout: float, label: str) -> dict[str, Any]:
    """Perform a GET request using stdlib urllib and return the decoded JSON object."""
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        raise MusicSourceError(f"{label} returned HTTP {exc.code}: {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise MusicSourceError(f"{label} request failed: {exc}") from exc

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MusicSourceError(f"{label} returned invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise MusicSourceError(f"{label} returned unexpected JSON payload type.")
    return payload


def _infer_audio_extension(url: str) -> str:
    """Infer a safe audio file extension from a download URL path, defaulting to .mp3."""
    parsed_path = unquote(urlparse(url).path)
    suffix = Path(parsed_path).suffix.lower()
    if suffix in ALLOWED_DOWNLOAD_EXTENSIONS:
        return suffix
    return ".mp3"


def _sanitize_filename_part(value: str, *, max_len: int = 80) -> str:
    """Sanitize a filename stem component so it cannot contain path separators or traversal."""
    cleaned = _UNSAFE_FILENAME_RE.sub("_", value.strip())
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_-")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_-")
    return cleaned


def _relative_to_data_dir(path: Path, data_dir: Path) -> str:
    """Return a POSIX path relative to data_dir when possible."""
    try:
        return path.relative_to(data_dir).as_posix()
    except ValueError:
        return path.as_posix()


def extract_lyric_texts(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    """Extract primary and translated lyric strings from an LX Music /lyric JSON payload."""
    data = payload.get("data")
    containers: list[dict[str, Any]] = [payload]
    if isinstance(data, dict):
        containers.append(data)

    lyric: str | None = None
    tlyric: str | None = None
    for container in containers:
        if lyric is None:
            for key in ("lyric", "lrc"):
                candidate = container.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    lyric = candidate
                    break
        if tlyric is None:
            for key in ("tlyric", "tlrc"):
                candidate = container.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    tlyric = candidate
                    break
    return lyric, tlyric


def search_qq_tracks(
    query: str,
    *,
    base_url: str,
    limit: int = 5,
    timeout: float = 15.0,
) -> list[TrackCandidate]:
    """Search tracks via QQ Music API (GET /search?key=...&pageSize=...)."""
    cleaned_query = query.strip()
    if not cleaned_query or limit <= 0:
        return []

    url = (
        f"{base_url.rstrip('/')}/search"
        f"?key={quote(cleaned_query, safe='')}&pageSize={limit}"
    )
    payload = _http_get_json(url, timeout=timeout, label="QQ Music search")

    data = payload.get("data")
    raw_items = data.get("list") if isinstance(data, dict) else None
    if not isinstance(raw_items, list):
        return []

    candidates: list[TrackCandidate] = []
    for item in raw_items[:limit]:
        if not isinstance(item, dict):
            continue
        track_id = _clean_optional_str(item.get("songmid")) or _clean_optional_str(
            item.get("songid")
        )
        title = _clean_optional_str(item.get("songname"))
        if not track_id or not title:
            continue

        singers = item.get("singer")
        artist_names: list[str] = []
        if isinstance(singers, list):
            for singer in singers:
                if isinstance(singer, dict):
                    name = _clean_optional_str(singer.get("name"))
                    if name:
                        artist_names.append(name)

        candidates.append(
            TrackCandidate(
                source="qq",
                lx_source="tx",
                track_id=track_id,
                title=title,
                artist=", ".join(artist_names) or None,
                album=_clean_optional_str(item.get("albumname")),
                duration_sec=_to_non_negative_float(item.get("interval")),
                url=None,
            )
        )
    return candidates


def search_netease_tracks(
    query: str,
    *,
    base_url: str,
    limit: int = 5,
    timeout: float = 15.0,
) -> list[TrackCandidate]:
    """Search tracks via NetEase Cloud Music API (GET /cloudsearch?keywords=...&limit=...)."""
    cleaned_query = query.strip()
    if not cleaned_query or limit <= 0:
        return []

    url = (
        f"{base_url.rstrip('/')}/cloudsearch"
        f"?keywords={quote(cleaned_query, safe='')}&limit={limit}"
    )
    payload = _http_get_json(url, timeout=timeout, label="NetEase search")

    code = payload.get("code")
    result = payload.get("result")
    if code not in (None, 200) and not isinstance(result, dict):
        msg = _clean_optional_str(payload.get("msg") or payload.get("message")) or f"code={code}"
        raise MusicSourceError(f"NetEase search failed: {msg}")

    raw_songs = result.get("songs") if isinstance(result, dict) else None
    if not isinstance(raw_songs, list):
        return []

    candidates: list[TrackCandidate] = []
    for song in raw_songs[:limit]:
        if not isinstance(song, dict):
            continue
        track_id = _clean_optional_str(song.get("id"))
        title = _clean_optional_str(song.get("name"))
        if not track_id or not title:
            continue

        artists_raw = song.get("ar")
        artist_names: list[str] = []
        if isinstance(artists_raw, list):
            for artist_item in artists_raw:
                if isinstance(artist_item, dict):
                    name = _clean_optional_str(artist_item.get("name"))
                    if name:
                        artist_names.append(name)

        album_obj = song.get("al")
        album = _clean_optional_str(album_obj.get("name")) if isinstance(album_obj, dict) else None

        candidates.append(
            TrackCandidate(
                source="netease",
                lx_source="wy",
                track_id=track_id,
                title=title,
                artist=", ".join(artist_names) or None,
                album=album,
                duration_sec=_to_non_negative_float(song.get("dt"), divisor=1000.0),
                url=None,
            )
        )
    return candidates


def search_youtube_tracks(
    query: str,
    *,
    limit: int = 5,
    timeout: float = 15.0,
) -> list[TrackCandidate]:
    """Search YouTube tracks via lazily imported yt-dlp using flat metadata extraction."""
    cleaned_query = query.strip()
    if not cleaned_query or limit <= 0:
        return []

    try:
        import yt_dlp
    except ImportError as exc:
        raise MusicSourceError(
            "yt-dlp is not installed. Install optional audio extras (`uv sync --extra audio`)."
        ) from exc

    ydl_opts: dict[str, Any] = {
        "extract_flat": True,
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": timeout,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"ytsearch{limit}:{cleaned_query}", download=False)
    except Exception as exc:
        raise MusicSourceError(f"YouTube search failed: {exc}") from exc

    entries = info.get("entries") if isinstance(info, dict) else None
    if not isinstance(entries, list):
        return []

    candidates: list[TrackCandidate] = []
    for entry in entries[:limit]:
        if not isinstance(entry, dict):
            continue
        track_id = _clean_optional_str(entry.get("id"))
        title = _clean_optional_str(entry.get("title"))
        if not track_id or not title:
            continue

        artist = _clean_optional_str(entry.get("uploader")) or _clean_optional_str(
            entry.get("channel")
        )
        raw_url = _clean_optional_str(entry.get("webpage_url")) or _clean_optional_str(
            entry.get("url")
        )
        if raw_url and raw_url.startswith(("http://", "https://")):
            video_url = raw_url
        else:
            video_url = f"https://www.youtube.com/watch?v={track_id}"

        candidates.append(
            TrackCandidate(
                source="youtube",
                lx_source=None,
                track_id=track_id,
                title=title,
                artist=artist,
                album=None,
                duration_sec=_to_non_negative_float(entry.get("duration")),
                url=video_url,
            )
        )
    return candidates


def search_tracks(
    query: str,
    *,
    settings: Settings,
    source: Literal["qq", "netease", "youtube", "all"] = "qq",
    limit: int = 5,
) -> list[TrackCandidate]:
    """Dispatch a song search across QQ Music, NetEase, YouTube, or all providers."""
    if source not in SEARCH_SOURCES:
        allowed = ", ".join(sorted(SEARCH_SOURCES))
        raise ValueError(f"Unsupported search source '{source}'. Expected one of: {allowed}.")
    if limit < 1:
        raise ValueError("limit must be >= 1.")

    timeout = settings.music_http_timeout
    if source == "qq":
        return search_qq_tracks(
            query,
            base_url=settings.qq_music_api_url,
            limit=limit,
            timeout=timeout,
        )
    if source == "netease":
        return search_netease_tracks(
            query,
            base_url=settings.netease_api_url,
            limit=limit,
            timeout=timeout,
        )
    if source == "youtube":
        return search_youtube_tracks(query, limit=limit, timeout=timeout)

    providers = (
        (
            "qq",
            lambda: search_qq_tracks(
                query,
                base_url=settings.qq_music_api_url,
                limit=limit,
                timeout=timeout,
            ),
        ),
        (
            "netease",
            lambda: search_netease_tracks(
                query,
                base_url=settings.netease_api_url,
                limit=limit,
                timeout=timeout,
            ),
        ),
        (
            "youtube",
            lambda: search_youtube_tracks(query, limit=limit, timeout=timeout),
        ),
    )

    results: list[TrackCandidate] = []
    errors: list[str] = []
    succeeded = 0
    for name, fn in providers:
        try:
            results.extend(fn())
            succeeded += 1
        except MusicSourceError as exc:
            errors.append(f"{name}: {exc}")

    if succeeded == 0:
        raise MusicSourceError(f"All music search providers failed: {'; '.join(errors)}")
    return results


def resolve_lx_track_url(
    source: str,
    song_id: str,
    *,
    settings: Settings,
    quality: str | None = None,
) -> ResolvedTrackUrl:
    """Resolve a fresh signed track URL via LX Music API (GET /url)."""
    validated_source = _validate_lx_source(source)
    validated_id = _validate_song_id(song_id)
    resolved_quality = (quality or "").strip() or settings.lx_default_quality

    url = (
        f"{settings.lx_music_api_url.rstrip('/')}/url"
        f"?source={quote(validated_source, safe='')}"
        f"&songId={quote(validated_id, safe='')}"
        f"&quality={quote(resolved_quality, safe='')}"
    )
    payload = _http_get_json(
        url,
        timeout=settings.music_http_timeout,
        label="LX Music URL resolve",
    )

    code = payload.get("code")
    raw_url = payload.get("url")
    if raw_url is None and isinstance(payload.get("data"), dict):
        raw_url = payload["data"].get("url")

    resolved_url = _clean_optional_str(raw_url)
    if code != 200 or not resolved_url:
        msg = (
            _clean_optional_str(payload.get("msg") or payload.get("message") or payload.get("err"))
            or f"code={code}"
        )
        raise MusicSourceError(
            f"LX Music failed to resolve {validated_source}:{validated_id} "
            f"({resolved_quality}): {msg}"
        )

    cache_info = payload.get("cache") if isinstance(payload.get("cache"), dict) else {}
    actual_quality = _clean_optional_str(
        payload.get("actualQuality") or payload.get("actual_quality") or payload.get("quality")
    )
    expire_at = _clean_optional_str(
        payload.get("expireAt") or payload.get("expire_at") or cache_info.get("expireAt")
    )
    return ResolvedTrackUrl(
        source=validated_source,
        song_id=validated_id,
        quality=resolved_quality,
        url=resolved_url,
        actual_quality=actual_quality,
        expire_at=expire_at,
    )


def fetch_lx_lyric(
    source: str,
    song_id: str,
    *,
    settings: Settings,
) -> dict[str, Any]:
    """Fetch raw lyric payload for a track via LX Music API (GET /lyric)."""
    validated_source = _validate_lx_source(source)
    validated_id = _validate_song_id(song_id)

    url = (
        f"{settings.lx_music_api_url.rstrip('/')}/lyric"
        f"?source={quote(validated_source, safe='')}"
        f"&songId={quote(validated_id, safe='')}"
    )
    payload = _http_get_json(
        url,
        timeout=settings.music_http_timeout,
        label="LX Music lyric",
    )

    code = payload.get("code")
    if code is not None and code != 200:
        msg = (
            _clean_optional_str(payload.get("msg") or payload.get("message") or payload.get("err"))
            or f"code={code}"
        )
        raise MusicSourceError(
            f"LX Music lyric lookup failed for {validated_source}:{validated_id}: {msg}"
        )
    return payload


def download_lx_track(
    source: str,
    song_id: str,
    *,
    settings: Settings,
    quality: str | None = None,
    filename_hint: str | None = None,
    fetch_lyric: bool = False,
) -> DownloadedTrack:
    """Resolve a fresh LX Music URL and stream the audio file into settings.downloads_dir."""
    resolved = resolve_lx_track_url(source, song_id, settings=settings, quality=quality)

    ext = _infer_audio_extension(resolved.url)
    safe_id = _sanitize_filename_part(resolved.song_id, max_len=64) or "track"
    safe_hint = _sanitize_filename_part(filename_hint, max_len=80) if filename_hint else ""
    if safe_hint:
        stem = f"{safe_hint}_{resolved.source}_{safe_id}"
    else:
        stem = f"{resolved.source}_{safe_id}"

    downloads_dir = settings.downloads_dir
    downloads_dir.mkdir(parents=True, exist_ok=True)
    file_path = downloads_dir / f"{stem}{ext}"
    if file_path.resolve().parent != downloads_dir.resolve():
        raise MusicSourceError("Resolved download path escaped the downloads directory.")

    req = urllib.request.Request(
        resolved.url,
        headers={"User-Agent": _USER_AGENT},
        method="GET",
    )
    size_bytes = 0
    try:
        with (
            urllib.request.urlopen(req, timeout=settings.music_http_timeout) as resp,
            file_path.open("wb") as out_file,
        ):
                while True:
                    chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    size_bytes += len(chunk)
        if size_bytes == 0:
            raise MusicSourceError(
                f"Downloaded empty audio stream for {resolved.source}:{resolved.song_id}."
            )
    except MusicSourceError:
        file_path.unlink(missing_ok=True)
        raise
    except urllib.error.HTTPError as exc:
        file_path.unlink(missing_ok=True)
        raise MusicSourceError(
            f"Audio download failed for {resolved.source}:{resolved.song_id} "
            f"(HTTP {exc.code}: {exc.reason})."
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        file_path.unlink(missing_ok=True)
        # Never embed the signed audio URL (which may include vkey tokens) in error messages.
        reason = getattr(exc, "reason", None) or type(exc).__name__
        raise MusicSourceError(
            f"Audio download failed for {resolved.source}:{resolved.song_id}: {reason}."
        ) from exc

    lyric_path: Path | None = None
    lyric_rel_path: str | None = None
    if fetch_lyric:
        try:
            lyric_payload = fetch_lx_lyric(resolved.source, resolved.song_id, settings=settings)
            lyric_text, _ = extract_lyric_texts(lyric_payload)
            if lyric_text:
                candidate_lyric_path = downloads_dir / f"{stem}.lrc"
                candidate_lyric_path.write_text(lyric_text, encoding="utf-8")
                lyric_path = candidate_lyric_path
                lyric_rel_path = _relative_to_data_dir(candidate_lyric_path, settings.data_dir)
        except (MusicSourceError, OSError):
            lyric_path = None
            lyric_rel_path = None

    return DownloadedTrack(
        source=resolved.source,
        song_id=resolved.song_id,
        quality=resolved.quality,
        actual_quality=resolved.actual_quality,
        file_path=file_path,
        rel_path=_relative_to_data_dir(file_path, settings.data_dir),
        size_bytes=size_bytes,
        lyric_path=lyric_path,
        lyric_rel_path=lyric_rel_path,
    )


def resolve_youtube_audio_stream_url(url: str, *, timeout: float = 15.0) -> str:
    """Resolve a direct playable audio stream URL for a YouTube video via lazy yt-dlp."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid stream URL: '{url}'.")

    try:
        import yt_dlp
    except ImportError as exc:
        raise MusicSourceError(
            "yt-dlp is not installed. Install optional audio extras (`uv sync --extra audio`)."
        ) from exc

    ydl_opts: dict[str, Any] = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "noplaylist": True,
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": timeout,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(cleaned, download=False)
    except Exception as exc:
        raise MusicSourceError(f"YouTube preview resolve failed: {exc}") from exc

    if not isinstance(info, dict):
        raise MusicSourceError("YouTube preview resolve returned empty metadata.")
    stream_url = _clean_optional_str(info.get("url"))
    if not stream_url:
        raise MusicSourceError("YouTube preview resolve did not return a direct audio URL.")
    return stream_url


def open_preview_stream(
    target_url: str,
    *,
    range_header: str | None = None,
    timeout: float = 15.0,
) -> tuple[Any, int, dict[str, str]]:
    """Open an upstream audio HTTP stream with optional Range header for live preview."""
    parsed = urlparse(target_url.strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise MusicSourceError("Resolved preview URL uses an unsupported scheme.")

    headers: dict[str, str] = {"User-Agent": _USER_AGENT}
    if range_header and range_header.strip():
        headers["Range"] = range_header.strip()

    req = urllib.request.Request(target_url, headers=headers, method="GET")
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise MusicSourceError(
            f"Preview audio stream failed (HTTP {exc.code}: {exc.reason})."
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        # Never embed signed audio URLs (e.g. vkey tokens) in error messages.
        reason = getattr(exc, "reason", None) or type(exc).__name__
        raise MusicSourceError(f"Preview audio stream failed: {reason}.") from exc

    status_code = int(getattr(resp, "status", 200) or 200)
    resp_headers_obj = resp.headers
    out_headers: dict[str, str] = {
        "Cache-Control": "no-store",
    }
    content_type = resp_headers_obj.get("Content-Type") if resp_headers_obj else None
    out_headers["Content-Type"] = content_type or "audio/mpeg"

    for header_name in ("Content-Length", "Content-Range", "Accept-Ranges"):
        val = resp_headers_obj.get(header_name) if resp_headers_obj else None
        if val:
            out_headers[header_name] = val
    out_headers.setdefault("Accept-Ranges", "bytes")

    return resp, status_code, out_headers
