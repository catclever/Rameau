"""Offline unit and API tests for standalone music search and LX Music download capabilities."""

from __future__ import annotations

import io
import json
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Self

import pytest
from fastapi.testclient import TestClient

from rameau.config import Settings
from rameau.main import create_app
from rameau.services import music_search
from rameau.services.music_search import (
    MusicSourceError,
    ResolvedTrackUrl,
    TrackCandidate,
    download_lx_track,
    fetch_lx_lyric,
    resolve_lx_track_url,
    search_netease_tracks,
    search_qq_tracks,
    search_tracks,
    search_youtube_tracks,
)


class _FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen responses."""

    def __init__(self, body: bytes) -> None:
        self._stream = io.BytesIO(body)

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self._stream.close()


class _FailingStreamResponse:
    """Mock response that yields one chunk and then raises an OSError mid-stream."""

    def __init__(self, initial_chunk: bytes) -> None:
        self._initial_chunk = initial_chunk
        self._sent = False

    def read(self, size: int = -1) -> bytes:
        if not self._sent:
            self._sent = True
            return self._initial_chunk
        raise OSError("connection reset by peer")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _json_response(payload: dict[str, Any]) -> _FakeHTTPResponse:
    return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        data_dir=data_dir,
        db_path=data_dir / "rameau.db",
        cors_origins=["http://localhost:5173"],
        lx_music_api_url="http://lx.test:9510",
        qq_music_api_url="http://qq.test:9502",
        netease_api_url="http://wy.test:9501",
        lx_default_quality="320k",
        music_http_timeout=5.0,
    )


def test_search_qq_tracks_parses_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_urls: list[str] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 15.0) -> _FakeHTTPResponse:
        captured_urls.append(req.full_url)
        assert timeout == 7.5
        return _json_response(
            {
                "result": 100,
                "data": {
                    "list": [
                        {
                            "songmid": "0039MnYb0qxYhV",
                            "songid": 97773,
                            "songname": "晴天",
                            "singer": [{"name": "周杰伦"}, {"name": "合唱"}],
                            "albumname": "叶惠美",
                            "interval": 269,
                        },
                        {
                            "songmid": "",
                            "songid": 123456,
                            "songname": "Fallback ID Track",
                            "singer": [{"name": "Artist B"}],
                            "albumname": "",
                            "interval": 180,
                        },
                    ]
                },
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    items = search_qq_tracks("晴天", base_url="http://qq.test:9502/", limit=5, timeout=7.5)
    assert captured_urls == ["http://qq.test:9502/search?key=%E6%99%B4%E5%A4%A9&pageSize=5"]
    assert items == [
        TrackCandidate(
            source="qq",
            lx_source="tx",
            track_id="0039MnYb0qxYhV",
            title="晴天",
            artist="周杰伦, 合唱",
            album="叶惠美",
            duration_sec=269.0,
            url=None,
        ),
        TrackCandidate(
            source="qq",
            lx_source="tx",
            track_id="123456",
            title="Fallback ID Track",
            artist="Artist B",
            album=None,
            duration_sec=180.0,
            url=None,
        ),
    ]


def test_search_netease_tracks_parses_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_urls: list[str] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 15.0) -> _FakeHTTPResponse:
        captured_urls.append(req.full_url)
        return _json_response(
            {
                "code": 200,
                "result": {
                    "songs": [
                        {
                            "id": 186016,
                            "name": "晴天",
                            "ar": [{"name": "周杰伦"}],
                            "al": {"name": "叶惠美"},
                            "dt": 269733,
                        }
                    ]
                },
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    items = search_netease_tracks("晴天", base_url="http://wy.test:9501", limit=3, timeout=5.0)
    assert captured_urls == ["http://wy.test:9501/cloudsearch?keywords=%E6%99%B4%E5%A4%A9&limit=3"]
    assert items == [
        TrackCandidate(
            source="netease",
            lx_source="wy",
            track_id="186016",
            title="晴天",
            artist="周杰伦",
            album="叶惠美",
            duration_sec=269.733,
            url=None,
        )
    ]


def test_search_youtube_tracks_parses_entries_and_watch_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_opts: dict[str, Any] = {}
    observed_queries: list[str] = []

    class FakeYoutubeDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            observed_opts.update(opts)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, query: str, download: bool = False) -> dict[str, Any]:
            assert download is False
            observed_queries.append(query)
            return {
                "entries": [
                    {
                        "id": "abc123XYZ",
                        "title": "Autumn Leaves Live",
                        "uploader": "Jazz Trio",
                        "duration": 312,
                        "url": "abc123XYZ",
                    },
                    {
                        "id": "def456UVW",
                        "title": "Blackbird Acoustic",
                        "channel": "Guitar Channel",
                        "duration": 140.5,
                        "webpage_url": "https://www.youtube.com/watch?v=def456UVW",
                    },
                ]
            }

    fake_yt_dlp = types.SimpleNamespace(YoutubeDL=FakeYoutubeDL)
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_yt_dlp)

    items = search_youtube_tracks("autumn leaves", limit=2, timeout=9.0)
    assert observed_queries == ["ytsearch2:autumn leaves"]
    assert observed_opts["extract_flat"] is True
    assert observed_opts["skip_download"] is True
    assert observed_opts["socket_timeout"] == 9.0
    assert items == [
        TrackCandidate(
            source="youtube",
            lx_source=None,
            track_id="abc123XYZ",
            title="Autumn Leaves Live",
            artist="Jazz Trio",
            album=None,
            duration_sec=312.0,
            url="https://www.youtube.com/watch?v=abc123XYZ",
        ),
        TrackCandidate(
            source="youtube",
            lx_source=None,
            track_id="def456UVW",
            title="Blackbird Acoustic",
            artist="Guitar Channel",
            album=None,
            duration_sec=140.5,
            url="https://www.youtube.com/watch?v=def456UVW",
        ),
    ]


def test_search_tracks_all_handles_partial_and_total_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _make_settings(tmp_path)

    def fail_qq(*args: Any, **kwargs: Any) -> list[TrackCandidate]:
        raise MusicSourceError("qq down")

    wy_track = TrackCandidate(
        source="netease",
        lx_source="wy",
        track_id="186016",
        title="晴天",
        artist="周杰伦",
    )
    yt_track = TrackCandidate(
        source="youtube",
        lx_source=None,
        track_id="yt001",
        title="Sunny Day",
        url="https://www.youtube.com/watch?v=yt001",
    )

    monkeypatch.setattr(music_search, "search_qq_tracks", fail_qq)
    monkeypatch.setattr(music_search, "search_netease_tracks", lambda *a, **k: [wy_track])
    monkeypatch.setattr(music_search, "search_youtube_tracks", lambda *a, **k: [yt_track])

    combined = search_tracks("晴天", settings=settings, source="all", limit=2)
    assert combined == [wy_track, yt_track]

    def fail_netease(*args: Any, **kwargs: Any) -> list[TrackCandidate]:
        raise MusicSourceError("netease down")

    def fail_youtube(*args: Any, **kwargs: Any) -> list[TrackCandidate]:
        raise MusicSourceError("youtube down")

    monkeypatch.setattr(music_search, "search_netease_tracks", fail_netease)
    monkeypatch.setattr(music_search, "search_youtube_tracks", fail_youtube)

    with pytest.raises(MusicSourceError, match="All music search providers failed"):
        search_tracks("晴天", settings=settings, source="all", limit=2)


def test_resolve_lx_track_url_success_error_and_invalid_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _make_settings(tmp_path)

    def fake_ok(req: urllib.request.Request, timeout: float = 15.0) -> _FakeHTTPResponse:
        assert req.full_url == (
            "http://lx.test:9510/url?source=tx&songId=0039MnYb0qxYhV&quality=flac"
        )
        return _json_response(
            {
                "code": 200,
                "url": "https://cdn.example.com/audio/0039MnYb0qxYhV.flac?vkey=secret",
                "actualQuality": "flac",
                "expireAt": "2026-12-23T06:00:00Z",
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_ok)
    resolved = resolve_lx_track_url("tx", "0039MnYb0qxYhV", settings=settings, quality="flac")
    assert resolved == ResolvedTrackUrl(
        source="tx",
        song_id="0039MnYb0qxYhV",
        quality="flac",
        url="https://cdn.example.com/audio/0039MnYb0qxYhV.flac?vkey=secret",
        actual_quality="flac",
        expire_at="2026-12-23T06:00:00Z",
    )

    def fake_err(req: urllib.request.Request, timeout: float = 15.0) -> _FakeHTTPResponse:
        return _json_response({"code": 404, "msg": "track unavailable"})

    monkeypatch.setattr(urllib.request, "urlopen", fake_err)
    with pytest.raises(MusicSourceError, match="track unavailable"):
        resolve_lx_track_url("tx", "0039MnYb0qxYhV", settings=settings)

    with pytest.raises(ValueError, match="Unsupported LX Music source"):
        resolve_lx_track_url("spotify", "123", settings=settings)


def test_download_lx_track_streams_audio_and_optional_lyric(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _make_settings(tmp_path)
    audio_bytes = b"fLaC" + (b"\x01\x02\x03\x04" * 1024)

    def fake_urlopen(req: urllib.request.Request, timeout: float = 15.0) -> _FakeHTTPResponse:
        if req.full_url.startswith("http://lx.test:9510/url"):
            return _json_response(
                {
                    "code": 200,
                    "url": "https://cdn.example.com/files/song.flac?vkey=topsecret",
                    "actualQuality": "flac",
                }
            )
        if req.full_url.startswith("http://lx.test:9510/lyric"):
            return _json_response(
                {
                    "code": 200,
                    "lyric": "[00:00.00]故事的小黄花\n",
                    "tlyric": "[00:00.00]Little yellow flower\n",
                }
            )
        assert req.full_url == "https://cdn.example.com/files/song.flac?vkey=topsecret"
        return _FakeHTTPResponse(audio_bytes)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    downloaded = download_lx_track(
        "tx",
        "0039MnYb0qxYhV",
        settings=settings,
        quality="flac",
        filename_hint="晴天 / 周杰伦",
        fetch_lyric=True,
    )
    assert downloaded.file_path.is_file()
    assert downloaded.file_path.suffix == ".flac"
    assert downloaded.file_path.parent == settings.downloads_dir
    assert downloaded.file_path.read_bytes() == audio_bytes
    assert downloaded.size_bytes == len(audio_bytes)
    assert downloaded.rel_path == f"downloads/{downloaded.file_path.name}"
    assert downloaded.lyric_path is not None
    assert downloaded.lyric_path.is_file()
    assert downloaded.lyric_path.suffix == ".lrc"
    assert downloaded.lyric_path.read_text(encoding="utf-8") == "[00:00.00]故事的小黄花\n"
    assert downloaded.lyric_rel_path == f"downloads/{downloaded.lyric_path.name}"


def test_download_lx_track_defaults_to_mp3_and_ignores_lyric_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _make_settings(tmp_path)
    mp3_bytes = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"audio-payload"

    def fake_urlopen(req: urllib.request.Request, timeout: float = 15.0) -> _FakeHTTPResponse:
        if req.full_url.startswith("http://lx.test:9510/url"):
            return _json_response(
                {
                    "code": 200,
                    "url": "https://cdn.example.com/stream?id=42",
                    "actualQuality": "320k",
                }
            )
        if req.full_url.startswith("http://lx.test:9510/lyric"):
            raise urllib.error.URLError("lyric server offline")
        return _FakeHTTPResponse(mp3_bytes)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    downloaded = download_lx_track("wy", "186016", settings=settings, fetch_lyric=True)
    assert downloaded.file_path.name == "wy_186016.mp3"
    assert downloaded.file_path.read_bytes() == mp3_bytes
    assert downloaded.lyric_path is None
    assert downloaded.lyric_rel_path is None


def test_download_lx_track_cleans_up_partial_and_empty_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _make_settings(tmp_path)
    secret_url = "https://cdn.example.com/audio/track.mp3?vkey=DO_NOT_LEAK_TOKEN"

    def fake_partial_fail(req: urllib.request.Request, timeout: float = 15.0) -> Any:
        if req.full_url.startswith("http://lx.test:9510/url"):
            return _json_response({"code": 200, "url": secret_url, "actualQuality": "320k"})
        return _FailingStreamResponse(b"partial-bytes")

    monkeypatch.setattr(urllib.request, "urlopen", fake_partial_fail)

    with pytest.raises(MusicSourceError) as exc_info:
        download_lx_track("tx", "song_fail", settings=settings)
    assert "DO_NOT_LEAK_TOKEN" not in str(exc_info.value)
    assert list(settings.downloads_dir.glob("*")) == []

    def fake_empty(req: urllib.request.Request, timeout: float = 15.0) -> _FakeHTTPResponse:
        if req.full_url.startswith("http://lx.test:9510/url"):
            return _json_response({"code": 200, "url": secret_url, "actualQuality": "320k"})
        return _FakeHTTPResponse(b"")

    monkeypatch.setattr(urllib.request, "urlopen", fake_empty)

    with pytest.raises(MusicSourceError, match="empty audio stream"):
        download_lx_track("tx", "song_empty", settings=settings)
    assert list(settings.downloads_dir.glob("*")) == []


def test_fetch_lx_lyric_validation_and_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _make_settings(tmp_path)

    with pytest.raises(ValueError, match="Unsupported LX Music source"):
        fetch_lx_lyric("invalid", "123", settings=settings)

    def fake_err(req: urllib.request.Request, timeout: float = 15.0) -> _FakeHTTPResponse:
        return _json_response({"code": 500, "msg": "lyric failed"})

    monkeypatch.setattr(urllib.request, "urlopen", fake_err)
    with pytest.raises(MusicSourceError, match="lyric failed"):
        fetch_lx_lyric("wy", "186016", settings=settings)


def test_api_search_songs_success_502_and_422(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = create_app(_make_settings(tmp_path))

    def fake_search_qq(req: urllib.request.Request, timeout: float = 15.0) -> _FakeHTTPResponse:
        return _json_response(
            {
                "data": {
                    "list": [
                        {
                            "songmid": "0039MnYb0qxYhV",
                            "songname": "晴天",
                            "singer": [{"name": "周杰伦"}],
                            "albumname": "叶惠美",
                            "interval": 269,
                        }
                    ]
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_search_qq)
    with TestClient(app) as client:
        ok_resp = client.get("/api/v1/search/songs", params={"q": "晴天", "source": "qq"})
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert body["query"] == "晴天"
        assert body["source"] == "qq"
        assert body["count"] == 1
        assert body["items"][0]["track_id"] == "0039MnYb0qxYhV"
        assert body["items"][0]["lx_source"] == "tx"

        assert client.get("/api/v1/search/songs", params={"q": ""}).status_code == 422
        assert client.get("/api/v1/search/songs", params={"q": "   "}).status_code == 422
        assert (
            client.get("/api/v1/search/songs", params={"q": "晴天", "source": "bad"}).status_code
            == 422
        )
        assert (
            client.get("/api/v1/search/songs", params={"q": "晴天", "limit": 99}).status_code == 422
        )

        def fake_upstream_down(req: urllib.request.Request, timeout: float = 15.0) -> Any:
            raise urllib.error.URLError("connection refused")

        monkeypatch.setattr(urllib.request, "urlopen", fake_upstream_down)
        err_resp = client.get("/api/v1/search/songs", params={"q": "晴天", "source": "qq"})
        assert err_resp.status_code == 502


def test_api_music_resolve_download_and_lyric_endpoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    audio_bytes = b"ID3-test-audio-bytes"

    def fake_urlopen(req: urllib.request.Request, timeout: float = 15.0) -> _FakeHTTPResponse:
        if req.full_url.startswith("http://lx.test:9510/url"):
            return _json_response(
                {
                    "code": 200,
                    "url": "https://cdn.example.com/media/186016.mp3?vkey=abc",
                    "actualQuality": "320k",
                    "expireAt": "2026-12-23T06:30:00Z",
                }
            )
        if req.full_url.startswith("http://lx.test:9510/lyric"):
            return _json_response(
                {
                    "code": 200,
                    "lyric": "[00:01.00]晴天歌词\n",
                    "tlyric": "[00:01.00]Sunny Day Lyric\n",
                }
            )
        return _FakeHTTPResponse(audio_bytes)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    with TestClient(app) as client:
        resolve_resp = client.get(
            "/api/v1/music/resolve",
            params={"source": "wy", "song_id": "186016", "quality": "320k"},
        )
        assert resolve_resp.status_code == 200
        assert resolve_resp.json() == {
            "source": "wy",
            "song_id": "186016",
            "quality": "320k",
            "url": "https://cdn.example.com/media/186016.mp3?vkey=abc",
            "actual_quality": "320k",
            "expire_at": "2026-12-23T06:30:00Z",
        }

        dl_resp = client.post(
            "/api/v1/music/download",
            json={
                "source": "wy",
                "song_id": "186016",
                "quality": "320k",
                "filename_hint": "晴天",
                "fetch_lyric": True,
            },
        )
        assert dl_resp.status_code == 200
        dl_body = dl_resp.json()
        assert dl_body["source"] == "wy"
        assert dl_body["song_id"] == "186016"
        assert dl_body["size_bytes"] == len(audio_bytes)
        assert dl_body["rel_path"].startswith("downloads/")
        assert Path(dl_body["file_path"]).read_bytes() == audio_bytes
        assert dl_body["lyric_path"] is not None
        assert Path(dl_body["lyric_path"]).read_text(encoding="utf-8") == "[00:01.00]晴天歌词\n"

        lyric_resp = client.get(
            "/api/v1/music/lyric",
            params={"source": "wy", "song_id": "186016"},
        )
        assert lyric_resp.status_code == 200
        lyric_body = lyric_resp.json()
        assert lyric_body["source"] == "wy"
        assert lyric_body["song_id"] == "186016"
        assert lyric_body["lyric"] == "[00:01.00]晴天歌词\n"
        assert lyric_body["tlyric"] == "[00:01.00]Sunny Day Lyric\n"
        assert lyric_body["raw"]["code"] == 200

        # Validation 422 checks
        assert (
            client.get(
                "/api/v1/music/resolve", params={"source": "bad", "song_id": "1"}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/music/download", json={"source": "bad", "song_id": "1"}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/music/download", json={"source": "tx", "song_id": ""}
            ).status_code
            == 422
        )
        assert (
            client.get("/api/v1/music/lyric", params={"source": "bad", "song_id": "1"}).status_code
            == 422
        )

        # Upstream failure 502 checks
        def fake_500(req: urllib.request.Request, timeout: float = 15.0) -> _FakeHTTPResponse:
            return _json_response({"code": 500, "msg": "upstream broken"})

        monkeypatch.setattr(urllib.request, "urlopen", fake_500)
        assert (
            client.get(
                "/api/v1/music/resolve", params={"source": "tx", "song_id": "1"}
            ).status_code
            == 502
        )
        assert (
            client.post(
                "/api/v1/music/download", json={"source": "tx", "song_id": "1"}
            ).status_code
            == 502
        )
        assert (
            client.get("/api/v1/music/lyric", params={"source": "tx", "song_id": "1"}).status_code
            == 502
        )


def test_api_music_preview_streams_range_without_leaking_signed_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(_make_settings(tmp_path))
    secret_url = "http://cdn.test/song.mp3?vkey=SUPER_SECRET_VKEY"
    captured_req_headers: list[dict[str, str]] = []

    class _FakeStreamResponse:
        status = 206

        def __init__(self, payload: bytes) -> None:
            self._payload = payload
            self._offset = 0
            self.headers = {
                "Content-Type": "audio/mpeg",
                "Content-Length": str(len(payload)),
                "Content-Range": f"bytes 0-{len(payload) - 1}/1024",
                "Accept-Ranges": "bytes",
            }
            self.closed = False

        def read(self, size: int = -1) -> bytes:
            if self._offset >= len(self._payload):
                return b""
            if size < 0:
                chunk = self._payload[self._offset :]
            else:
                chunk = self._payload[self._offset : self._offset + size]
            self._offset += len(chunk)
            return chunk

        def close(self) -> None:
            self.closed = True

    def fake_urlopen(req: urllib.request.Request, timeout: float = 15.0) -> Any:
        if "/url?" in req.full_url:
            assert "quality=128k" in req.full_url
            return _json_response({"code": 200, "url": secret_url, "quality": "128k"})
        assert req.full_url == secret_url
        captured_req_headers.append(dict(req.header_items()))
        return _FakeStreamResponse(b"ID3PREVIEW")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    with TestClient(app) as client:
        # Missing song_id for LX source -> 422
        assert client.get("/api/v1/music/preview", params={"source": "tx"}).status_code == 422
        # Missing url for YouTube source -> 422
        assert (
            client.get("/api/v1/music/preview", params={"source": "youtube"}).status_code == 422
        )

        resp = client.get(
            "/api/v1/music/preview",
            params={"source": "tx", "song_id": "0039MnYb0qxYhV"},
            headers={"Range": "bytes=0-9"},
        )
        assert resp.status_code == 206
        assert resp.content == b"ID3PREVIEW"
        assert resp.headers["content-range"] == "bytes 0-9/1024"
        assert resp.headers["accept-ranges"] == "bytes"
        assert resp.headers["cache-control"] == "no-store"
        assert "SUPER_SECRET_VKEY" not in str(resp.headers)
        assert captured_req_headers[0].get("Range") == "bytes=0-9"
