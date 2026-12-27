"""Tests for Phase 1 worker pipeline, ChordPro sheet parsing, workbench APIs, and SPA hosting."""

from __future__ import annotations

import importlib.util
import io
import json
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rameau import main as main_module
from rameau import worker as worker_module
from rameau.config import Settings
from rameau.db import connect, init_db
from rameau.engines.chordino import ChordExtractionResult, ChordSegment
from rameau.engines.crepe_pitch import save_pitch_contour
from rameau.engines.key_align import KeyEstimate
from rameau.engines.quantizer import MelodyQuantizationResult, NoteEvent
from rameau.engines.vocal_sep import VocalSeparationResult
from rameau.main import create_app
from rameau.services.chord_sheet import (
    parse_chordpro_to_sheet,
    render_chordpro,
    render_html_sheet,
    render_text_sheet,
)
from rameau.services.jobs import enqueue_job, find_active_song_job, get_job
from rameau.services.music_search import DownloadedTrack
from rameau.services.songs import (
    create_audio_song,
    delete_song,
    get_asset,
    get_song_detail,
    update_song_status,
    upsert_asset,
)
from rameau.worker import Worker, default_handlers


def _make_settings(tmp_path: Path, *, frontend_dist_dir: Path | None = None) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        _env_file=None,
        data_dir=data_dir,
        db_path=data_dir / "rameau.db",
        models_dir=tmp_path / "models",
        frontend_dist_dir=frontend_dist_dir or (tmp_path / "frontend_dist"),
        cors_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    )


def _make_wav_bytes(*, sample_rate: int = 16000, duration_sec: float = 0.25) -> bytes:
    frame_count = int(sample_rate * duration_sec)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x01\x00" * frame_count)
    return buf.getvalue()


def _install_fake_audio_engines(
    monkeypatch: pytest.MonkeyPatch,
    *,
    calls: dict[str, Any] | None = None,
) -> dict[str, Any]:
    recorded = calls if calls is not None else {}
    recorded.setdefault("mdx_init", [])
    recorded.setdefault("crepe_init", [])
    recorded.setdefault("quantize_calls", [])

    def _fake_normalize(
        input_path: Path,
        output_wav_path: Path,
        *,
        sample_rate: int = 44100,
        channels: int = 1,
    ) -> Path:
        del input_path, sample_rate, channels
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        output_wav_path.write_bytes(_make_wav_bytes(sample_rate=44100, duration_sec=0.5))
        return output_wav_path

    class _FakeChordino:
        def extract_chords(self, audio_path: Path, *, duration_sec: float | None = None) -> ChordExtractionResult:
            del audio_path
            return ChordExtractionResult(
                segments=[
                    ChordSegment(0.0, 2.0, "C", 0.9),
                    ChordSegment(2.0, 4.0, "Am", 0.9),
                    ChordSegment(4.0, 6.0, "F", 0.9),
                    ChordSegment(6.0, 8.0, "G", 0.9),
                ],
                duration_sec=duration_sec or 8.0,
                engine="chordino",
            )

    class _FakeKeyAligner:
        def estimate_key(self, *, audio_path: Path | None = None, chords: Any = None) -> KeyEstimate:
            del audio_path, chords
            return KeyEstimate(key="C Major", confidence=0.95)

    class _FakeMdxSeparator:
        def __init__(
            self,
            *,
            model_path: Path | None = None,
            device: str = "CPU",
            intra_op_threads: int = 4,
        ) -> None:
            recorded["mdx_init"].append(
                {
                    "model_path": model_path,
                    "device": device,
                    "intra_op_threads": intra_op_threads,
                }
            )

        def separate(
            self,
            audio_path: Path,
            output_dir: Path,
            *,
            save_instrumental: bool = True,
        ) -> VocalSeparationResult:
            assert audio_path.is_file()
            output_dir.mkdir(parents=True, exist_ok=True)
            vocals_path = output_dir / "vocals.wav"
            vocals_path.write_bytes(_make_wav_bytes())
            inst_path: Path | None = None
            if save_instrumental:
                inst_path = output_dir / "instrumental.wav"
                inst_path.write_bytes(_make_wav_bytes())
            return VocalSeparationResult(
                vocals_path=vocals_path,
                instrumental_path=inst_path,
                duration_sec=8.0,
                sample_rate=44100,
                engine="mdx_vocal_sep",
                provider="CPUExecutionProvider",
                chunk_count=1,
            )

    class _FakeCrepeTracker:
        def __init__(
            self,
            *,
            model_path: Path | None = None,
            device: str = "CPU",
            intra_op_threads: int = 4,
        ) -> None:
            recorded["crepe_init"].append(
                {
                    "model_path": model_path,
                    "device": device,
                    "intra_op_threads": intra_op_threads,
                }
            )

        def extract_contour(
            self,
            audio_path: Path,
            *,
            backend: str = "auto",
        ) -> tuple[Any, str, str, float]:
            assert audio_path.is_file()
            assert backend == "auto"
            import numpy as np

            contour = np.array(
                [
                    [0.50, 261.63, 0.95],
                    [1.00, 329.63, 0.92],
                    [1.50, 392.00, 0.91],
                    [2.50, 0.0, 0.0],
                ],
                dtype=np.float32,
            )
            return contour, "crepe_onnx", "CPUExecutionProvider", 8.0

    def _fake_segment_pitch_contour(
        contour: Any,
        *,
        audio_path: Path | None = None,
        tempo_bpm: float | None = None,
        grid_subdivision: int = 16,
        detail_level: str = "clean",
        key_name: str | None = None,
        timed_chords: Sequence[Any] | None = None,
    ) -> MelodyQuantizationResult:
        del contour
        recorded["quantize_calls"].append(
            {
                "audio_path": audio_path,
                "tempo_bpm": tempo_bpm,
                "grid_subdivision": grid_subdivision,
                "detail_level": detail_level,
                "key_name": key_name,
                "timed_chords": timed_chords,
            }
        )
        notes = [
            NoteEvent(0.5, 1.0, 60, 60.05, 0.95, beats=1.0, start_beat=1.0),
            NoteEvent(1.0, 1.5, 64, 63.98, 0.92, beats=1.0, start_beat=2.0),
            NoteEvent(1.5, 2.0, 67, 67.01, 0.91, beats=1.0, start_beat=3.0),
        ]
        if detail_level == "detailed":
            notes.append(NoteEvent(2.0, 2.1, 69, 69.0, 0.85, beats=0.5, start_beat=4.0))
        return MelodyQuantizationResult(
            notes=notes,
            tempo_bpm=120.0,
            grid_subdivision=grid_subdivision,
            duration_sec=8.0,
            beat_offset_sec=0.25,
        )

    monkeypatch.setattr(worker_module, "normalize_to_wav", _fake_normalize)
    monkeypatch.setattr(worker_module, "ChordinoExtractor", _FakeChordino)
    monkeypatch.setattr(worker_module, "KeyAligner", _FakeKeyAligner)
    monkeypatch.setattr(worker_module, "MdxVocalSeparator", _FakeMdxSeparator)
    monkeypatch.setattr(worker_module, "CrepePitchTracker", _FakeCrepeTracker)
    monkeypatch.setattr(worker_module, "segment_pitch_contour", _fake_segment_pitch_contour)
    monkeypatch.setattr(main_module, "segment_pitch_contour", _fake_segment_pitch_contour)
    return recorded


def test_settings_defaults_for_workbench() -> None:
    cfg = Settings(_env_file=None)
    assert cfg.frontend_dist_dir == Path("../frontend/dist")
    assert cfg.cors_origins == ["http://localhost:5173", "http://127.0.0.1:5173"]
    assert "extract_vocals_and_melody" in default_handlers()


def test_worker_fast_mode_lx_download_and_lrc_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    settings.ensure_dirs()
    init_db(settings.db_path)

    recorded = _install_fake_audio_engines(monkeypatch)
    dl_calls: list[dict[str, Any]] = []

    def _fake_download_lx_track(
        source: str,
        song_id: str,
        *,
        settings: Settings,
        quality: str | None = None,
        filename_hint: str | None = None,
        fetch_lyric: bool = False,
    ) -> DownloadedTrack:
        dl_calls.append(
            {
                "source": source,
                "song_id": song_id,
                "fetch_lyric": fetch_lyric,
                "filename_hint": filename_hint,
            }
        )
        audio_file = settings.downloads_dir / f"{source}_{song_id}.mp3"
        audio_file.write_bytes(b"ID3fake-mp3-data")
        lyric_file = settings.downloads_dir / f"{source}_{song_id}.lrc"
        lyric_file.write_text("[00:00.50]Hello LX\n[00:04.00]Second line\n", encoding="utf-8")
        return DownloadedTrack(
            source=source,
            song_id=song_id,
            quality=quality or "320k",
            actual_quality="320k",
            file_path=audio_file,
            rel_path=f"downloads/{audio_file.name}",
            size_bytes=audio_file.stat().st_size,
            lyric_path=lyric_file,
            lyric_rel_path=f"downloads/{lyric_file.name}",
        )

    monkeypatch.setattr(worker_module, "download_lx_track", _fake_download_lx_track)

    song, job = create_audio_song(
        settings.db_path,
        title="LX Demo",
        artist="Tester",
        source_ref="lx://tx/0012345",
    )
    assert job["payload"]["extract_vocals"] is False

    worker = Worker(settings, worker_id="fast-worker")
    finished = worker.run_once()
    assert finished is not None
    assert finished["status"] == "completed", finished.get("error")
    assert finished["result"]["original_key"] == "C Major"
    assert "vocals_and_melody" not in finished["result"]

    assert dl_calls == [
        {
            "source": "tx",
            "song_id": "0012345",
            "fetch_lyric": True,
            "filename_hint": "LX Demo",
        }
    ]
    # Fast mode must NOT invoke heavy vocal separation or CREPE.
    assert recorded["mdx_init"] == []
    assert recorded["crepe_init"] == []

    song_dir = settings.songs_dir / song["id"]
    assert (song_dir / "source.mp3").is_file()
    assert (song_dir / "lyrics.lrc").read_text(encoding="utf-8").startswith("[00:00.50]Hello LX")
    assert get_asset(settings.db_path, song["id"], "lyrics_lrc") is not None
    assert get_asset(settings.db_path, song["id"], "chords_json") is not None
    assert get_asset(settings.db_path, song["id"], "stem_vocals") is None

    song_after = get_song_detail(settings.db_path, song["id"])
    assert song_after is not None
    assert song_after["status"] == "ready"
    assert song_after["original_key"] == "C Major"

    # Invalid lx:// source_ref fails analyze_audio and marks song failed.
    bad_song, _bad_job = create_audio_song(
        settings.db_path,
        title="Bad LX",
        artist=None,
        source_ref="lx://invalid_source/123",
    )
    bad_finished = worker.run_once()
    assert bad_finished is not None
    assert bad_finished["status"] == "failed"
    bad_after = get_song_detail(settings.db_path, bad_song["id"])
    assert bad_after is not None
    assert bad_after["status"] == "failed"


@pytest.mark.skipif(
    importlib.util.find_spec("numpy") is None,
    reason="numpy is required for vocal_pitch.npy serialization",
)
def test_worker_analyze_audio_chains_vocals_and_payload_lrc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    settings.ensure_dirs()
    init_db(settings.db_path)

    recorded = _install_fake_audio_engines(monkeypatch)
    local_audio = tmp_path / "input.wav"
    local_audio.write_bytes(_make_wav_bytes())

    song, job = create_audio_song(
        settings.db_path,
        title="Full Pipeline Song",
        artist="Artist",
        source_ref=str(local_audio),
        extract_vocals=True,
        lrc_text="[00:00.50]Line one\n",
    )
    assert job["payload"]["extract_vocals"] is True
    assert job["payload"]["lrc_text"] == "[00:00.50]Line one\n"

    worker = Worker(settings, worker_id="full-worker")
    finished = worker.run_once()
    assert finished is not None
    assert finished["status"] == "completed", finished.get("error")
    assert "vocals_and_melody" in finished["result"]

    assert len(recorded["mdx_init"]) == 1
    assert recorded["mdx_init"][0]["intra_op_threads"] == settings.onnx_intra_threads
    assert len(recorded["crepe_init"]) == 1
    assert recorded["crepe_init"][0]["intra_op_threads"] == settings.onnx_intra_threads
    assert recorded["quantize_calls"][0]["grid_subdivision"] == 16
    assert recorded["quantize_calls"][0]["detail_level"] == "clean"

    song_dir = settings.songs_dir / song["id"]
    assert (song_dir / "lyrics.lrc").read_text(encoding="utf-8") == "[00:00.50]Line one\n"
    assert (song_dir / "vocals.wav").is_file()
    assert (song_dir / "instrumental.wav").is_file()
    assert (song_dir / "vocal_pitch.npy").is_file()
    melody_data = json.loads((song_dir / "melody_notes.json").read_text(encoding="utf-8"))
    assert melody_data["tempo_bpm"] == 120.0
    assert melody_data["beat_offset_sec"] == 0.25
    assert melody_data["detail_level"] == "clean"
    assert melody_data["time_signature"] == "4/4"
    assert melody_data["pitch_engine"] == "crepe_onnx"
    assert len(melody_data["notes"]) == 3
    assert set(melody_data["notes"][0].keys()) == {
        "start_sec",
        "end_sec",
        "midi",
        "raw_midi",
        "confidence",
        "beats",
        "start_beat",
    }

    for asset_type in (
        "chords_json",
        "lyrics_lrc",
        "stem_vocals",
        "stem_instrumental",
        "vocal_pitch_npy",
        "melody_notes_json",
    ):
        assert get_asset(settings.db_path, song["id"], asset_type) is not None


@pytest.mark.skipif(
    importlib.util.find_spec("numpy") is None,
    reason="numpy is required for vocal_pitch.npy serialization",
)
def test_on_demand_extract_vocals_and_failure_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    settings.ensure_dirs()
    init_db(settings.db_path)

    recorded = _install_fake_audio_engines(monkeypatch)
    song, _analyze_job = create_audio_song(
        settings.db_path,
        title="Ready Song",
        artist="Singer",
        source_ref="/tmp/ignored.wav",
    )
    song_id = song["id"]
    song_dir = settings.songs_dir / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    source_wav = song_dir / "source.wav"
    source_wav.write_bytes(_make_wav_bytes())
    update_song_status(settings.db_path, song_id, status="ready", original_key="C Major")

    # Mark initial analyze_audio job completed so worker claims the enrichment job next.
    conn = connect(settings.db_path)
    try:
        conn.execute("UPDATE jobs SET status = 'completed' WHERE song_id = ?", (song_id,))
    finally:
        conn.close()

    # 1. Successful on-demand extract_vocals_and_melody job.
    enrichment_job = enqueue_job(
        settings.db_path,
        job_type="extract_vocals_and_melody",
        song_id=song_id,
    )
    assert find_active_song_job(settings.db_path, song_id, "extract_vocals_and_melody") is not None

    worker = Worker(settings, worker_id="enrich-worker")
    done_job = worker.run_once()
    assert done_job is not None
    assert done_job["id"] == enrichment_job["id"]
    assert done_job["status"] == "completed", done_job.get("error")
    assert done_job["progress"] == 100
    assert done_job["stage"] == "completed"
    assert done_job["result"]["note_count"] == 3
    assert done_job["result"]["tempo_bpm"] == 120.0
    assert done_job["result"]["pitch_engine"] == "crepe_onnx"
    assert recorded["quantize_calls"][0]["grid_subdivision"] == 16
    assert find_active_song_job(settings.db_path, song_id, "extract_vocals_and_melody") is None

    # 2. Failure in enrichment job MUST leave ready song status untouched.
    class _BrokenSeparator:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def separate(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("ONNX OOM")

    monkeypatch.setattr(worker_module, "MdxVocalSeparator", _BrokenSeparator)
    bad_enrich = enqueue_job(
        settings.db_path,
        job_type="extract_vocals_and_melody",
        song_id=song_id,
    )
    failed_enrich = worker.run_once()
    assert failed_enrich is not None
    assert failed_enrich["id"] == bad_enrich["id"]
    assert failed_enrich["status"] == "failed"
    assert "ONNX OOM" in (failed_enrich["error"] or "")

    song_after = get_song_detail(settings.db_path, song_id)
    assert song_after is not None
    assert song_after["status"] == "ready"


def test_parse_chordpro_to_sheet_directives_transposition_capo_and_renderers() -> None:
    chordpro = (
        "{title: 晴天}\n"
        "{artist: Jay Chou}\n"
        "{key: G Major}\n"
        "{c: Intro}\n"
        "[G] [Em7] [Cadd9] [D]\n"
        "{c: Verse 1}\n"
        "[G]故事的小[Em7]黄花 从[C]出生那年就[D]飘着\n"
        "{soc}\n"
        "[Em]刮风这天 我[C]试过握着你[G]手\n"
        "{eoc}\n"
    )
    sheet = parse_chordpro_to_sheet(chordpro, semitone_shift=2, capo=2)
    assert sheet.title == "晴天"
    assert sheet.artist == "Jay Chou"
    assert sheet.original_key == "G Major"
    assert sheet.target_key == "A Major"
    assert sheet.play_key == "G Major"
    assert sheet.capo == 2
    assert sheet.semitone_shift == 2
    assert sheet.key_signature is not None
    assert sheet.key_signature.count == 3
    assert sheet.key_signature.type == "sharp"
    assert len(sheet.capo_recommendations) == 8
    assert sheet.has_lyrics is True

    assert sheet.lines[0].kind == "instrumental"
    assert sheet.lines[0].label == "Intro"
    assert [ic.original_chord for ic in sheet.lines[0].chords] == ["G", "Em7", "Cadd9", "D"]
    # shift=+2, capo=2 -> net display shift 0 (play shapes stay in G)
    assert [ic.chord for ic in sheet.lines[0].chords] == ["G", "Em7", "Cadd9", "D"]

    assert sheet.lines[1].kind == "lyric"
    assert sheet.lines[1].label == "Verse 1"
    assert sheet.lines[1].text == "故事的小黄花 从出生那年就飘着"
    assert [(ic.char_index, ic.chord) for ic in sheet.lines[1].chords] == [
        (0, "G"),
        (4, "Em7"),
        (8, "C"),
        (13, "D"),
    ]

    assert sheet.lines[2].kind == "lyric"
    assert sheet.lines[2].label == "Chorus"

    # Without capo, shift=+2 transposes chords to A Major shapes
    sheet_no_capo = parse_chordpro_to_sheet(chordpro, semitone_shift=2, capo=0)
    assert [ic.chord for ic in sheet_no_capo.lines[0].chords] == ["A", "F#m7", "Dadd9", "E"]

    rendered_cho = render_chordpro(sheet_no_capo)
    assert "{title: 晴天}" in rendered_cho
    assert "{key: A Major}" in rendered_cho
    assert "{comment: Intro}" in rendered_cho
    assert "[A]故事的小[F#m7]黄花" in rendered_cho

    rendered_txt = render_text_sheet(sheet_no_capo)
    assert "Key: A Major" in rendered_txt

    rendered_html = render_html_sheet(sheet_no_capo)
    assert "晴天" in rendered_html
    assert "F#m7" in rendered_html


def test_workbench_apis_upload_extract_stems_sheet_lyrics_and_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    _install_fake_audio_engines(monkeypatch)

    with TestClient(app) as client:
        # 1. ChordPro song renders across all formats via GET /sheet
        cho_song = client.post(
            "/api/v1/songs/from-chordpro",
            json={
                "chordpro_text": "{t: Demo Chart}\n{a: Rameau}\n{k: C Major}\n[C]Hello [G]world\n"
            },
        ).json()
        cho_id = cho_song["id"]

        # ChordPro song has no local audio -> extract-vocals returns 409
        assert client.post(f"/api/v1/songs/{cho_id}/extract-vocals").status_code == 409

        cho_json = client.get(
            f"/api/v1/songs/{cho_id}/sheet",
            params={"semitone_shift": 2, "capo": 0, "format": "json"},
        )
        assert cho_json.status_code == 200
        cho_body = cho_json.json()
        assert cho_body["target_key"] == "D Major"
        assert [ic["chord"] for ic in cho_body["lines"][0]["chords"]] == ["D", "A"]

        assert (
            client.get(f"/api/v1/songs/{cho_id}/sheet", params={"format": "chordpro"}).status_code
            == 200
        )
        assert (
            client.get(f"/api/v1/songs/{cho_id}/sheet", params={"format": "text"}).status_code
            == 200
        )
        assert (
            client.get(f"/api/v1/songs/{cho_id}/sheet", params={"format": "html"}).status_code
            == 200
        )

        # 2. Upload audio with extract_vocals=false (Fast Mode default)
        up_resp = client.post(
            "/api/v1/songs/upload",
            files={"file": ("demo.wav", _make_wav_bytes(), "audio/wav")},
            data={"title": "Demo Track", "artist": "Band", "extract_vocals": "false"},
        )
        assert up_resp.status_code == 202
        song_id = up_resp.json()["song"]["id"]
        analyze_job_id = up_resp.json()["job"]["id"]
        assert up_resp.json()["job"]["payload"]["extract_vocals"] is False

        # Run worker in Fast Mode
        worker = Worker(settings, worker_id="api-worker")
        finished_analyze = worker.run_once()
        assert finished_analyze is not None and finished_analyze["id"] == analyze_job_id
        assert finished_analyze["status"] == "completed"

        # 3. Trigger on-demand extract-vocals (202) and verify deduplication
        assert client.post("/api/v1/songs/missing-song/extract-vocals").status_code == 404
        ext_resp_1 = client.post(f"/api/v1/songs/{song_id}/extract-vocals")
        assert ext_resp_1.status_code == 202
        ext_job_1 = ext_resp_1.json()
        assert ext_job_1["job_type"] == "extract_vocals_and_melody"
        assert ext_job_1["status"] == "queued"

        ext_resp_2 = client.post(f"/api/v1/songs/{song_id}/extract-vocals")
        assert ext_resp_2.status_code == 202
        assert ext_resp_2.json()["id"] == ext_job_1["id"]

        # Stems before extraction: mix works, vocals/instrumental return 404
        assert client.get(f"/api/v1/songs/{song_id}/stems/mix").status_code == 200
        assert client.get(f"/api/v1/songs/{song_id}/stems/vocals").status_code == 404
        assert client.get(f"/api/v1/songs/{song_id}/stems/instrumental").status_code == 404
        assert client.get(f"/api/v1/songs/{song_id}/stems/invalid").status_code == 422
        assert client.get("/api/v1/songs/missing/stems/mix").status_code == 404

        # Execute enrichment job
        finished_enrich = worker.run_once()
        assert finished_enrich is not None and finished_enrich["id"] == ext_job_1["id"]
        assert finished_enrich["status"] == "completed"

        # Stems after extraction (including Range request support -> 206)
        vocals_resp = client.get(f"/api/v1/songs/{song_id}/stems/vocals")
        assert vocals_resp.status_code == 200
        assert vocals_resp.content.startswith(b"RIFF")
        inst_range = client.get(
            f"/api/v1/songs/{song_id}/stems/instrumental",
            headers={"Range": "bytes=0-15"},
        )
        assert inst_range.status_code == 206
        assert len(inst_range.content) == 16

        # 4. PUT /lyrics updates lyrics.lrc + asset, and GET /sheet populates Jianpu automatically
        assert (
            client.put("/api/v1/songs/missing/lyrics", json={"lrc_text": "[00:00.00]x"}).status_code
            == 404
        )
        put_lrc = client.put(
            f"/api/v1/songs/{song_id}/lyrics",
            json={"lrc_text": "[00:00.50]Do Re Mi\n[00:03.00]Second line\n"},
        )
        assert put_lrc.status_code == 200
        assert put_lrc.json()["asset_type"] == "lyrics_lrc"
        assert (settings.songs_dir / song_id / "lyrics.lrc").is_file()

        sheet_resp = client.get(f"/api/v1/songs/{song_id}/sheet")
        assert sheet_resp.status_code == 200
        sheet_body = sheet_resp.json()
        assert sheet_body["has_lyrics"] is True
        assert sheet_body["has_jianpu"] is True
        assert sheet_body["jianpu_key_header"] == "1=C"
        assert sheet_body["tempo_bpm"] == 120.0
        assert sheet_body["beat_offset_sec"] == 0.25
        assert sheet_body["jianpu_detail_level"] == "clean"
        lyric_lines = [line for line in sheet_body["lines"] if line["kind"] == "lyric"]
        assert lyric_lines[0]["text"] == "Do Re Mi"
        assert lyric_lines[0]["jianpu_text"] is not None

        # 4b. POST /requantize switches clean <-> detailed synchronously from cached vocal_pitch_npy
        assert (
            client.post("/api/v1/songs/missing/requantize", json={"detail_level": "detailed"}).status_code
            == 404
        )
        assert (
            client.post(f"/api/v1/songs/{cho_id}/requantize", json={"detail_level": "detailed"}).status_code
            == 409
        )
        req_det = client.post(
            f"/api/v1/songs/{song_id}/requantize",
            json={"detail_level": "detailed"},
        )
        assert req_det.status_code == 200, req_det.text
        det_body = req_det.json()
        assert det_body["detail_level"] == "detailed"
        assert det_body["tempo_bpm"] == 120.0
        assert det_body["beat_offset_sec"] == 0.25
        assert det_body["note_count"] >= 3

        sheet_det = client.get(f"/api/v1/songs/{song_id}/sheet")
        assert sheet_det.status_code == 200
        assert sheet_det.json()["jianpu_detail_level"] == "detailed"

        req_clean = client.post(
            f"/api/v1/songs/{song_id}/requantize",
            params={"detail_level": "clean"},
        )
        assert req_clean.status_code == 200
        assert req_clean.json()["detail_level"] == "clean"
        assert req_clean.json()["note_count"] == 3
        assert det_body["note_count"] == 4

        # 5. from-audio accepts extract_vocals and lrc_text
        from_audio_resp = client.post(
            "/api/v1/songs/from-audio",
            json={
                "title": "From Audio Full",
                "source_ref": "lx://wy/998877",
                "extract_vocals": True,
                "lrc_text": "[00:01.00]Custom lyric",
            },
        )
        assert from_audio_resp.status_code == 202
        fa_job = from_audio_resp.json()["job"]
        assert fa_job["payload"]["extract_vocals"] is True
        assert fa_job["payload"]["lrc_text"] == "[00:01.00]Custom lyric"

        # 6. DELETE /songs/{song_id} removes DB record + cascades + deletes disk dir
        assert client.delete("/api/v1/songs/missing-song").status_code == 404
        del_resp = client.delete(f"/api/v1/songs/{song_id}")
        assert del_resp.status_code == 200
        assert del_resp.json() == {"deleted": song_id}
        assert not (settings.songs_dir / song_id).exists()
        assert client.get(f"/api/v1/songs/{song_id}").status_code == 404
        assert get_job(settings.db_path, analyze_job_id) is None
        assert get_job(settings.db_path, ext_job_1["id"]) is None
        assert delete_song(settings.db_path, song_id) is False


def test_spa_static_hosting_and_api_404_isolation(tmp_path: Path) -> None:
    dist_dir = tmp_path / "frontend" / "dist"
    (dist_dir / "assets").mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text("<!doctype html><html><body>Rameau SPA</body></html>")
    (dist_dir / "assets" / "app.js").write_text("console.log('rameau');")
    # Secret file outside dist_dir to verify path traversal protection.
    (tmp_path / "frontend" / "secret.txt").write_text("TOP_SECRET")

    settings = _make_settings(tmp_path, frontend_dist_dir=dist_dir)
    app = create_app(settings)

    with TestClient(app) as client:
        # Root & SPA client routes return index.html
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "Rameau SPA" in root_resp.text

        client_route = client.get("/songs/abc-123/workbench")
        assert client_route.status_code == 200
        assert "Rameau SPA" in client_route.text

        # Static file served
        js_resp = client.get("/assets/app.js")
        assert js_resp.status_code == 200
        assert "console.log('rameau');" in js_resp.text

        # Path traversal blocked (never leaks parent file)
        trav_resp = client.get("/%2e%2e/secret.txt")
        assert trav_resp.status_code == 404
        assert "TOP_SECRET" not in trav_resp.text

        # API routes still work and unknown /api/* returns 404 JSON (never index.html)
        health_resp = client.get("/api/v1/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        unknown_api = client.get("/api/v1/does-not-exist")
        assert unknown_api.status_code == 404
        assert unknown_api.json() == {"detail": "Not Found"}

        unknown_api_root = client.get("/api/anything")
        assert unknown_api_root.status_code == 404
        assert unknown_api_root.json() == {"detail": "Not Found"}


@pytest.mark.skipif(
    importlib.util.find_spec("numpy") is None,
    reason="numpy is required for vocal_pitch.npy serialization",
)
def test_requantize_endpoint_real_contour_clean_vs_detailed(tmp_path: Path) -> None:
    import numpy as np

    settings = _make_settings(tmp_path)
    settings.ensure_dirs()
    init_db(settings.db_path)
    app = create_app(settings)
    song, _job = create_audio_song(
        settings.db_path,
        title="Real Requantize",
        artist="Tester",
        source_ref="/tmp/real.wav",
    )
    sid = song["id"]
    sdir = settings.songs_dir / sid
    sdir.mkdir(parents=True, exist_ok=True)
    update_song_status(settings.db_path, sid, status="ready", original_key="C Major")

    # Build real contour: D4 (0.30s) -> D#4 passing blip (0.10s) -> E4 (0.30s)
    times = np.arange(80, dtype=np.float64) * 0.01
    midi_vals = np.zeros(80, dtype=np.float64)
    midi_vals[0:30] = 62.0
    midi_vals[30:40] = 63.0
    midi_vals[40:70] = 64.0
    freqs = np.where(midi_vals > 0.0, 440.0 * np.power(2.0, (midi_vals - 69.0) / 12.0), 0.0)
    confs = np.where(midi_vals > 0.0, 0.92, 0.0)
    contour = np.column_stack((times, freqs, confs)).astype(np.float32)

    save_pitch_contour(sdir / "vocal_pitch.npy", contour)
    upsert_asset(
        settings.db_path,
        song_id=sid,
        asset_type="vocal_pitch_npy",
        rel_path=f"songs/{sid}/vocal_pitch.npy",
        meta={"engine": "crepe_onnx"},
    )

    with TestClient(app) as client:
        res_clean = client.post(
            f"/api/v1/songs/{sid}/requantize",
            json={"detail_level": "clean"},
        )
        assert res_clean.status_code == 200, res_clean.text
        assert res_clean.json()["note_count"] == 2

        res_detailed = client.post(
            f"/api/v1/songs/{sid}/requantize",
            json={"detail_level": "detailed"},
        )
        assert res_detailed.status_code == 200, res_detailed.text
        assert res_detailed.json()["note_count"] == 3


@pytest.mark.skipif(
    importlib.util.find_spec("numpy") is None,
    reason="numpy is required for vocal_pitch.npy serialization",
)
def test_lyrics_offset_auto_estimation_and_patch_endpoint(tmp_path: Path) -> None:
    import numpy as np

    settings = _make_settings(tmp_path)
    settings.ensure_dirs()
    init_db(settings.db_path)
    app = create_app(settings)

    song, _job = create_audio_song(
        settings.db_path,
        title="Offset Auto Align",
        artist="Tester",
        source_ref="/tmp/offset_auto.wav",
    )
    sid = song["id"]
    sdir = settings.songs_dir / sid
    sdir.mkdir(parents=True, exist_ok=True)
    update_song_status(settings.db_path, sid, status="ready", original_key="C Major")

    (sdir / "chords.json").write_text(
        json.dumps(
            {
                "original_key": "C Major",
                "duration_sec": 18.0,
                "engine": "chordino",
                "tempo_bpm": 112.36,
                "beat_offset_sec": 1.904,
                "time_signature": "4/4",
                "chords": [
                    {"start_sec": 0.46, "end_sec": 2.32, "chord": "C"},
                    {"start_sec": 2.32, "end_sec": 6.60, "chord": "G7"},
                    {"start_sec": 6.60, "end_sec": 11.15, "chord": "G7"},
                    {"start_sec": 11.15, "end_sec": 18.0, "chord": "F6"},
                ],
            }
        ),
        encoding="utf-8",
    )
    upsert_asset(
        settings.db_path,
        song_id=sid,
        asset_type="chords_json",
        rel_path=f"songs/{sid}/chords.json",
    )

    # LRC is ~1.35s late compared to vocal activity (8.0..11.0s and 13.0..16.0s).
    (sdir / "lyrics.lrc").write_text(
        "[00:09.421]I am the music man\n[00:14.350]I come from down your way\n",
        encoding="utf-8",
    )
    upsert_asset(
        settings.db_path,
        song_id=sid,
        asset_type="lyrics_lrc",
        rel_path=f"songs/{sid}/lyrics.lrc",
        meta={"source": "lx_lyric"},
    )

    times = np.arange(1800, dtype=np.float32) * 0.01
    freqs = np.zeros_like(times)
    freqs[(times >= 8.0) & (times <= 11.0)] = 261.63
    freqs[(times >= 13.0) & (times <= 16.0)] = 293.66
    confs = np.where(freqs > 0.0, 0.94, 0.0).astype(np.float32)
    save_pitch_contour(sdir / "vocal_pitch.npy", np.column_stack((times, freqs, confs)))
    upsert_asset(
        settings.db_path,
        song_id=sid,
        asset_type="vocal_pitch_npy",
        rel_path=f"songs/{sid}/vocal_pitch.npy",
        meta={"engine": "crepe_onnx"},
    )

    with TestClient(app) as client:
        # 1. GET /sheet lazily auto-estimates LRC offset (when vocal_pitch_npy exists)
        #    and snaps chords.json beat_offset_sec (1.904 -> ~0.302).
        sheet_auto = client.get(f"/api/v1/songs/{sid}/sheet")
        assert sheet_auto.status_code == 200
        auto_body = sheet_auto.json()
        lrc_asset = get_asset(settings.db_path, sid, "lyrics_lrc")
        assert lrc_asset is not None
        assert lrc_asset["meta"]["lyric_offset_auto"] is True
        auto_offset = float(lrc_asset["meta"]["lyric_offset_sec"])
        assert -1.55 <= auto_offset <= -1.20
        assert auto_body["lyric_offset_sec"] == pytest.approx(auto_offset, abs=1e-4)
        assert auto_body["beat_offset_sec"] == pytest.approx(0.302, abs=0.01)
        lyric_lines = [line for line in auto_body["lines"] if line["kind"] == "lyric"]
        assert lyric_lines[0]["start_sec"] == pytest.approx(9.421 + auto_offset, abs=0.01)

        # 2. Reset lyric_offset meta and verify POST /requantize auto-estimates and persists it.
        upsert_asset(
            settings.db_path,
            song_id=sid,
            asset_type="lyrics_lrc",
            rel_path=f"songs/{sid}/lyrics.lrc",
            meta={"source": "lx_lyric"},
        )
        req_resp = client.post(
            f"/api/v1/songs/{sid}/requantize",
            json={"detail_level": "clean"},
        )
        assert req_resp.status_code == 200, req_resp.text
        lrc_req = get_asset(settings.db_path, sid, "lyrics_lrc")
        assert lrc_req is not None
        assert lrc_req["meta"]["lyric_offset_auto"] is True
        assert -1.55 <= float(lrc_req["meta"]["lyric_offset_sec"]) <= -1.20

        # 2. PATCH /lyrics-offset persists manual user adjustment and locks out auto overwrite.
        assert (
            client.patch(
                "/api/v1/songs/missing/lyrics-offset",
                json={"lyric_offset_sec": -1.6},
            ).status_code
            == 404
        )
        patch_resp = client.patch(
            f"/api/v1/songs/{sid}/lyrics-offset",
            json={"lyric_offset_sec": -1.6},
        )
        assert patch_resp.status_code == 200, patch_resp.text
        patch_meta = patch_resp.json()["meta"]
        assert patch_meta["lyric_offset_sec"] == -1.6
        assert patch_meta["lyric_offset_manual"] is True

        sheet_manual = client.get(f"/api/v1/songs/{sid}/sheet")
        assert sheet_manual.status_code == 200
        assert sheet_manual.json()["lyric_offset_sec"] == -1.6
        manual_lyrics = [
            line for line in sheet_manual.json()["lines"] if line["kind"] == "lyric"
        ]
        assert manual_lyrics[0]["start_sec"] == pytest.approx(9.421 - 1.6, abs=0.01)

        # Requantizing again must preserve the manual offset (-1.6).
        req_again = client.post(
            f"/api/v1/songs/{sid}/requantize",
            json={"detail_level": "detailed"},
        )
        assert req_again.status_code == 200
        lrc_after = get_asset(settings.db_path, sid, "lyrics_lrc")
        assert lrc_after is not None
        assert lrc_after["meta"]["lyric_offset_sec"] == -1.6
        assert lrc_after["meta"]["lyric_offset_manual"] is True

        # Query param override on GET /sheet overrides transiently without overwriting persisted meta.
        sheet_override = client.get(
            f"/api/v1/songs/{sid}/sheet",
            params={"lyric_offset_sec": 0.5},
        )
        assert sheet_override.status_code == 200
        assert sheet_override.json()["lyric_offset_sec"] == 0.5
        assert get_asset(settings.db_path, sid, "lyrics_lrc")["meta"]["lyric_offset_sec"] == -1.6  # type: ignore[index]

        # Song without lyrics returns 409 on PATCH /lyrics-offset.
        no_lrc_song, _ = create_audio_song(
            settings.db_path,
            title="No Lyrics",
            artist=None,
            source_ref="/tmp/nolrc.wav",
        )
        assert (
            client.patch(
                f"/api/v1/songs/{no_lrc_song['id']}/lyrics-offset",
                json={"lyric_offset_sec": 0.2},
            ).status_code
            == 409
        )
