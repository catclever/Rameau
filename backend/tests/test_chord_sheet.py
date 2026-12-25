"""Unit and API tests for capo recommendation, LRC parsing, alignment, and sheet renderers."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rameau.config import Settings
from rameau.engines.chordino import ChordSegment
from rameau.engines.quantizer import NoteEvent, align_bar_phase_to_chords
from rameau.main import create_app
from rameau.services.chord_sheet import (
    align_chords_and_lyrics,
    estimate_lrc_vocal_offset,
    parse_lrc,
    render_chordpro,
    render_html_sheet,
    render_text_sheet,
)
from rameau.services.music_theory import is_open_guitar_chord, recommend_capo
from rameau.services.songs import (
    create_audio_song,
    create_chordpro_song,
    update_song_status,
    upsert_asset,
)


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        data_dir=data_dir,
        db_path=data_dir / "rameau.db",
        cors_origins=["http://localhost:5173"],
    )


def test_recommend_capo_scores_open_chords_and_slash_chords() -> None:
    assert is_open_guitar_chord("C")
    assert is_open_guitar_chord("C/G")
    assert is_open_guitar_chord("Am7/G")
    assert is_open_guitar_chord("Dsus4")
    assert not is_open_guitar_chord("F")
    assert not is_open_guitar_chord("Eb")
    assert not is_open_guitar_chord("N")

    # Eb, Bb, Cm7, Ab: Capo 0 has 0 open chords; Capo 1 (D) and Capo 3 (C) have 75% open.
    recs = recommend_capo(["Eb", "Bb", "Cm7", "Ab", "N"], "Eb Major")
    assert len(recs) == 8
    by_capo = {rec.capo: rec for rec in recs}

    assert by_capo[0].open_chord_ratio == 0.0
    assert by_capo[0].barre_count == 4
    assert by_capo[0].play_key == "Eb Major"

    assert by_capo[1].play_key == "D Major"
    assert by_capo[1].open_chord_ratio == 0.75
    assert by_capo[1].barre_count == 1

    assert by_capo[3].play_key == "C Major"
    assert by_capo[3].open_chord_ratio == 0.75
    assert by_capo[3].barre_count == 1

    assert recs[0].capo in {1, 3}
    assert recs[0].score > by_capo[0].score

    # Progression Eb, Bb, Cm, Gm -> Capo 3 plays C, G, Am, Em (100% open, 0 barres).
    recs_all_open = recommend_capo(["Eb", "Bb", "Cm", "Gm"], "Eb Major")
    assert recs_all_open[0].capo == 3
    assert recs_all_open[0].play_key == "C Major"
    assert recs_all_open[0].open_chord_ratio == 1.0
    assert recs_all_open[0].barre_count == 0
    assert recs_all_open[0].score == round(100.0 - 3 * 1.5, 2)

    # Empty / N-only progression still returns 0..7 sorted by lower fret.
    empty_recs = recommend_capo(["N"], "C Major")
    assert len(empty_recs) == 8
    assert empty_recs[0].capo == 0
    assert empty_recs[0].open_chord_ratio == 0.0

    with pytest.raises(ValueError):
        recommend_capo(["C"], max_capo=-1)


def test_parse_lrc_headers_offset_multi_timestamps_and_credits() -> None:
    lrc = """\
[ti:Sunny Day]
[ar:Jay Chou]
[al:Ye Hui Mei]
[by:Rameau]
[offset:500]
[00:00.00]晴天 - 周杰伦
[00:01.00]词：周杰伦
[00:02.00]Composed by：Wilson Ng
[00:10.00][01:02.500]Chorus repeats twice
[00:14]Second verse line
"""
    headers, lines = parse_lrc(lrc)
    assert headers == {
        "ti": "Sunny Day",
        "ar": "Jay Chou",
        "al": "Ye Hui Mei",
        "by": "Rameau",
        "offset": "500",
    }

    # Chronological ordering with +0.5s offset applied.
    starts = [line.start_sec for line in lines]
    assert starts == sorted(starts)
    assert [line.text for line in lines] == [
        "晴天 - 周杰伦",
        "词：周杰伦",
        "Composed by：Wilson Ng",
        "Chorus repeats twice",
        "Second verse line",
        "Chorus repeats twice",
    ]

    assert lines[0].start_sec == 0.5
    assert lines[0].is_metadata is True
    assert lines[1].is_metadata is True
    assert lines[2].is_metadata is True
    assert lines[3].is_metadata is False
    assert lines[3].start_sec == 10.5
    assert lines[3].end_sec == 14.5
    assert lines[4].start_sec == 14.5
    assert lines[4].end_sec == 63.0
    assert lines[5].start_sec == 63.0
    assert lines[5].end_sec == 67.0  # start_sec + 4.0 fallback when duration_sec is None

    # Negative offset clamps timestamps at >= 0.0.
    _hdrs, neg_lines = parse_lrc("[offset:-2000]\n[00:01.00]Clamped line", duration_sec=12.0)
    assert len(neg_lines) == 1
    assert neg_lines[0].start_sec == 0.0
    assert neg_lines[0].end_sec == 12.0


def test_align_musical_snap_vs_pickup_and_word_boundary() -> None:
    # 1. Rudolph case: chord C starts 0.085s after lyric start (<= 0.12s) -> snaps to index 0.
    rudolph_chords = [
        ChordSegment(0.0, 22.848, "N"),
        ChordSegment(22.848, 26.600, "C"),
        ChordSegment(26.600, 30.000, "G7"),
    ]
    rudolph_lrc = "[00:22.763]Rudolph the Red-Nosed Reindeer\n[00:26.600]Had a very shiny nose\n"
    rudolph_sheet = align_chords_and_lyrics(
        rudolph_chords,
        rudolph_lrc,
        title="Rudolph",
        original_key="C Major",
    )
    assert rudolph_sheet.has_lyrics is True
    assert len(rudolph_sheet.lines) == 2
    line0 = rudolph_sheet.lines[0]
    assert line0.kind == "lyric"
    assert len(line0.chords) == 1
    assert line0.chords[0].char_index == 0
    assert line0.chords[0].chord == "C"
    assert "[C]Rudolph the Red-Nosed Reindeer" in render_chordpro(rudolph_sheet)

    # 2. Pickup case: N until 1.207s (+0.526s > 0.12s) -> NO chord at index 0, word boundary intact.
    pickup_chords = [
        ChordSegment(0.0, 1.207, "N"),
        ChordSegment(1.207, 4.0, "F"),
    ]
    pickup_lrc = "[00:00.681]You know Dasher and Dancer\n[00:02.400]Prancer and Vixen\n"
    pickup_sheet = align_chords_and_lyrics(
        pickup_chords,
        pickup_lrc,
        title="Rudolph Intro",
        original_key="F Major",
    )
    first_line = pickup_sheet.lines[0]
    assert len(first_line.chords) == 1
    assert first_line.chords[0].chord == "F"
    assert first_line.chords[0].char_index > 0

    cpro = render_chordpro(pickup_sheet)
    lyric_rendered = next(row for row in cpro.splitlines() if "Dasher" in row)
    assert not lyric_rendered.startswith("[F]")
    assert "[F]Dasher" in lyric_rendered
    assert "Da[F]sher" not in lyric_rendered

    # 3. Verify glitch chords (< 0.15s) are filtered and identical neighbors coalesce.
    glitch_chords = [
        {"start_sec": 0.0, "end_sec": 2.0, "chord": "C"},
        {"start_sec": 2.0, "end_sec": 2.08, "chord": "F#dim"},  # 0.08s glitch
        {"start_sec": 2.08, "end_sec": 5.0, "chord": "C"},
    ]
    glitch_sheet = align_chords_and_lyrics(
        glitch_chords,
        "[00:00.00]Sustained C chord line",
        title="Glitch Test",
        original_key="C Major",
    )
    assert [ic.chord for ic in glitch_sheet.lines[0].chords] == ["C"]


def test_align_intro_interlude_outro_and_no_lyrics_fallback() -> None:
    chords = [
        ChordSegment(0.0, 2.0, "Bbm"),
        ChordSegment(2.0, 4.0, "Eb7"),
        ChordSegment(4.0, 6.0, "Bbm"),
        ChordSegment(6.0, 8.0, "Eb6"),
        # Sung line 1: 8.0 -> 12.0
        ChordSegment(8.0, 10.0, "Bbm"),
        ChordSegment(10.0, 12.0, "F7"),
        # Interlude gap: 12.0 -> 20.0 (8s >= 4s, 3 chords)
        ChordSegment(12.5, 15.0, "Gb"),
        ChordSegment(15.0, 17.5, "Ab"),
        ChordSegment(17.5, 19.5, "Bbm"),
        # Sung line 2: 20.0 -> 24.0
        ChordSegment(20.0, 24.0, "Bbm"),
        # Outro after 24.0
        ChordSegment(24.5, 27.0, "Eb7"),
        ChordSegment(27.0, 30.0, "Bbm"),
    ]
    lrc = """\
[00:08.00]First sung line
[00:12.00]
[00:20.00]Final sung line
[00:24.00]
"""
    sheet = align_chords_and_lyrics(
        chords,
        lrc,
        title="Sections Demo",
        original_key="Bb Minor",
        duration_sec=30.0,
    )
    kinds_and_labels = [(line.kind, line.label) for line in sheet.lines]
    assert kinds_and_labels == [
        ("instrumental", "Intro"),
        ("lyric", None),
        ("instrumental", "Interlude"),
        ("lyric", None),
        ("instrumental", "Outro"),
    ]
    assert [ic.chord for ic in sheet.lines[0].chords] == ["Bbm", "Eb7", "Bbm", "Eb6"]
    assert [ic.chord for ic in sheet.lines[2].chords] == ["Gb", "Ab", "Bbm"]
    assert [ic.chord for ic in sheet.lines[4].chords] == ["Eb7", "Bbm"]

    # No-lyric fallback groups non-N chords into 4-chord rows.
    no_lyric_sheet = align_chords_and_lyrics(
        [
            ChordSegment(0.0, 1.0, "N"),
            ChordSegment(1.0, 2.0, "C"),
            ChordSegment(2.0, 3.0, "G"),
            ChordSegment(3.0, 4.0, "Am"),
            ChordSegment(4.0, 5.0, "F"),
            ChordSegment(5.0, 6.0, "Dm"),
            ChordSegment(6.0, 7.0, "G7"),
        ],
        lrc_text=None,
        title="Instrumental Jam",
        original_key="C Major",
    )
    assert no_lyric_sheet.has_lyrics is False
    assert len(no_lyric_sheet.lines) == 2
    assert no_lyric_sheet.lines[0].kind == "instrumental"
    assert no_lyric_sheet.lines[0].label == "Bars 1-4"
    assert [c.chord for c in no_lyric_sheet.lines[0].chords] == ["C", "G", "Am", "F"]
    assert no_lyric_sheet.lines[1].label == "Bars 5-6"
    assert [c.chord for c in no_lyric_sheet.lines[1].chords] == ["Dm", "G7"]


def test_render_chordpro_and_text_sheet_with_cjk_alignment() -> None:
    chords = [
        ChordSegment(0.0, 2.0, "G"),
        ChordSegment(2.0, 4.0, "Em"),
        ChordSegment(4.0, 6.0, "C"),
        ChordSegment(6.0, 8.0, "D"),
        ChordSegment(8.0, 10.0, "G"),
        ChordSegment(10.0, 12.0, "Em"),
    ]
    lrc = "[00:08.00]故事的小黄花\n"
    sheet = align_chords_and_lyrics(
        chords,
        lrc,
        title="晴天",
        artist="周杰伦",
        original_key="G Major",
        capo=2,
        duration_sec=12.0,
    )
    assert sheet.target_key == "G Major"
    assert sheet.play_key == "F Major"

    cpro = render_chordpro(sheet)
    assert "{title: 晴天}" in cpro
    assert "{artist: 周杰伦}" in cpro
    assert "{key: G Major}" in cpro
    assert "{capo: 2}" in cpro
    assert "{comment: Intro}" in cpro
    # Capo 2 from G Major -> play in F Major (G->F, Em->Dm, C->Bb, D->C).
    assert "[F] [Dm] [Bb] [C]" in cpro
    assert "[F]故事的[Dm]小黄花" in cpro

    txt = render_text_sheet(sheet)
    txt_lines = txt.splitlines()
    assert "晴天 - 周杰伦" in txt_lines[0]
    assert "Key: G Major (1 sharp: F#)" in txt
    assert "Capo: 2 (Play in F Major)" in txt
    assert "[Intro] | F | Dm | Bb | C |" in txt

    lyric_idx = txt_lines.index("故事的小黄花")
    chord_row = txt_lines[lyric_idx - 1]
    # "故事的" = 3 CJK double-width chars -> visual column 6 -> "F     Dm"
    assert chord_row == "F     Dm"


def test_render_html_sheet_theme_controls_and_xss_escaping(tmp_path: Path) -> None:
    malicious_title = 'Test <script>alert("xss")</script> Song'
    malicious_lrc = '[00:00.00]Hello </script><img src=x onerror=alert(1)> world\n'
    sheet = align_chords_and_lyrics(
        [
            ChordSegment(0.0, 2.0, "Eb"),
            ChordSegment(2.0, 4.0, "Bb"),
        ],
        malicious_lrc,
        title=malicious_title,
        artist="A & B <Band>",
        original_key="Eb Major",
    )

    html_doc = render_html_sheet(sheet)
    assert "<!DOCTYPE html>" in html_doc
    assert "#722F37" in html_doc
    assert "#2F6E62" in html_doc
    assert "#FAF7F2" in html_doc
    assert "@media print" in html_doc
    assert 'id="btn-shift-down"' in html_doc
    assert 'id="btn-shift-up"' in html_doc
    assert 'id="capo-select"' in html_doc
    assert 'id="instrument-select"' in html_doc
    assert 'id="voicing-strip"' in html_doc
    assert 'id="voicing-popover"' in html_doc
    assert "Chords in This Song" in html_doc
    assert "renderFretboardSvg" in html_doc
    assert "renderPianoSvg" in html_doc
    assert "is-active-voicing" in html_doc
    assert 'id="btn-copy-cpro"' in html_doc
    assert 'id="btn-print"' in html_doc
    assert '<audio id="rameau-audio"' not in html_doc

    # Untrusted HTML tags must never appear unescaped in the rendered HTML body.
    html_body = html_doc.split('<script type="application/json"', 1)[0]
    assert '<script>alert("xss")</script>' not in html_body
    assert "<img src=x onerror=alert(1)>" not in html_body
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_body
    assert "&lt;/script&gt;&lt;img" in html_body

    # Embedded JSON script tag must escape </ as <\/ safely and parse as valid JSON.
    match = re.search(
        r'<script type="application/json" id="rameau-sheet-data">(.*?)</script>',
        html_doc,
        re.DOTALL,
    )
    assert match is not None
    raw_json_chunk = match.group(1)
    assert "</script>" not in raw_json_chunk
    assert "<\\/script>" in raw_json_chunk
    parsed = json.loads(raw_json_chunk)
    assert parsed["title"] == malicious_title
    assert parsed["original_key"] == "Eb Major"

    # Inline interactive JS must pass Node syntax checking when node is available.
    js_match = re.search(r"<script>\n(.*?)</script>", html_doc, re.DOTALL)
    assert js_match is not None
    node_bin = shutil.which("node")
    if node_bin is not None:
        js_file = tmp_path / "sheet_inline.js"
        js_file.write_text(js_match.group(1), encoding="utf-8")
        proc = subprocess.run(
            [node_bin, "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


def test_render_html_sheet_with_audio_sync_and_unsafe_scheme_filtering() -> None:
    sheet = align_chords_and_lyrics(
        [
            ChordSegment(0.0, 2.0, "C"),
            ChordSegment(2.0, 4.0, "G"),
            ChordSegment(4.0, 8.0, "Am"),
        ],
        "[00:04.00]Sing along with the audio\n",
        title="Playalong Demo",
        original_key="C Major",
        duration_sec=8.0,
    )

    html_with_audio = render_html_sheet(sheet, audio_src="./song.mp3")
    assert '<audio id="rameau-audio" controls preload="metadata" src="./song.mp3"></audio>' in (
        html_with_audio
    )
    assert 'id="now-chord-pill"' in html_with_audio
    assert 'id="chk-autoscroll"' in html_with_audio
    assert 'class="page has-audio"' in html_with_audio
    assert 'data-start="0.000" data-end="4.000"' in html_with_audio
    assert 'data-start="4.000" data-end="8.000"' in html_with_audio
    assert 'data-ts="4.000"' in html_with_audio
    assert "timeupdate" in html_with_audio
    assert "is-active-line" in html_with_audio
    assert "is-active-chord" in html_with_audio
    assert "scrollIntoView" in html_with_audio

    # Safe URL forms are accepted.
    for safe_url in (
        "https://cdn.example.com/track.mp3",
        "http://localhost:8000/track.mp3",
        "/api/v1/songs/123/audio",
        "../audio/track.mp3",
        "track.mp3",
    ):
        rendered = render_html_sheet(sheet, audio_src=safe_url)
        assert f'src="{safe_url}"' in rendered

    # Unsafe schemes must be rejected and omit the audio player completely.
    for unsafe_url in (
        "javascript:alert(1)",
        "  JavaScript:void(0)",
        "data:audio/mpeg;base64,AAAA",
        "vbscript:msgbox(1)",
        "//evil.example.com/track.mp3",
    ):
        rendered = render_html_sheet(sheet, audio_src=unsafe_url)
        assert '<audio id="rameau-audio"' not in rendered
        assert "javascript:" not in rendered.lower()


def test_sheets_align_api_all_formats(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    base_payload = {
        "title": "Let It Be",
        "artist": "The Beatles",
        "original_key": "C Major",
        "semitone_shift": 3,
        "capo": 3,
        "lrc_text": "[00:00.00]When I find myself in times of trouble\n",
        "chords": [
            {"start_sec": 0.0, "end_sec": 2.0, "chord": "C"},
            {"start_sec": 2.0, "end_sec": 4.0, "chord": "G"},
        ],
    }

    with TestClient(app) as client:
        # 1. JSON format
        resp_json = client.post("/api/v1/sheets/align", json={**base_payload, "format": "json"})
        assert resp_json.status_code == 200
        body = resp_json.json()
        assert body["title"] == "Let It Be"
        assert body["original_key"] == "C Major"
        assert body["target_key"] == "Eb Major"
        assert body["capo"] == 3
        assert body["play_key"] == "C Major"
        assert body["key_signature"] == {
            "count": 3,
            "type": "flat",
            "accidentals": ["Bb", "Eb", "Ab"],
        }
        assert body["has_lyrics"] is True
        assert [c["chord"] for c in body["lines"][0]["chords"]] == ["C", "G"]
        assert len(body["capo_recommendations"]) == 8

        # 2. ChordPro format
        resp_cpro = client.post(
            "/api/v1/sheets/align", json={**base_payload, "format": "chordpro"}
        )
        assert resp_cpro.status_code == 200
        assert "text/plain" in resp_cpro.headers["content-type"]
        assert "{title: Let It Be}" in resp_cpro.text
        assert "{key: Eb Major}" in resp_cpro.text
        assert "{capo: 3}" in resp_cpro.text

        # 3. Text format
        resp_txt = client.post("/api/v1/sheets/align", json={**base_payload, "format": "text"})
        assert resp_txt.status_code == 200
        assert "text/plain" in resp_txt.headers["content-type"]
        assert "Let It Be - The Beatles" in resp_txt.text
        assert "Capo: 3 (Play in C Major)" in resp_txt.text

        # 4. HTML format (with optional audio_src)
        resp_html = client.post(
            "/api/v1/sheets/align",
            json={**base_payload, "format": "html", "audio_src": "./demo.mp3"},
        )
        assert resp_html.status_code == 200
        assert "text/html" in resp_html.headers["content-type"]
        assert "<!DOCTYPE html>" in resp_html.text
        assert "#722F37" in resp_html.text
        assert '<audio id="rameau-audio"' in resp_html.text
        assert 'src="./demo.mp3"' in resp_html.text


def test_get_song_sheet_api_statuses_and_formats(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)

    with TestClient(app) as client:
        # 404 for unknown song
        assert client.get("/api/v1/songs/missing-id/sheet").status_code == 404

        # 409 for pending song without chords_json
        song, _job = create_audio_song(
            settings.db_path,
            title="Sunny Day",
            artist="Jay Chou",
            source_ref="/tmp/sunny.wav",
        )
        song_id = song["id"]
        assert client.get(f"/api/v1/songs/{song_id}/sheet").status_code == 409

        # Write chords.json asset (no lyrics yet)
        song_dir = settings.songs_dir / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        (song_dir / "chords.json").write_text(
            json.dumps(
                {
                    "original_key": "G Major",
                    "duration_sec": 8.0,
                    "engine": "chordino",
                    "chords": [
                        {"start_sec": 0.0, "end_sec": 2.0, "chord": "G"},
                        {"start_sec": 2.0, "end_sec": 4.0, "chord": "Em"},
                        {"start_sec": 4.0, "end_sec": 6.0, "chord": "C"},
                        {"start_sec": 6.0, "end_sec": 8.0, "chord": "D"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        upsert_asset(
            settings.db_path,
            song_id=song_id,
            asset_type="chords_json",
            rel_path=f"songs/{song_id}/chords.json",
        )
        update_song_status(settings.db_path, song_id, status="ready", original_key="G Major")

        # 200 without lyrics -> instrumental fallback
        resp_no_lrc = client.get(f"/api/v1/songs/{song_id}/sheet")
        assert resp_no_lrc.status_code == 200
        body_no_lrc = resp_no_lrc.json()
        assert body_no_lrc["has_lyrics"] is False
        assert body_no_lrc["lines"][0]["kind"] == "instrumental"

        # Add optional lyrics_lrc asset
        (song_dir / "lyrics.lrc").write_text(
            "[00:00.00]故事的小黄花\n[00:04.00]从出生那年就飘着\n",
            encoding="utf-8",
        )
        upsert_asset(
            settings.db_path,
            song_id=song_id,
            asset_type="lyrics_lrc",
            rel_path=f"songs/{song_id}/lyrics.lrc",
        )

        # 200 JSON with lyrics + transposition + capo
        resp_json = client.get(
            f"/api/v1/songs/{song_id}/sheet",
            params={"semitone_shift": 2, "capo": 2, "format": "json"},
        )
        assert resp_json.status_code == 200
        body = resp_json.json()
        assert body["has_lyrics"] is True
        assert body["original_key"] == "G Major"
        assert body["target_key"] == "A Major"
        assert body["play_key"] == "G Major"
        assert body["lines"][0]["text"] == "故事的小黄花"

        # 200 ChordPro, Text, HTML
        resp_cpro = client.get(f"/api/v1/songs/{song_id}/sheet", params={"format": "chordpro"})
        assert resp_cpro.status_code == 200
        assert "{title: Sunny Day}" in resp_cpro.text

        resp_text = client.get(f"/api/v1/songs/{song_id}/sheet", params={"format": "text"})
        assert resp_text.status_code == 200
        assert "故事的小黄花" in resp_text.text

        resp_html = client.get(f"/api/v1/songs/{song_id}/sheet", params={"format": "html"})
        assert resp_html.status_code == 200
        assert "<!DOCTYPE html>" in resp_html.text
        assert "故事的小黄花" in resp_html.text


def test_get_song_audio_and_sheet_auto_links_audio(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    fake_mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00rameau-demo-mp3-payload"

    with TestClient(app) as client:
        # 404 for unknown song
        assert client.get("/api/v1/songs/does-not-exist/audio").status_code == 404

        # 404 for ChordPro-only song (no audio file)
        cpro_song = create_chordpro_song(
            settings.db_path,
            title="Acoustic Chart",
            artist=None,
            original_key="C Major",
            chordpro_text="{title: Acoustic Chart}\n[C]Hello [G]world\n",
        )
        assert client.get(f"/api/v1/songs/{cpro_song['id']}/audio").status_code == 404

        # Upload MP3 song -> GET /audio serves exact bytes with audio/mpeg
        upload_resp = client.post(
            "/api/v1/songs/upload",
            files={"file": ("playalong.mp3", fake_mp3_bytes, "audio/mpeg")},
            data={"title": "Playalong Song", "artist": "Rameau"},
        )
        assert upload_resp.status_code == 202
        song_id = upload_resp.json()["song"]["id"]

        audio_resp = client.get(f"/api/v1/songs/{song_id}/audio")
        assert audio_resp.status_code == 200
        assert audio_resp.content == fake_mp3_bytes
        assert "audio/mpeg" in audio_resp.headers["content-type"]

        # Attach chords.json -> GET /sheet?format=html auto-links /api/v1/songs/{id}/audio
        song_dir = settings.songs_dir / song_id
        (song_dir / "chords.json").write_text(
            json.dumps(
                {
                    "original_key": "C Major",
                    "duration_sec": 6.0,
                    "engine": "chordino",
                    "chords": [
                        {"start_sec": 0.0, "end_sec": 3.0, "chord": "C"},
                        {"start_sec": 3.0, "end_sec": 6.0, "chord": "G"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        upsert_asset(
            settings.db_path,
            song_id=song_id,
            asset_type="chords_json",
            rel_path=f"songs/{song_id}/chords.json",
        )
        update_song_status(settings.db_path, song_id, status="ready", original_key="C Major")

        sheet_html = client.get(f"/api/v1/songs/{song_id}/sheet", params={"format": "html"})
        assert sheet_html.status_code == 200
        assert '<audio id="rameau-audio"' in sheet_html.text
        assert f'src="/api/v1/songs/{song_id}/audio"' in sheet_html.text

        # Fallback via normalized_wav asset when source_ref is a remote URL
        remote_song, _job = create_audio_song(
            settings.db_path,
            title="Remote Track",
            artist=None,
            source_ref="https://example.com/watch?v=demo",
        )
        remote_id = remote_song["id"]
        remote_dir = settings.songs_dir / remote_id
        remote_dir.mkdir(parents=True, exist_ok=True)
        wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt "
        (remote_dir / "normalized.wav").write_bytes(wav_bytes)
        upsert_asset(
            settings.db_path,
            song_id=remote_id,
            asset_type="normalized_wav",
            rel_path=f"songs/{remote_id}/normalized.wav",
        )

        wav_resp = client.get(f"/api/v1/songs/{remote_id}/audio")
        assert wav_resp.status_code == 200
        assert wav_resp.content == wav_bytes
        assert "audio/wav" in wav_resp.headers["content-type"]


def test_barlines_and_trailing_interlude_splitting_with_chords_beat_metadata(
    tmp_path: Path,
) -> None:
    # 1. Direct align_chords_and_lyrics check:
    #    Line 1: [0.0, 6.0] (2.0s sung + 4.0s trailing instrumental) -> splits at 2.45s!
    #    Line 2: [6.0, 10.0] (sung up to 9.5s) -> stays intact.
    chords = [
        ChordSegment(0.0, 2.0, "C"),
        ChordSegment(2.0, 4.0, "Am"),
        ChordSegment(4.0, 6.0, "F"),
        ChordSegment(6.0, 8.0, "G"),
        ChordSegment(8.0, 10.0, "C"),
    ]
    lrc = "[00:00.00]故事的小黄花\n[00:06.00]从出生那年就飘着\n"
    melody = [
        NoteEvent(0.1, 1.0, 60, 60.0, 0.95, beats=2.0),
        NoteEvent(1.0, 2.0, 64, 64.0, 0.95, beats=2.0),  # last note ends 4.0s before 6.0s!
        NoteEvent(6.1, 7.5, 67, 67.0, 0.95, beats=3.0),
        NoteEvent(7.5, 9.5, 60, 60.0, 0.95, beats=4.0),
    ]
    sheet = align_chords_and_lyrics(
        chords,
        lrc,
        title="Trailing Split Demo",
        original_key="C Major",
        melody_notes=melody,
        tempo_bpm=120.0,
        beat_offset_sec=0.0,
        time_signature="4/4",
        jianpu_detail_level="clean",
        duration_sec=10.0,
    )
    assert sheet.tempo_bpm == 120.0
    assert sheet.time_signature == "4/4"
    assert sheet.beat_offset_sec == 0.0
    assert sheet.jianpu_detail_level == "clean"

    # Line 0 trimmed to 2.0 + 0.45 = 2.45; trailing Interlude covers [2.45, 6.0]
    assert len(sheet.lines) == 3
    assert sheet.lines[0].kind == "lyric"
    assert sheet.lines[0].end_sec == pytest.approx(2.45, abs=1e-3)
    assert [ic.chord for ic in sheet.lines[0].chords] == ["C", "Am"]

    assert sheet.lines[1].kind == "instrumental"
    assert sheet.lines[1].label == "Interlude"
    assert sheet.lines[1].start_sec == pytest.approx(2.45, abs=1e-3)
    assert sheet.lines[1].end_sec == pytest.approx(6.0, abs=1e-3)
    assert [ic.chord for ic in sheet.lines[1].chords] == ["Am", "F"]

    # Barlines at 120 BPM (4/4 -> bar_sec = 2.0s): 0.0 (M1), 2.0 (M2), 4.0 (M3), 6.0 (M4), 8.0 (M5), 10.0 (M6)
    assert [(b.time_sec, b.bar_number) for b in sheet.lines[0].barlines] == [
        (0.0, 1),
        (2.0, 2),
    ]
    assert [(b.time_sec, b.bar_number) for b in sheet.lines[1].barlines] == [
        (4.0, 3),
        (6.0, 4),
    ]
    assert [(b.time_sec, b.bar_number) for b in sheet.lines[2].barlines] == [
        (6.0, 4),
        (8.0, 5),
        (10.0, 6),
    ]

    # 2. Fast-mode GET /sheet wires tempo_bpm & beat_offset_sec from chords.json even without melody_notes.json
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        song, _job = create_audio_song(
            settings.db_path,
            title="Fast Beat Song",
            artist="Tester",
            source_ref="/tmp/fast.wav",
        )
        sid = song["id"]
        sdir = settings.songs_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "chords.json").write_text(
            json.dumps(
                {
                    "original_key": "C Major",
                    "duration_sec": 8.0,
                    "engine": "chordino",
                    "tempo_bpm": 120.0,
                    "beat_offset_sec": 0.5,
                    "time_signature": "4/4",
                    "chords": [
                        {"start_sec": 0.5, "end_sec": 4.5, "chord": "C"},
                        {"start_sec": 4.5, "end_sec": 8.0, "chord": "G"},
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
        (sdir / "lyrics.lrc").write_text("[00:00.50]Line one\n[00:04.50]Line two\n", encoding="utf-8")
        upsert_asset(
            settings.db_path,
            song_id=sid,
            asset_type="lyrics_lrc",
            rel_path=f"songs/{sid}/lyrics.lrc",
        )
        update_song_status(settings.db_path, sid, status="ready", original_key="C Major")

        resp = client.get(f"/api/v1/songs/{sid}/sheet")
        assert resp.status_code == 200
        body = resp.json()
        assert body["tempo_bpm"] == 120.0
        assert body["beat_offset_sec"] == 0.5
        assert body["time_signature"] == "4/4"
        assert body["has_jianpu"] is False
        assert body["lines"][0]["barlines"] == [
            {"time_sec": 0.5, "bar_number": 1},
            {"time_sec": 2.5, "bar_number": 2},
            {"time_sec": 4.5, "bar_number": 3},
        ]


def test_align_bar_phase_to_chords_snaps_bar2_back_to_bar1() -> None:
    # Live song case: librosa beat_track picked Bar 2 (1.904s) at ~112.36 BPM (bar_sec ≈ 2.136s),
    # while Chordino chord changes sit cleanly on 0.302s + k * 2.136s.
    chords = [
        ChordSegment(0.00, 0.46, "N"),
        ChordSegment(0.46, 2.32, "C"),
        ChordSegment(2.32, 6.60, "G7"),
        ChordSegment(6.60, 11.15, "G7"),
        ChordSegment(11.15, 17.28, "F6"),
        ChordSegment(17.28, 21.64, "C"),
        ChordSegment(21.64, 25.91, "G7"),
        ChordSegment(25.91, 30.00, "G7"),
    ]
    aligned = align_bar_phase_to_chords(112.36, 1.904, chords, beats_per_bar=4)
    assert aligned == pytest.approx(0.302, abs=0.01)

    # Empty or N-only chords preserve raw_beat_offset_sec % bar_sec.
    bar_sec = 4.0 * 60.0 / 112.36
    assert align_bar_phase_to_chords(112.36, 1.904, []) == pytest.approx(1.904 % bar_sec, abs=1e-4)
    assert align_bar_phase_to_chords(
        112.36, 1.904, [ChordSegment(0.0, 5.0, "N")]
    ) == pytest.approx(1.904 % bar_sec, abs=1e-4)

    # align_chords_and_lyrics applies downbeat phase alignment so M5 lands ~8.85s.
    # When the first chord starts at <= 0.302s, M1..M4 all appear inside the 4-bar Intro.
    lrc = "[00:08.07]I am the music man\n[00:13.00]I come from down your way\n"
    intro_aligned_chords = [ChordSegment(0.28, 2.32, "C"), *chords[2:]]
    sheet = align_chords_and_lyrics(
        intro_aligned_chords,
        lrc,
        title="Music Man",
        original_key="C Major",
        tempo_bpm=112.36,
        beat_offset_sec=1.904,
        time_signature="4/4",
        duration_sec=30.0,
    )
    assert sheet.beat_offset_sec == pytest.approx(0.302, abs=0.01)
    assert sheet.lines[0].kind == "instrumental"
    assert sheet.lines[0].label == "Intro"
    intro_bars = [(b.bar_number, b.time_sec) for b in sheet.lines[0].barlines]
    assert [num for num, _t in intro_bars] == [1, 2, 3, 4]
    assert intro_bars[0][1] == pytest.approx(0.302, abs=0.01)
    lyric_0_bars = [(b.bar_number, b.time_sec) for b in sheet.lines[1].barlines]
    assert lyric_0_bars[0][0] == 5
    assert lyric_0_bars[0][1] == pytest.approx(8.846, abs=0.02)


def test_estimate_lrc_vocal_offset_and_lyric_offset_application(tmp_path: Path) -> None:
    import math
    import wave

    np = pytest.importorskip("numpy")

    # 1. Synthetic pitch contour: 0..8.0s silent, singing 8.0..11.0s, 13.0..16.0s, 18.5..22.0s.
    times = np.arange(2400, dtype=np.float32) * 0.01
    freqs = np.zeros_like(times)
    for start_s, end_s in ((8.0, 11.0), (13.0, 16.0), (18.5, 22.0)):
        mask = (times >= start_s) & (times <= end_s)
        freqs[mask] = 261.63
    confs = np.where(freqs > 0.0, 0.95, 0.0).astype(np.float32)
    contour = np.column_stack((times, freqs, confs))
    pitch_path = tmp_path / "vocal_pitch.npy"
    np.save(pitch_path, contour)

    lagging_lrc = (
        "[00:09.421]I am the music man\n"
        "[00:14.350]I come from down your way\n"
        "[00:19.850]And I can play\n"
    )
    est_pitch = estimate_lrc_vocal_offset(lagging_lrc, vocal_pitch_npy=pitch_path)
    assert -1.55 <= est_pitch <= -1.20

    # 2. Synthetic vocals.wav with identical active spans also detects ~-1.35s lag.
    sr = 8000
    total_samples = 24 * sr
    samples = np.zeros(total_samples, dtype=np.float32)
    for start_s, end_s in ((8.0, 11.0), (13.0, 16.0), (18.5, 22.0)):
        s_idx = int(start_s * sr)
        e_idx = int(end_s * sr)
        t_arr = np.arange(e_idx - s_idx, dtype=np.float32) / float(sr)
        samples[s_idx:e_idx] = 0.25 * np.sin(2.0 * math.pi * 261.63 * t_arr)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    wav_path = tmp_path / "vocals.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    est_wav = estimate_lrc_vocal_offset(lagging_lrc, vocals_audio_path=wav_path)
    assert -1.55 <= est_wav <= -1.20

    # 3. Already-aligned LRC returns 0.0.
    aligned_lrc = (
        "[00:08.00]I am the music man\n"
        "[00:13.00]I come from down your way\n"
        "[00:18.50]And I can play\n"
    )
    assert estimate_lrc_vocal_offset(aligned_lrc, vocal_pitch_npy=pitch_path) == 0.0
    assert estimate_lrc_vocal_offset(aligned_lrc, vocals_audio_path=wav_path) == 0.0

    # 4. align_chords_and_lyrics shifts LRC lines by lyric_offset_sec (clamped >= 0.0).
    chords = [
        ChordSegment(0.3, 8.0, "C"),
        ChordSegment(8.0, 13.0, "G7"),
        ChordSegment(13.0, 22.0, "C"),
    ]
    sheet = align_chords_and_lyrics(
        chords,
        lagging_lrc,
        title="Music Man",
        original_key="C Major",
        duration_sec=24.0,
        lyric_offset_sec=-1.35,
    )
    assert sheet.lyric_offset_sec == -1.35
    lyric_rows = [line for line in sheet.lines if line.kind == "lyric"]
    assert lyric_rows[0].start_sec == pytest.approx(8.071, abs=1e-3)
    assert lyric_rows[1].start_sec == pytest.approx(13.0, abs=1e-3)

    # Large negative offset clamps timestamps cleanly at >= 0.0.
    clamped_sheet = align_chords_and_lyrics(
        chords,
        "[00:01.00]Early line\n[00:05.00]Second line\n",
        lyric_offset_sec=-3.0,
        duration_sec=10.0,
    )
    clamped_rows = [line for line in clamped_sheet.lines if line.kind == "lyric"]
    assert clamped_rows[0].start_sec == 0.0
    assert clamped_rows[1].start_sec == 2.0
