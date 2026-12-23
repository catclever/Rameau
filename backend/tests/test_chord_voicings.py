"""Unit and API tests for tri-instrument chord voicings (Guitar, Ukulele, Piano) and SVGs."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rameau.config import Settings
from rameau.main import create_app
from rameau.services.chord_voicings import (
    GUITAR_OPEN_MIDI,
    GUITAR_TUNING,
    UKULELE_OPEN_MIDI,
    UKULELE_TUNING,
    get_chord_voicings,
    get_guitar_voicing,
    get_piano_voicing,
    get_ukulele_voicing,
    render_fretboard_svg,
    render_piano_svg,
)
from rameau.services.music_theory import chord_pitch_class_weights

_NOTE_PC = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        data_dir=data_dir,
        db_path=data_dir / "rameau.db",
        cors_origins=["http://localhost:5173"],
    )


def _sounded_pcs(open_midi: tuple[int, ...], frets: tuple[int | None, ...]) -> set[int]:
    return {
        (m + f) % 12
        for m, f in zip(open_midi, frets, strict=True)
        if f is not None
    }


def _note_names_to_pcs(note_names: tuple[str, ...]) -> set[int]:
    return {_NOTE_PC[name.rstrip("0123456789")] for name in note_names}


def test_guitar_open_and_slash_voicings() -> None:
    assert get_guitar_voicing("N") is None
    assert get_guitar_voicing("not_a_chord") is None

    expected_open = {
        "C": (None, 3, 2, 0, 1, 0),
        "G": (3, 2, 0, 0, 0, 3),
        "Am": (None, 0, 2, 2, 1, 0),
        "D": (None, None, 0, 2, 3, 2),
        "G7": (3, 2, 0, 0, 0, 1),
        "C/G": (3, 3, 2, 0, 1, 0),
    }

    for label, exp_frets in expected_open.items():
        voicing = get_guitar_voicing(label)
        assert voicing is not None
        assert voicing.instrument == "guitar"
        assert voicing.chord == label
        assert voicing.tuning == GUITAR_TUNING
        assert voicing.frets == exp_frets
        assert voicing.base_fret == 1
        assert len(voicing.fingers) == 6

        expected_pcs = set(chord_pitch_class_weights(label).keys())
        sounded = _sounded_pcs(GUITAR_OPEN_MIDI, voicing.frets)
        assert sounded == expected_pcs
        assert _note_names_to_pcs(voicing.notes) == sounded

    # C/G must have G (pc=7) as its lowest sounded pitch.
    c_over_g = get_guitar_voicing("C/G")
    assert c_over_g is not None
    assert c_over_g.notes[0].startswith("G")

    # Uncurated slash chord falls back to base chord while keeping display label.
    fallback_slash = get_guitar_voicing("Am/F#")
    assert fallback_slash is not None
    assert fallback_slash.chord == "Am/F#"
    assert fallback_slash.frets == (None, 0, 2, 2, 1, 0)


def test_guitar_caged_movable_barre_voicings_and_pitch_classes() -> None:
    movable_chords = ["F", "Bb", "Eb7", "Ab", "Db6", "Bbm7", "Cm7", "Ebm6"]
    for label in movable_chords:
        voicing = get_guitar_voicing(label)
        assert voicing is not None, f"Expected voicing for {label}"
        assert voicing.instrument == "guitar"
        assert voicing.chord == label
        assert len(voicing.frets) == 6

        expected_pcs = set(chord_pitch_class_weights(label).keys())
        sounded = _sounded_pcs(GUITAR_OPEN_MIDI, voicing.frets)
        assert sounded == expected_pcs, (
            f"{label}: sounded {sorted(sounded)} != expected {sorted(expected_pcs)}"
        )
        assert _note_names_to_pcs(voicing.notes) == sounded

    # Spot-check E-shape vs A-shape placement and base_fret / barre metadata.
    f_maj = get_guitar_voicing("F")
    assert f_maj is not None
    assert f_maj.frets == (1, 3, 3, 2, 1, 1)
    assert f_maj.base_fret == 1
    assert f_maj.barre == (1, 0, 5)

    bb_maj = get_guitar_voicing("Bb")
    assert bb_maj is not None
    assert bb_maj.frets == (None, 1, 3, 3, 3, 1)
    assert bb_maj.base_fret == 1
    assert bb_maj.barre == (1, 1, 5)

    eb7 = get_guitar_voicing("Eb7")
    assert eb7 is not None
    assert eb7.base_fret == 6
    assert eb7.barre == (6, 1, 5)

    cm7 = get_guitar_voicing("Cm7")
    assert cm7 is not None
    assert cm7.base_fret == 3
    assert cm7.barre == (3, 1, 5)


def test_ukulele_open_and_movable_voicings() -> None:
    assert get_ukulele_voicing("N") is None

    chords = ["C", "F", "G", "Am", "Bb", "Eb", "Ab", "Cm7"]
    for label in chords:
        voicing = get_ukulele_voicing(label)
        assert voicing is not None, f"Expected ukulele voicing for {label}"
        assert voicing.instrument == "ukulele"
        assert voicing.chord == label
        assert voicing.tuning == UKULELE_TUNING
        assert len(voicing.frets) == 4
        assert len(voicing.fingers) == 4

        expected_pcs = set(chord_pitch_class_weights(label).keys())
        sounded = _sounded_pcs(UKULELE_OPEN_MIDI, voicing.frets)
        assert sounded == expected_pcs, (
            f"Ukulele {label}: sounded {sorted(sounded)} != expected {sorted(expected_pcs)}"
        )
        assert _note_names_to_pcs(voicing.notes) == sounded

    c_uke = get_ukulele_voicing("C")
    assert c_uke is not None
    assert c_uke.frets == (0, 0, 0, 3)
    assert c_uke.base_fret == 1

    cm7_uke = get_ukulele_voicing("Cm7")
    assert cm7_uke is not None
    assert cm7_uke.frets == (3, 3, 3, 3)
    assert cm7_uke.barre == (3, 0, 3)

    ab_uke = get_ukulele_voicing("Ab")
    assert ab_uke is not None
    assert ab_uke.base_fret == 3


def test_piano_voicing_intervals_and_voice_leading() -> None:
    assert get_piano_voicing("N") is None

    # Verify intervals across common qualities.
    for label in ("C", "Dm7", "G7", "Cmaj7", "Bbm7", "C/G"):
        voicing = get_piano_voicing(label)
        assert voicing is not None
        assert voicing.instrument == "piano"
        assert list(voicing.midi_notes) == sorted(voicing.midi_notes)
        assert voicing.root_midi in voicing.midi_notes

        expected_pcs = set(chord_pitch_class_weights(label).keys())
        sounded_pcs = {m % 12 for m in voicing.midi_notes}
        assert sounded_pcs == expected_pcs
        assert _note_names_to_pcs(voicing.note_names) == sounded_pcs

    # Slash chord lowest note must be the slash bass pitch class.
    c_over_g = get_piano_voicing("C/G")
    assert c_over_g is not None
    assert c_over_g.midi_notes[0] % 12 == 7  # G

    # Voice Leading progression: C -> F -> G7 -> C starting from root-position C4 (60, 64, 67).
    progression = ["C", "F", "G7", "C"]
    voiced: list[tuple[int, ...]] = [(60, 64, 67)]
    for chord_label in progression[1:]:
        v = get_piano_voicing(chord_label, prev_midi=voiced[-1])
        assert v is not None
        assert min(v.midi_notes) >= 60 and max(v.midi_notes) <= 83
        voiced.append(v.midi_notes)

    # Compare centroid movement against unvoiced root-position leaps:
    # C (60,64,67) -> F (65,69,72) -> G7 (67,71,74,77) -> C (60,64,67).
    unvoiced = [
        (60, 64, 67),
        (65, 69, 72),
        (67, 71, 74, 77),
        (60, 64, 67),
    ]

    def _total_centroid_travel(seq: list[tuple[int, ...]]) -> float:
        means = [sum(notes) / len(notes) for notes in seq]
        return sum(abs(b - a) for a, b in itertools.pairwise(means))

    assert _total_centroid_travel(voiced) < _total_centroid_travel(unvoiced)


def test_svg_rendering_colors_and_barre_fret_labels() -> None:
    # Open guitar chord (C): nut + both Burgundy and Teal colors.
    c_guitar = get_guitar_voicing("C")
    assert c_guitar is not None
    c_svg = render_fretboard_svg(c_guitar)
    assert c_svg.startswith("<svg ")
    assert c_svg.endswith("</svg>")
    assert "#722f37" in c_svg.lower()
    assert "#2f6e62" in c_svg.lower()
    assert "fr</text>" not in c_svg

    # Shifted barre chord (Eb7 at 6fr): must render "6fr" label and both theme colors.
    eb7_guitar = get_guitar_voicing("Eb7")
    assert eb7_guitar is not None
    eb7_svg = render_fretboard_svg(eb7_guitar)
    assert eb7_svg.startswith("<svg ")
    assert eb7_svg.endswith("</svg>")
    assert "6fr" in eb7_svg
    assert "#722f37" in eb7_svg.lower()
    assert "#2f6e62" in eb7_svg.lower()

    # Ukulele SVG
    ab_uke = get_ukulele_voicing("Ab")
    assert ab_uke is not None
    ab_svg = render_fretboard_svg(ab_uke)
    assert ab_svg.startswith("<svg ")
    assert ab_svg.endswith("</svg>")
    assert "3fr" in ab_svg
    assert "#722f37" in ab_svg.lower()
    assert "#2f6e62" in ab_svg.lower()

    # Piano SVG
    g7_piano = get_piano_voicing("G7")
    assert g7_piano is not None
    g7_svg = render_piano_svg(g7_piano)
    assert g7_svg.startswith("<svg ")
    assert g7_svg.endswith("</svg>")
    assert "#722f37" in g7_svg.lower()
    assert "#2f6e62" in g7_svg.lower()

    # Unified helper error handling
    with pytest.raises(ValueError):
        get_chord_voicings("N")


def test_chord_voicing_api_endpoint(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))

    with TestClient(app) as client:
        # 1. Default instrument=all with include_svg=true
        resp_all = client.get("/api/v1/chords/voicing", params={"chord": "Eb7"})
        assert resp_all.status_code == 200
        body = resp_all.json()
        assert body["chord"] == "Eb7"
        assert body["guitar"] is not None
        assert body["ukulele"] is not None
        assert body["piano"] is not None
        assert body["guitar"]["base_fret"] == 6
        assert "<svg" in body["guitar"]["svg"]
        assert "6fr" in body["guitar"]["svg"]
        assert "<svg" in body["ukulele"]["svg"]
        assert "<svg" in body["piano"]["svg"]

        # 2. Single-instrument filters
        for inst in ("guitar", "ukulele", "piano"):
            resp_single = client.get(
                "/api/v1/chords/voicing",
                params={"chord": "Cm7", "instrument": inst},
            )
            assert resp_single.status_code == 200
            data = resp_single.json()
            assert data["chord"] == "Cm7"
            for other in ("guitar", "ukulele", "piano"):
                if other == inst:
                    assert data[other] is not None
                    assert "<svg" in data[other]["svg"]
                else:
                    assert data[other] is None

        # 3. include_svg=false omits SVG payloads
        resp_no_svg = client.get(
            "/api/v1/chords/voicing",
            params={"chord": "G", "instrument": "all", "include_svg": "false"},
        )
        assert resp_no_svg.status_code == 200
        no_svg = resp_no_svg.json()
        assert no_svg["guitar"]["svg"] is None
        assert no_svg["ukulele"]["svg"] is None
        assert no_svg["piano"]["svg"] is None

        # 4. 422 on "N" or unparseable chord
        resp_n = client.get("/api/v1/chords/voicing", params={"chord": "N"})
        assert resp_n.status_code == 422
        resp_bad = client.get("/api/v1/chords/voicing", params={"chord": "ZZZ99"})
        assert resp_bad.status_code == 422
