from __future__ import annotations

import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from lsd_plan import ocr
from lsd_plan.apartments import adjacency, group_apartments
from lsd_plan.messages import msg
from lsd_plan.types import RoomMap, Scale, Word


def _word(text, x, y=5):
    return Word(text, x, y, x + 2, y + 2, 90)


@pytest.mark.parametrize("languages, selected", [("eng\ndeu\n", "deu"), ("eng\n", "eng")])
def test_tesseract_languages_and_tsv(monkeypatch, languages, selected):
    calls = []
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    command = f"/fake/tesseract-{selected}"
    monkeypatch.setattr(ocr.shutil, "which", lambda name: command if name == "tesseract" else None)

    def run(args, **kwargs):
        calls.append(args)
        assert kwargs["timeout"] > 0
        if args[-1] == "--list-langs":
            return SimpleNamespace(stdout=languages)
        return SimpleNamespace(stdout=(
            "left\ttop\twidth\theight\tconf\ttext\n"
            "1\t2\t3\t4\t90.5\tKüche\n"
            "0\t0\t3\t4\t-1\t\n"
            "bad\t2\t3\t4\t90\tignored\n"
        ))

    monkeypatch.setattr(subprocess, "run", run)
    ocr._languages.cache_clear()
    for _ in range(2):
        assert ocr.run_ocr(np.zeros((8, 8, 3), dtype=np.uint8)) == [Word("Küche", 1, 2, 4, 6, 90.5)]
    assert sum(args[-1] == "--list-langs" for args in calls) == 1
    assert calls[0][0] == command
    assert calls[1][calls[1].index("-l") + 1] == selected


@pytest.mark.parametrize("failure, reason", [
    (FileNotFoundError(), "not found"),
    (subprocess.TimeoutExpired("tesseract", 1), "timed out"),
    (subprocess.CalledProcessError(1, "tesseract", stderr="sample error"), "sample error"),
])
def test_ocr_graceful_failure(monkeypatch, caplog, failure, reason):
    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setenv("TESSERACT_CMD", "/fake/failing-tesseract")
    monkeypatch.setattr(subprocess, "run", fail)
    assert ocr.run_ocr(np.zeros((8, 8, 3), dtype=np.uint8)) == []
    assert reason in caplog.text


@pytest.mark.parametrize("text", ["26.5 M2", "B.F. 26.50 m²", "BF: 26,5 m2"])
def test_labels_and_printed_area(text):
    assert ocr.parse_printed_area(text) == 26.5
    assert ocr.parse_printed_area("A13") is None
    assert ocr.is_kitchen(_word("Küche", 0))
    assert ocr.is_kitchen("Kuche")
    assert ocr.is_kitchen("Kltchen")
    assert all(ocr.is_common(label) for label in ("Treppenhaus", "Podest", "Flur", "Hausgang",
                                                   "Vorplatz", "Lift", "Stairs"))
    assert all(ocr.is_outdoor(label) for label in ("Balkon", "Loggia", "Terrasse"))
    assert not ocr.is_kitchen("Wohnzimmer")
    assert ocr.APARTMENT_ID_RE.fullmatch("A13")
    assert not ocr.APARTMENT_ID_RE.fullmatch("A1234")


def test_adjacency_uses_gap_and_physical_wall():
    labels = np.zeros((12, 58), dtype=np.int32)
    labels[:, :12] = 1
    labels[:, 24:36] = 2
    labels[:, 50:] = 3
    wall = np.zeros_like(labels, dtype=bool)
    wall[:, 15] = True
    rooms = RoomMap(labels, np.zeros_like(wall), 3)
    assert adjacency(rooms, wall, Scale(10)) == {1: set(), 2: set(), 3: set()}
    wall[5, 15] = False
    assert adjacency(rooms, wall, Scale(10)) == {1: {2}, 2: {1}, 3: set()}


def test_split_exclusions_owner_and_confidence():
    labels = np.zeros((20, 110), dtype=np.int32)
    for index in range(6):
        labels[:, index * 18:index * 18 + 15] = index + 1
    exterior = labels == 6
    rooms = RoomMap(labels, exterior, 6)
    words = [_word("Küche", 1), _word("A13", 6), _word("6.0", 5, 11),
             _word("m²", 8, 11), _word("Kitchen", 37), _word("1 m2", 43),
             _word("Flur", 55), _word("Balkon", 74)]
    snapshot = labels.copy()
    apartments, owner, warnings = group_apartments(rooms, words, Scale(10), "en")
    assert [(a.id, a.room_ids, a.area_m2, a.confidence) for a in apartments] == [
        ("A13", (1, 2), 6.0, "high"), ("A1", (3,), 3.0, "medium"),
    ]
    assert msg("en", "note_unlabeled_rooms_joined") in apartments[0].notes
    assert msg("en", "note_many_kitchens") in apartments[0].notes
    assert msg("en", "note_size_outlier") in apartments[1].notes
    assert apartments[0].color != apartments[1].color
    assert warnings == []
    assert owner.dtype == np.int16
    assert np.all(owner[(labels == 1) | (labels == 2)] == 0)
    assert np.all(owner[labels == 3] == 1)
    assert np.all(owner[(labels == 0) | (labels >= 4)] == -1)
    assert np.array_equal(labels, snapshot)


def test_fallback_ids_sorted_by_position_and_localized_warnings():
    labels = np.zeros((20, 60), dtype=np.int32)
    labels[:, 0:15] = 2
    labels[:, 40:55] = 1
    rooms = RoomMap(labels, labels == -1, 2)
    apartments, _, warnings = group_apartments(rooms, [], Scale(10, "assumed"), "uk")
    assert [(a.id, a.room_ids, a.confidence) for a in apartments] == [
        ("A1", (2,), "low"), ("A2", (1,), "low"),
    ]
    assert apartments[0].notes == (msg("uk", "note_no_kitchen"),)
    assert warnings == [msg("uk", "warn_no_ocr"), msg("uk", "warn_scale_assumed")]
    apartments, owner, warnings = group_apartments(rooms, [], Scale(100), "en")
    assert apartments == []
    assert np.all(owner == -1)
    assert msg("en", "warn_no_apartments") in warnings


def test_door_components_split_kitchens_and_join_tiny_rooms():
    labels = np.zeros((20, 76), dtype=np.int32)
    labels[:, :16] = 1
    labels[:, 17:27] = 2  # 2 m²
    labels[:, 28:44] = 3
    labels[:, 45:61] = 4
    labels[:5, 62:64] = 5  # exterior label next to an opening
    openings = np.zeros_like(labels, dtype=bool)
    openings[5:14, [16, 27]] = True
    openings[2:4, 61] = True
    rooms = RoomMap(labels, labels == 5, 5)
    scale = Scale(10)
    snapshot = openings.copy()
    expected = {1: {2}, 2: {1, 3}, 3: {2}, 4: set()}
    assert adjacency(rooms, None, scale, openings) == expected
    words = [_word("Küche", 2), _word("Kitchen", 30)]
    apartments, owner, _ = group_apartments(rooms, words, scale, "en", openings)
    assert [(apt.room_ids, apt.area_m2) for apt in apartments] == [
        ((1, 2), 5.2), ((3,), 3.2), ((4,), 3.2),
    ]
    assert np.all(owner[labels == 2] == owner[labels == 1][0])
    assert np.all(owner[labels == 5] == -1)
    assert np.array_equal(openings, snapshot)


def test_distinct_openings_are_not_joined_by_dilation():
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[:, :4] = 1
    labels[:, 6:] = 2
    openings = np.zeros_like(labels, dtype=bool)
    openings[4, 4] = openings[6, 5] = True
    rooms = RoomMap(labels, np.zeros_like(openings), 2)
    assert adjacency(rooms, None, Scale(10), openings) == {1: set(), 2: set()}
    assert adjacency(rooms, None, Scale(10), np.zeros_like(openings)) == {1: set(), 2: set()}


def test_opening_contact_cannot_dilate_through_party_wall():
    labels = np.zeros((12, 20), dtype=np.int32)
    labels[:, :8] = 1
    labels[:, 10:] = 2
    openings = np.zeros_like(labels, dtype=bool)
    openings[4:8, 8] = True
    walls = labels == 0
    rooms = RoomMap(labels, np.zeros_like(openings), 2)
    assert adjacency(rooms, walls, Scale(50), openings) == {1: set(), 2: set()}
    openings[4:8, 9] = True
    assert adjacency(rooms, walls, Scale(50), openings) == {1: {2}, 2: {1}}


def test_party_wall_requires_comparable_contact_on_both_sides():
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[6:8, :4] = 1
    labels[:, 6:] = 2
    openings = np.zeros_like(labels, dtype=bool)
    openings[1:8, 4:6] = True
    party_walls = frozenset({(1, 2)})
    rooms = RoomMap(labels, np.zeros_like(openings), 2)
    joined = {1: {2}, 2: {1}}

    assert adjacency(rooms, labels == 0, Scale(10), openings) == joined
    assert adjacency(rooms, labels == 0, Scale(10), openings, party_walls=party_walls) == {
        1: set(), 2: set(),
    }

    balanced = labels.copy()
    balanced[1:8, :4] = 1
    rooms = RoomMap(balanced, rooms.exterior, 2)
    assert adjacency(rooms, balanced == 0, Scale(10), openings, party_walls=party_walls) == joined


def test_floor_caption_parsing_ignores_window_areas():
    words = [_word("BF:", 1), _word("13,9", 4), _word("m", 7), _word("²", 10),
             _word("FF:2.5m2", 1, 10), _word("B.F.7.2m²", 1, 15)]
    assert ocr.floor_areas(words) == [13.9, 7.2]
    assert ocr.parse_printed_area("F.F. 14.0 m²") is None


def test_floor_plan_keeps_private_lobby_and_room_with_outdoor_caption():
    labels = np.zeros((30, 106), dtype=np.int32)
    labels[:, :30] = 1
    labels[:, 31:51] = 2
    labels[:, 53:78] = 3
    labels[:, 82:] = 4
    walls = labels == 0
    words = [_word("Wohnzimmer", 2), _word("Vorplatz", 36), _word("Zimmer", 56),
             _word("Balkon", 59), _word("Geschosspodest", 89)]
    rooms = RoomMap(labels, np.zeros_like(walls), 4)
    apartments, owner, _ = group_apartments(rooms, words, Scale(10), "en", wall_mask=walls,
                                            openings=np.zeros_like(walls), floor_captions=True)
    assert [apt.room_ids for apt in apartments] == [(1, 2, 3)]
    assert np.all(owner[labels == 4] == -1)


def test_apartment_id_text_outside_every_flat_is_ignored():
    from lsd_plan.apartments import _apartment_ids

    labels = np.zeros((10, 30), np.int32)
    labels[:, :10] = 1
    labels[:, 12:22] = 2
    groups = [({1}, None), ({2}, None)]
    centers = [(5, 5), (17, 5)]
    stray = Word("A470", 26, 4, 28, 6, 90)  # a drawing number beside the plan, on no room
    inside = Word("A7", 16, 4, 18, 6, 90)
    assert _apartment_ids(groups, centers, [stray], labels, [0, 1]) == {0: "A1", 1: "A2"}
    assert _apartment_ids(groups, centers, [stray, inside], labels, [0, 1]) == {1: "A7", 0: "A1"}


def test_low_confidence_apartment_id_is_ignored():
    labels = np.zeros((20, 60), dtype=np.int32)
    labels[:, 0:15] = 2
    labels[:, 40:55] = 1
    rooms = RoomMap(labels, labels == -1, 2)
    noise = Word("A5", 45, 8, 49, 12, 2.6)  # scan speckles read as an ID
    label = Word("A9", 5, 8, 9, 12, 91)
    apartments, _, _ = group_apartments(rooms, [noise, label], Scale(10), "en")
    assert [a.id for a in apartments] == ["A9", "A1"]
