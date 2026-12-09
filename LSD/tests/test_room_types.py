"""T26 RED: room typing from OCR text, fixtures and geometry."""
import pytest


def _types():
    from lsd_plan import room_types
    return room_types


@pytest.mark.parametrize("text, expected", [
    ("Zimmer", "living"), ("Zmmer", "living"), ("immer", "living"), ("Zimmer}", "living"),
    ("ZIMMER 2", "living"), ("Küche", "kitchen"), ("kuche", "kitchen"),
    ("Bad", "bath"), ("WC", "wc"), ("W.C.", "wc"),
    ("Flur", "hall"), ("Diele", "hall"), ("Vorplatz", "hall"),
    ("Abstellraum", "storage"), ("Abst.", "storage"),
    ("Balkon", "outdoor"), ("Loggia", "outdoor"), ("Terrasse", "outdoor"),
])
def test_label_type_fuzzy_matches_garbled_ocr(text, expected):
    assert _types().label_type(text) == expected


@pytest.mark.parametrize("text", ["AD", "B.F.", "F.F. 1.45", "21.90", ""])
def test_label_type_ignores_noise_and_areas(text):
    assert _types().label_type(text) is None


def test_caption_beats_fixtures():
    assert _types().room_type(("Küche",), ("bathtub",)) == "kitchen"


@pytest.mark.parametrize("fixtures, expected", [
    (("stove",), "kitchen"), (("bathtub", "wc"), "bath"), (("counter", "basin"), "kitchen"),
])
def test_fixtures_type_unlabelled_rooms(fixtures, expected):
    assert _types().room_type((), fixtures) == expected


def test_narrow_connector_touching_three_rooms_is_hall():
    assert _types().room_type((), (), touching_rooms=3, narrow=True) == "hall"


def test_wide_or_poorly_connected_room_stays_other():
    types = _types()
    assert types.room_type((), (), touching_rooms=3, narrow=False) == "other"
    assert types.room_type((), (), touching_rooms=2, narrow=True) == "other"
    assert types.room_type(("AD",), ()) == "other"
