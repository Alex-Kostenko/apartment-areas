"""T26 RED: example2 flats are the weighted sum of real rooms (OCR run, ~20 s shared with the session)."""
from __future__ import annotations

import pytest

from tests.example2_room_probes import (
    FLATS, ROOM_COUNTS, assert_mandatory_types, assert_no_fragment_rooms, assert_nothing_unassigned,
    assert_sources_consistent, assert_total_is_weighted_sum, assert_weights_follow_type,
    assert_window_area_not_a_room, flat_of,
)


@pytest.mark.parametrize("flat", FLATS)
def test_no_room_smaller_than_one_square_metre(ocr_result, flat):
    assert_no_fragment_rooms(ocr_result, flat)


@pytest.mark.parametrize("flat", FLATS)
def test_flat_area_is_the_weighted_sum_of_its_rooms(ocr_result, flat):
    assert_total_is_weighted_sum(ocr_result, flat)
    assert_weights_follow_type(ocr_result, flat)


@pytest.mark.parametrize("flat", FLATS)
def test_every_flat_area_belongs_to_a_room(ocr_result, flat):
    assert_nothing_unassigned(ocr_result, flat)


@pytest.mark.parametrize("flat", FLATS)
def test_every_flat_has_living_kitchen_and_bath(ocr_result, flat):
    assert_mandatory_types(ocr_result, flat)


@pytest.mark.parametrize("flat", FLATS)
def test_room_source_matches_the_value_used(ocr_result, flat):
    assert_sources_consistent(ocr_result, flat)


def test_a8_window_area_is_not_a_room_area(ocr_result):
    assert_window_area_not_a_room(ocr_result, "A8")


@pytest.mark.parametrize("flat", ("A1", "A11", "A12", "A13"))
def test_room_count_matches_the_plan(ocr_result, flat):
    if flat not in ROOM_COUNTS:
        pytest.skip("pending: architectural room count not verified against the drawing (Codex calibration)")
    assert len(flat_of(ocr_result, flat).room_areas) == ROOM_COUNTS[flat]
