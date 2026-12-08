"""T26 RED: printed-value normalisation, measured/printed choice, weighted totals."""
import pytest

from lsd_plan.types import RoomArea, Word


def _sum():
    from lsd_plan import room_sum
    return room_sum


def _room(area, type_="living", weight=1.0, source="measured"):
    return RoomArea(1, area, type=type_, source=source, measured_m2=area, weight=weight)


@pytest.mark.parametrize("raw, expected", [(9.2007, 9.20), (20.501, 20.50), (21.9, 21.90), (23.5, 23.5)])
def test_printed_value_is_normalised_to_two_decimals(raw, expected):
    assert _sum().normalize_printed(raw) == pytest.approx(expected)


def _words(*texts):
    return [Word(text, 10 * i, 0, 10 * i + 9, 5, 90) for i, text in enumerate(texts)]


def test_window_area_is_never_a_room_area():
    assert _sum().room_printed_value(_words("F.F.", "1.45", "m²")) is None


def test_floor_area_is_read_next_to_a_window_value():
    words = _words("B.F.", "21.90", "m²") + [Word("F.F.", 0, 20, 9, 25, 90), Word("1.45", 10, 20, 19, 25, 90)]
    assert _sum().room_printed_value(words) == pytest.approx(21.9)


def test_printed_value_within_tolerance_replaces_measured():
    from lsd_plan.room_config import ROOM_PRINTED_TOL
    assert ROOM_PRINTED_TOL == pytest.approx(0.15)
    assert _sum().pick_room_area(20.0, 21.9) == (pytest.approx(21.9), "printed")


def test_printed_value_beyond_tolerance_keeps_measured():
    assert _sum().pick_room_area(20.0, 25.0) == (pytest.approx(20.0), "measured")
    assert _sum().pick_room_area(20.0, None) == (pytest.approx(20.0), "measured")


def test_outdoor_weight_comes_from_config():
    from lsd_plan.room_config import OUTDOOR_AREA_WEIGHT
    assert OUTDOOR_AREA_WEIGHT == pytest.approx(0.25)
    assert _sum().room_weight("outdoor") == pytest.approx(0.25)
    assert _sum().room_weight("living") == 1.0


def test_total_is_weighted_sum_of_rooms():
    rooms = (_room(20.0), _room(10.0, "kitchen"), _room(8.0, "outdoor", 0.25))
    assert _sum().weighted_total(rooms) == pytest.approx(32.0)


def test_total_uses_the_chosen_printed_value_times_weight():
    rooms = (_room(21.9, source="printed"), _room(8.0, "outdoor", 0.25))
    assert _sum().weighted_total(rooms) == pytest.approx(23.9)


def test_total_of_no_rooms_is_zero():
    assert _sum().weighted_total(()) == 0.0


def test_room_area_carries_type_source_measured_and_weight():
    room = RoomArea(1, 21.9, ("Zimmer",), 21.9, type="living", source="printed",
                    measured_m2=20.0, weight=1.0)
    assert (room.type, room.source, room.measured_m2, room.weight) == ("living", "printed", 20.0, 1.0)
