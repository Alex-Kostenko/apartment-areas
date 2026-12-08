"""T26: B.F. vs F.F., exclusive outdoor weight, door thresholds not counted."""
import numpy as np
import pytest

from lsd_plan.ocr import floor_areas
from lsd_plan.room_areas import measure_rooms
from lsd_plan.room_measure import describe_rooms
from lsd_plan.types import Apartment, Scale, Word

SCALE = Scale(10, "pdf")


def _w(text, x0, y0, x1, y1):
    return Word(text, x0, y0, x1, y1, 90)


def test_printed_area_is_the_normalised_floor_value_never_window():
    rooms = np.ones((60, 60), dtype=np.float32)
    words = [_w("B.F.", 0, 0, 20, 10), _w("21.9007", 22, 0, 50, 10), _w("m²", 52, 0, 58, 10),
             _w("F.F.", 0, 20, 20, 30), _w("1.45", 22, 20, 40, 30)]
    (room,), _ = describe_rooms(rooms, words, (), 0, 0, SCALE)
    assert room.printed_area_m2 == pytest.approx(21.9)


def test_stacked_window_value_is_not_read_as_floor_area():
    words = [_w("B.F.", 0, 0, 30, 10), _w("F.F.", 0, 9, 30, 19), _w("1.45", 32, 9, 60, 19)]
    assert floor_areas(words) == []


def _balcony(foreign_col=None, extra_room=False, caption="Balkon"):
    rooms = np.zeros((20, 60), dtype=np.float32)
    rooms[:, :30] = 1
    rooms[:, 30:50] = 2
    if extra_room:
        rooms[:, 50:] = 3
    foreign = np.zeros(rooms.shape, dtype=bool)
    if foreign_col is not None:
        foreign[:, foreign_col] = True
    words = [_w(caption, 35, 5, 45, 10)]
    return describe_rooms(rooms, words, (), 0, 0, SCALE, foreign=foreign)[0]


def _outdoor_weights(details):
    return [r.weight for r in details if r.type == "outdoor"]


def test_dead_end_balcony_with_no_foreign_floor_is_weighted():
    assert _outdoor_weights(_balcony()) == [0.25]


def test_balcony_next_to_another_flat_weighs_zero():
    assert _outdoor_weights(_balcony(foreign_col=52)) == [0.0]


def test_balcony_with_two_connections_weighs_zero():
    assert _outdoor_weights(_balcony(extra_room=True)) == [0.0]


def test_shared_landing_is_never_weighted():
    assert 0.25 not in [r.weight for r in _balcony(caption="Treppenhaus") if r.id == 2]


def test_door_threshold_is_not_counted():
    labels = np.ones((10, 10), dtype=np.int32)
    owner = np.zeros((10, 10), dtype=np.int16)
    door = np.zeros((10, 10), dtype=np.uint8)
    door[:, 4:6] = 1
    apt = Apartment("A1", (1,), 0, "high", (0, 0, 0))
    scale = Scale(1, "pdf")
    plain, = measure_rooms([apt], labels, owner, [], scale, (), None, ())
    cut, = measure_rooms([apt], labels, owner, [], scale, (), None, (), "en", door)
    assert plain.area_m2 == 100 and cut.area_m2 == 80 and cut.unassigned_area_m2 == 0
