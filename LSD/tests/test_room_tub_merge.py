"""T26: a bathtub interior cell merges into the single room enclosing the tub (20 px = 1 m)."""
import numpy as np

from lsd_plan.fixtures import Fixture
from lsd_plan.room_tub_merge import merge_tub_cells
from lsd_plan.types import Scale

SCALE = Scale(20, "pdf")


def _tub(x0=40, y0=40, w=16, h=36) -> Fixture:
    corners = ((x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h))
    return Fixture("bathtub", (x0 + w / 2, y0 + h / 2), corners)


def _rooms() -> np.ndarray:
    rooms = np.zeros((120, 200), np.float32)
    rooms[:, :100] = 1
    rooms[:, 100:] = 2
    rooms[41:75, 41:55] = 3
    return rooms


def test_tub_cell_merges_into_enclosing_room():
    merged = merge_tub_cells(_rooms(), [_tub()], 0, 0, SCALE)
    assert 3 not in np.unique(merged)
    assert merged[60, 48] == 1


def test_cell_between_two_rooms_stays():
    rooms = _rooms()
    rooms[:, 48:100] = 2
    rooms[41:75, 41:48] = 3
    rooms[:, :41] = 1
    kept = merge_tub_cells(rooms, [_tub()], 0, 0, SCALE)
    assert 3 in np.unique(kept)


def test_room_outside_tub_untouched():
    rooms = _rooms()
    rooms[90:110, 150:190] = 3
    assert 3 in np.unique(merge_tub_cells(rooms, [_tub()], 0, 0, SCALE))
