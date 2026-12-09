"""T26 RED: fragment merge and neck split on synthetic masks (20 px = 1 m)."""
import numpy as np
import pytest

from lsd_plan.types import Scale

SCALE = Scale(20, "pdf")


def _split():
    from lsd_plan import room_split
    return room_split


def _two_rooms() -> tuple[np.ndarray, np.ndarray]:
    rooms = np.zeros((100, 200), np.float32)
    rooms[:, :100] = 1
    rooms[:, 100:] = 2
    return rooms, np.ones((100, 200), bool)


def test_tiny_fragment_merges_into_longest_shared_boundary():
    rooms, inside = _two_rooms()
    rooms[40:50, 90:100] = 3        # 0.25 m2: 10 px shared with room 1 on the left
    rooms[40:50, 100:104] = 3       # and 4 px poking into room 2
    merged = _split().merge_fragments(rooms, inside, SCALE)
    assert 3 not in np.unique(merged)
    assert (merged[inside] != 0).all()
    assert merged[45, 95] == 1


def test_narrow_strip_merges_even_when_area_is_large_enough():
    rooms, inside = _two_rooms()
    rooms[:, 60:68] = 3             # 0.4 m wide, 2 m2
    merged = _split().merge_fragments(rooms, inside, SCALE)
    assert 3 not in np.unique(merged)
    assert merged[50, 64] == 1


def test_closet_of_room_size_stays_separate():
    rooms, inside = _two_rooms()
    rooms[0:24, 76:100] = 3         # 1.2 x 1.2 m = 1.44 m2
    merged = _split().merge_fragments(rooms, inside, SCALE)
    assert (merged == 3).sum() == 24 * 24


def test_merge_does_not_mutate_input():
    rooms, inside = _two_rooms()
    rooms[40:50, 90:100] = 3
    before = rooms.copy()
    _split().merge_fragments(rooms, inside, SCALE)
    assert np.array_equal(rooms, before)


def test_door_threshold_belongs_to_no_room():
    rooms, inside = _two_rooms()
    inside[40:60, 98:102] = False   # wall-thickness part of a door opening
    rooms[~inside] = 0
    merged = _split().merge_fragments(rooms, inside, SCALE)
    assert (merged[~inside] == 0).all()
    assert (merged[inside] != 0).all()
    merged = _split().split_necks(merged, inside, SCALE)
    assert (merged[~inside] == 0).all()


def _dumbbell(neck_rows: int) -> tuple[np.ndarray, np.ndarray]:
    inside = np.zeros((100, 180), bool)
    inside[10:90, 20:80] = True     # 3 x 4 m
    inside[10:90, 100:160] = True
    top = 50 - neck_rows // 2
    inside[top:top + neck_rows, 80:100] = True
    return np.where(inside, 1, 0).astype(np.float32), inside


def test_doorway_neck_between_two_rooms_is_split():
    rooms, inside = _dumbbell(20)   # 1.0 m doorway
    out = _split().split_necks(rooms, inside, SCALE)
    assert out[50, 40] != out[50, 140]
    assert (out[inside] != 0).all()


@pytest.mark.parametrize("neck_rows", [10, 50])   # 0.5 m too narrow, 2.5 m not a doorway
def test_neck_outside_doorway_range_is_not_split(neck_rows):
    rooms, inside = _dumbbell(neck_rows)
    out = _split().split_necks(rooms, inside, SCALE)
    assert len(np.unique(out[inside])) == 1


def test_neck_with_a_side_below_room_size_is_not_split():
    inside = np.zeros((100, 180), bool)
    inside[10:90, 20:80] = True
    inside[40:60, 80:120] = True
    inside[40:60, 120:140] = True   # 1 m x 1 m stub on the right
    rooms = np.where(inside, 1, 0).astype(np.float32)
    out = _split().split_necks(rooms, inside, SCALE)
    assert len(np.unique(out[inside])) == 1
