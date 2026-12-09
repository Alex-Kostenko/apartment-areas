"""Floor-caption mode is chosen by how many real rooms carry a readable B.F. caption, not by a raw count."""
from __future__ import annotations

import numpy as np

from lsd_plan.captions import floor_caption_coverage, uses_floor_captions
from lsd_plan.types import RoomMap, Scale, Word

SCALE = Scale(10)  # 10 px/m: a 30x30 px room is 9 m²


def _rooms(count: int, tiny: int = 0) -> RoomMap:
    labels = np.zeros((40, 40 * (count + tiny)), np.int32)
    for index in range(count):
        labels[5:35, 40 * index + 5:40 * index + 35] = index + 1
    for index in range(count, count + tiny):
        labels[5:9, 40 * index + 5:40 * index + 9] = index + 1  # 0.16 m², a cabinet cell
    return RoomMap(labels, np.zeros(labels.shape, bool), count + tiny)


def _caption(room: int, text: str = "B.F.") -> Word:
    x = 40 * room + 20
    return Word(text, x - 4, 18, x + 4, 22, 90)


def test_coverage_counts_big_rooms_with_a_floor_caption():
    rooms = _rooms(4)
    words = [_caption(0), _caption(1), _caption(2, "BF:"), _caption(3, "Zimmer")]
    assert floor_caption_coverage(rooms, words, SCALE) == 0.75
    assert uses_floor_captions(rooms, words, SCALE)


def test_few_captions_on_a_big_sheet_do_not_switch_the_mode():
    rooms = _rooms(10)
    words = [_caption(0), _caption(1), _caption(1), _caption(2)]  # 4 captions, but only 3 of 10 rooms
    assert floor_caption_coverage(rooms, words, SCALE) == 0.3
    assert not uses_floor_captions(rooms, words, SCALE)


def test_small_cells_and_exterior_are_ignored():
    rooms = _rooms(2, tiny=5)
    exterior = rooms.exterior.copy()
    exterior[:, :40] = True  # first room is outdoor space
    outdoor = RoomMap(rooms.labels, exterior, rooms.count)
    assert floor_caption_coverage(outdoor, [_caption(1)], SCALE) == 1.0


def test_no_rooms_or_words():
    assert floor_caption_coverage(_rooms(0), [], SCALE) == 0.0
    assert not uses_floor_captions(_rooms(3), [], SCALE)
