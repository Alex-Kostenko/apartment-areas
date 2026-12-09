"""Per-apartment room refinement and measurement for `measure_rooms` (T26).

Outdoor rooms weigh 0.25 only with independent evidence of exclusive use, otherwise 0
(see `room_outdoor`). Shared stairs and landings are never given weight.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace

import cv2
import numpy as np

from . import room_config as RC
from .apartments import _room_words
from .fixtures import Fixture
from .messages import msg
from .ocr import is_private
from .room_outdoor import is_exclusive_outdoor, outdoor_weight
from .room_split import merge_fragments, split_necks
from .room_sum import pick_room_area, room_printed_value
from .room_tub_merge import merge_tub_cells
from .room_types import room_type
from .types import RoomArea, Scale, Word

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def refine_rooms(rooms: np.ndarray, inside: np.ndarray, scale: Scale, angles: tuple[float, ...],
                 fixtures: Iterable[Fixture] = (), x: int = 0, y: int = 0) -> np.ndarray:
    """Split under-segmented rooms at doorway necks, merge fragments and tub cells away."""
    refined = merge_fragments(split_necks(rooms, inside, scale, angles), inside, scale)
    return merge_tub_cells(refined, fixtures, x, y, scale)


def localize_words(words: Iterable[Word], x: int, y: int, w: int, h: int) -> list[Word]:
    return [replace(word, x0=word.x0 - x, x1=word.x1 - x, y0=word.y0 - y, y1=word.y1 - y)
            for word in words if x <= (word.x0 + word.x1) / 2 < x + w
            and y <= (word.y0 + word.y1) / 2 < y + h]


def room_fixture_kinds(rooms: np.ndarray, fixtures: Iterable[Fixture], x: int, y: int) -> dict[int, set[str]]:
    """Fixture kinds per room, by the room pixel under each fixture centre."""
    height, width = rooms.shape
    kinds: dict[int, set[str]] = defaultdict(set)
    for fixture in fixtures:
        col, row = int(fixture.center[0]) - x, int(fixture.center[1]) - y
        if 0 <= row < height and 0 <= col < width and rooms[row, col] > 0:
            kinds[int(rooms[row, col])].add(fixture.kind)
    return kinds


def room_geometry(rooms: np.ndarray, room: int, scale: Scale) -> tuple[int, bool]:
    """Number of other rooms touching ``room`` and whether it is a narrow connector."""
    mask = (rooms == room).astype(np.uint8)
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    width_px = 2.0 * float(cv2.distanceTransform(padded, cv2.DIST_L2, 3).max())
    ring = (cv2.dilate(mask, _CROSS) != 0) & (mask == 0)
    neighbours = {int(v) for v in rooms[ring] if v > 0 and v != room}
    return len(neighbours), width_px < RC.ROOM_HALL_MAX_WIDTH_M * scale.px_per_m


def describe_rooms(rooms: np.ndarray, words: list[Word], fixtures: Iterable[Fixture],
                   x: int, y: int, scale: Scale, locale: str = "en",
                   thresholds: np.ndarray | None = None,
                   foreign: np.ndarray | None = None) -> tuple[list[RoomArea], tuple[str, ...]]:
    """Rooms with type, value source and weight, plus notes for B.F. values that disagree.

    ``thresholds`` (confirmed door passages) are not counted as room pixels. ``foreign`` marks
    floor owned by other flats and gates the outdoor weight (see `room_outdoor`).
    """
    by_room = _room_words(rooms, words)
    kinds = room_fixture_kinds(rooms, fixtures, x, y)
    counted = rooms if thresholds is None else np.where(thresholds, 0, rooms)
    details, notes = [], []
    for room in np.unique(counted[counted != 0]).astype(int):  # threshold-only rooms are skipped
        tokens = by_room.get(int(room), [])
        captions = tuple(dict.fromkeys(word.text for word in tokens if is_private(word)))
        touching, narrow = room_geometry(rooms, int(room), scale)
        kind = room_type([word.text for word in tokens], kinds.get(int(room), ()), touching, narrow)
        measured = float(np.count_nonzero(counted == room)) / scale.px_per_m ** 2
        floor_value = room_printed_value(tokens)
        value, source = pick_room_area(measured, floor_value)
        if floor_value is not None and source == "measured":
            notes.append(msg(locale, "note_room_area_discrepancy", room=int(room),
                             measured=measured, printed=floor_value))
        weight = RC.INDOOR_AREA_WEIGHT if kind != "outdoor" else outdoor_weight(
            is_exclusive_outdoor(rooms, int(room), touching, foreign, tokens, scale))
        details.append(RoomArea(int(room), value, captions, floor_value, kind, source, measured, weight))
    return details, tuple(notes)
