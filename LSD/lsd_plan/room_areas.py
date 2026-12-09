"""Measure individual rooms on the final ownership mask."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .apartments import _printed_areas, _room_words
from .fixtures import Fixture
from .ocr import is_private
from .room_boundaries import propagate_room_ids, split_room_boundaries
from .room_deskew import augment_words
from .room_label_box import attach_label_boxes
from .room_measure import describe_rooms, localize_words, refine_rooms
from .room_sum import weighted_total
from .types import Apartment, RoomArea, Scale, Word


def measure_rooms(apartments: list[Apartment], labels: np.ndarray, owner: np.ndarray,
                  words: list[Word], scale: Scale, angles: tuple[float, ...] = (),
                  physical: np.ndarray | None = None, fixtures: tuple[Fixture, ...] | None = None,
                  locale: str = "en", thresholds: np.ndarray | None = None,
                  rgb: np.ndarray | None = None) -> list[Apartment]:
    """Split every apartment into rooms. ``fixtures`` switches on the T26 room-sum mode.

    In that mode rooms are refined (neck split, fragment merge), typed and valued (measured or
    printed B.F.), and ``area_m2`` is the weighted sum of the room values. Without it the legacy
    mask area is kept. Wall pixels in ``physical`` and confirmed door ``thresholds`` never count
    as room or unassigned pixels in that mode.
    """
    return [_measure_one(i, apartment, labels, owner, words, scale, angles, physical, fixtures,
                         locale, thresholds, rgb) for i, apartment in enumerate(apartments)]


def _measure_one(i, apartment, labels, owner, words, scale, angles, physical, fixtures, locale,
                 thresholds, rgb) -> Apartment:
    mask = (owner == i).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    tile = np.s_[y:y + h, x:x + w]
    inside = mask[tile] != 0
    rooms = np.where(inside & np.isin(labels[tile], apartment.room_ids), labels[tile], 0).astype(np.float32)
    propagate_room_ids(rooms, inside)
    local_physical = None if physical is None else physical[tile] != 0
    split_room_boundaries(rooms, inside, scale, angles, local_physical)
    local_words = localize_words(words, x, y, w, h)
    pixels_per_m2 = scale.px_per_m ** 2
    if fixtures is None:
        details, notes = _legacy_rooms(rooms, local_words, pixels_per_m2), ()
        total = int(inside.sum()) / pixels_per_m2
        pending = inside & (rooms == 0)
    else:
        rooms = refine_rooms(rooms, inside, scale, angles, fixtures, x, y)
        doors = None if thresholds is None else thresholds[tile] != 0
        pending = inside & (rooms == 0)
        if local_physical is not None:
            pending &= local_physical == 0
        if doors is not None:
            pending &= ~doors
        local_words = augment_words(rgb, tile, inside, rooms, local_words, angles, scale)
        foreign = (owner[tile] >= 0) & (owner[tile] != i)
        details, notes = describe_rooms(rooms, local_words, fixtures, x, y, scale, locale, doors, foreign)
        total = weighted_total(details)
    doors = None if fixtures is None or thresholds is None else thresholds[tile] != 0
    details = attach_label_boxes(details, rooms, inside, x, y, scale, local_physical, doors)
    return replace(apartment, room_areas=tuple(details), area_m2=total,
                   notes=(*apartment.notes, *notes), unassigned_area_m2=int(pending.sum()) / pixels_per_m2)


def _legacy_rooms(rooms: np.ndarray, words: list[Word], pixels_per_m2: float) -> list[RoomArea]:
    by_room = _room_words(rooms, words)
    ids, counts = np.unique(rooms[rooms != 0], return_counts=True)
    details = []
    for room, count in zip(ids.astype(int), counts):
        tokens = by_room.get(int(room), [])
        captions = tuple(dict.fromkeys(word.text for word in tokens if is_private(word)))
        printed = _printed_areas(tokens)
        details.append(RoomArea(int(room), float(count / pixels_per_m2), captions,
                                printed[0] if len(printed) == 1 else None))
    return details


def room_payload(apartment: Apartment) -> dict:
    return {
        "room_areas": [
            {"id": room.id, "area_m2": round(room.area_m2, 3), "labels": list(room.labels),
             "printed_area_m2": room.printed_area_m2, "type": room.type, "source": room.source,
             "measured_m2": None if room.measured_m2 is None else round(room.measured_m2, 3),
             "weight": room.weight}
            for room in apartment.room_areas
        ],
        "unassigned_area_m2": round(apartment.unassigned_area_m2, 3),
        "layout_group": apartment.layout_group,
        "layout_members": list(apartment.layout_members),
    }
