"""Measure individual rooms on the final ownership mask."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .apartments import _printed_areas, _room_words
from .ocr import is_private
from .room_boundaries import propagate_room_ids, split_room_boundaries
from .types import Apartment, RoomArea, Scale, Word


def measure_rooms(apartments: list[Apartment], labels: np.ndarray, owner: np.ndarray,
                  words: list[Word], scale: Scale, angles: tuple[float, ...] = (), physical: np.ndarray | None = None) -> list[Apartment]:
    pixels_per_m2 = scale.px_per_m ** 2
    measured = []
    for i, apartment in enumerate(apartments):
        mask = (owner == i).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(mask)
        tile = np.s_[y:y + h, x:x + w]
        inside = mask[tile] != 0
        seeds = labels[tile]
        rooms = np.where(inside & np.isin(seeds, apartment.room_ids), seeds, 0).astype(np.float32)
        propagate_room_ids(rooms, inside)
        split_room_boundaries(rooms, inside, scale, angles, None if physical is None else physical[tile])
        pending = inside & (rooms == 0)
        local_words = [replace(word, x0=word.x0 - x, x1=word.x1 - x, y0=word.y0 - y, y1=word.y1 - y)
                       for word in words if x <= (word.x0 + word.x1) / 2 < x + w
                       and y <= (word.y0 + word.y1) / 2 < y + h]
        by_room = _room_words(rooms, local_words)
        ids, counts = np.unique(rooms[rooms != 0], return_counts=True)
        areas = dict(zip(ids.astype(int), counts / pixels_per_m2))
        details = []
        for room in sorted(areas):
            tokens = by_room.get(room, [])
            captions = tuple(dict.fromkeys(word.text for word in tokens
                                           if is_private(word)))
            printed = _printed_areas(tokens)
            details.append(RoomArea(int(room), float(areas[room]), captions, printed[0] if len(printed) == 1 else None))
        measured.append(replace(apartment, room_areas=tuple(details),
                                area_m2=int(inside.sum()) / pixels_per_m2,
                                unassigned_area_m2=int(pending.sum()) / pixels_per_m2))
    return measured


def room_payload(apartment: Apartment) -> dict:
    return {
        "room_areas": [
            {"id": room.id, "area_m2": round(room.area_m2, 3), "labels": list(room.labels),
             "printed_area_m2": room.printed_area_m2}
            for room in apartment.room_areas
        ],
        "unassigned_area_m2": round(apartment.unassigned_area_m2, 3),
    }
