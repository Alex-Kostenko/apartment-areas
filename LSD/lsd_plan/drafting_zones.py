"""Exclude dimension-line enclosures on red drawings with readable room captions."""
from __future__ import annotations

import cv2
import numpy as np

from .apartments import _room_words
from .ocr import is_living, is_private
from .types import Apartment, RoomMap, Scale, Word


def thick_red_walls(rgb: np.ndarray, scale: Scale) -> np.ndarray | None:
    red, green, blue = rgb[::4, ::4].transpose(2, 0, 1).astype(np.int16)
    if ((red - green >= 18) & (red - blue >= 18)).mean() < 0.015:
        return None
    red, green, blue = rgb.transpose(2, 0, 1)
    strong = (red.astype(np.int16) - np.maximum(green, blue) >= 30).astype(np.uint8)
    size = 2 * scale.px(0.045) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    walls = cv2.morphologyEx(strong, cv2.MORPH_OPEN, kernel)
    return walls if walls.any() else None


def exclude_drafting_zones(rooms: RoomMap, apartments: list[Apartment], words: list[Word],
                           red_walls: np.ndarray, scale: Scale) -> RoomMap:
    by_room = _room_words(rooms.labels, words)
    captions = [tuple(word for room in apartment.room_ids for word in by_room.get(room, ()))
                for apartment in apartments]
    if sum(any(map(is_living, group)) for group in captions) < 2:
        return rooms
    radius = scale.px(0.12)
    near = cv2.dilate(red_walls, np.ones((2 * radius + 1,) * 2, np.uint8)) != 0
    contacts = np.bincount(rooms.labels[near], minlength=rooms.count + 1)
    rejected = (apartment for apartment, group in zip(apartments, captions)
                if not any(map(is_private, group)))
    reject = {room for apartment in rejected
              if sum(contacts[r] for r in apartment.room_ids) <
              0.008 * apartment.area_m2 * scale.px_per_m ** 2
              for room in apartment.room_ids}
    if not reject:
        return rooms
    excluded = np.isin(rooms.labels, list(reject))
    return RoomMap(np.where(excluded, 0, rooms.labels), rooms.exterior | excluded, rooms.count,
                   tuple(0 if i in reject else area for i, area in enumerate(rooms.areas_px, 1)))


def extend_terrace_edges(before: RoomMap, terraces: RoomMap, rgb: np.ndarray, scale: Scale) -> RoomMap:
    """Complete a newly excluded terrace up to an adjacent red end wall."""
    new = terraces.exterior & ~before.exterior & (before.labels > 0)
    if not new.any():
        return terraces
    red, green, blue = rgb.transpose(2, 0, 1)
    red_line = red.astype(np.int16) - np.maximum(green, blue) >= 12
    exterior = terraces.exterior.copy()
    for room in np.unique(before.labels[new]):
        mask = before.labels == room
        if mask.sum() < 2 * scale.px_per_m ** 2:
            continue
        x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
        if width < 2 * height or height > scale.px(1.85):
            continue
        reach = scale.px(1.15)
        for end, direction in ((x, -1), (x + width - 1, 1)):
            start, stop = max(0, end - reach), min(rgb.shape[1], end + reach + 1)
            strip = red_line[y:y + height, start:stop].astype(np.uint8)
            lines = cv2.dilate(strip, np.ones((1, 3), np.uint8)).mean(axis=0) >= 0.86
            columns = np.flatnonzero(lines) + start
            distance = (columns - end) * direction
            hits = columns[distance >= scale.px(0.20)]
            if hits.size:
                wall = hits.min() if direction > 0 else hits.max()
                left, right = sorted((end, wall))
                exterior[y:y + height, left:right + 1] = True
    labels = np.where(exterior, 0, terraces.labels)
    return RoomMap(labels, exterior, terraces.count,
                   tuple(np.bincount(labels.ravel(), minlength=terraces.count + 1)[1:]))


def red_stair_landing(stairs: np.ndarray, red_walls: np.ndarray, scale: Scale) -> np.ndarray:
    """Keep the last strip between the red stairwell jambs unpainted."""
    between = cv2.morphologyEx(red_walls, cv2.MORPH_CLOSE,
                               np.ones((1, 2 * (scale.px(3.1) // 2) + 1), np.uint8))
    near = cv2.dilate((stairs != 0).astype(np.uint8), np.ones((2 * scale.px(0.30) + 1, 1), np.uint8))
    return (between != 0) & (near != 0)
