"""Decide whether a plan labels its rooms with floor-area captions (B.F. …) reliably enough to group by them.

A raw caption count fails once OCR reads a large sheet well: an old scan with a few readable B.F. captions
would switch to the caption-driven grouping meant for CAD drawings where nearly every room has one.
"""
from __future__ import annotations

import numpy as np

from . import config as C
from .ocr import has_floor_prefix
from .types import RoomMap, Scale, Word


def floor_caption_coverage(rooms: RoomMap, words: list[Word], scale: Scale) -> float:
    """Share of indoor rooms of at least FLOOR_CAPTION_ROOM_MIN_M2 that contain a floor caption."""
    labels = np.where(rooms.exterior, 0, rooms.labels)
    if not labels.any():
        return 0.0
    areas = np.bincount(labels.ravel()) / scale.px_per_m ** 2
    big = {room for room in range(1, len(areas)) if areas[room] >= C.FLOOR_CAPTION_ROOM_MIN_M2}
    if not big:
        return 0.0
    height, width = labels.shape
    captioned = set()
    for word in words:
        x, y = int((word.x0 + word.x1) / 2), int((word.y0 + word.y1) / 2)
        if has_floor_prefix(word.text) and 0 <= x < width and 0 <= y < height:
            captioned.add(int(labels[y, x]))
    return len(big & captioned) / len(big)


def uses_floor_captions(rooms: RoomMap, words: list[Word], scale: Scale) -> bool:
    """Caption-driven grouping only when most rooms carry a caption."""
    return floor_caption_coverage(rooms, words, scale) >= C.FLOOR_PLAN_MIN_CAPTION_COVERAGE
