"""Render-only label regions: the best axis-aligned box of label aspect inside a measured room.

A box wider than tall is a horizontal badge; a box taller than wide (``x1 - x0 < y1 - y0``) holds a
badge rotated by 90 degrees. Vertical boxes exist so thin service rooms still get a label.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .render import min_badge_height
from .types import Apartment, RoomArea, Scale

LABEL_ASPECT = 4.0      # long side / short side of a "12.3 m2" badge
MIN_HEIGHT_PX = 7       # fallback short side when the caller gives no text-derived minimum
MAX_HEIGHT_M = 0.28     # larger boxes are never needed: the text size is capped


def _search(crop: np.ndarray, min_height: int, max_height: int) -> tuple[int, int, int, int] | None:
    """Largest ``LABEL_ASPECT`` box inside ``crop`` as ``(height, width, left, top)``, crop-local.

    Among placements of that size the one nearest the deepest point of the room is chosen.
    """
    bh, bw = crop.shape

    def fits(height: int):
        width = int(round(LABEL_ASPECT * height))
        if height > bh or width > bw:
            return None
        kernel = np.ones((height, width), np.uint8)
        free = cv2.erode(crop, kernel, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        return (width, free) if free.any() else None

    low, high, best = min_height, min(max_height, bh), None
    while low <= high:  # fitting is monotone in height
        mid = (low + high) // 2
        found = fits(mid)
        if found:
            best, low = (mid, *found), mid + 1
        else:
            high = mid - 1
    if best is None:
        return None
    height, width, free = best
    depth = cv2.distanceTransform(np.pad(crop, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    rows, cols = np.nonzero(free)
    pick = int(np.argmax(depth[rows + height // 2, cols + width // 2]))
    return height, width, int(cols[pick]), int(rows[pick])


def safe_label_box(mask: np.ndarray, x: int, y: int, max_height: int,
                   min_height: int = MIN_HEIGHT_PX) -> tuple[int, int, int, int] | None:
    """Best badge box fully inside ``mask`` (room-local), horizontal unless vertical gives more text height.

    ``min_height`` is the smallest badge short side that still holds readable text.
    ``(x, y)`` is the mask origin in the full image.
    """
    bx, by, bw, bh = cv2.boundingRect(mask.astype(np.uint8))
    if bw == 0:
        return None
    crop = np.ascontiguousarray(mask[by:by + bh, bx:bx + bw].astype(np.uint8))
    horizontal = _search(crop, min_height, max_height)
    vertical = _search(np.ascontiguousarray(crop.T), min_height, max_height)
    ox, oy = x + bx, y + by
    if horizontal and (vertical is None or horizontal[0] >= vertical[0]):
        height, width, left, top = horizontal
        return ox + left, oy + top, ox + left + width, oy + top + height
    if vertical:
        height, width, left, top = vertical  # transposed: x and y swap back
        return ox + top, oy + left, ox + top + height, oy + left + width
    return None


def attach_label_boxes(details: list[RoomArea], rooms: np.ndarray, inside: np.ndarray, x: int, y: int,
                       scale: Scale, *blocked: np.ndarray | None) -> list[RoomArea]:
    """Rooms with ``label_box``; ``blocked`` masks (walls, thresholds) are never covered."""
    free = inside.copy()
    for mask in blocked:
        if mask is not None:
            free &= ~mask
    max_height = scale.px(MAX_HEIGHT_M)
    min_height = min(min_badge_height(scale.px_per_m), max_height)
    return [replace(room, label_box=safe_label_box(free & (rooms == room.id), x, y, max_height, min_height))
            for room in details]


def shift_label_boxes(apartments: list[Apartment], dx: int, dy: int) -> list[Apartment]:
    """Move panel-local label boxes into sheet coordinates."""
    def moved(room: RoomArea) -> RoomArea:
        if room.label_box is None:
            return room
        x0, y0, x1, y1 = room.label_box
        return replace(room, label_box=(x0 + dx, y0 + dy, x1 + dx, y1 + dy))

    return [replace(a, room_areas=tuple(moved(r) for r in a.room_areas)) for a in apartments]
