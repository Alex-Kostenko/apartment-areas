"""Merge a bathtub's interior cell into the single room that encloses the tub (T26)."""
from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from . import room_config as RC
from .fixtures import Fixture
from .types import Scale


def _tub_mask(fixture: Fixture, shape: tuple[int, int], x: int, y: int) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    corners = np.rint(np.asarray(fixture.outline, dtype=float) - (x, y)).astype(np.int32)
    cv2.fillPoly(mask, [corners], 1)
    return mask


def _enclosing_room(rooms: np.ndarray, tub: np.ndarray, cell: int, scale: Scale) -> int | None:
    """The one room owning the ring around the tub, or None when the ring is ambiguous."""
    reach = max(1, int(round(scale.px(RC.TUB_RING_M))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    ring = (cv2.dilate(tub, kernel) != 0) & (tub == 0)
    labels = rooms[ring]
    labels = labels[(labels > 0) & (labels != cell)].astype(int)
    if labels.size == 0:
        return None
    ids, counts = np.unique(labels, return_counts=True)
    shares = counts / counts.sum()
    best = int(np.argmax(shares))
    others = np.delete(shares, best)
    if shares[best] < RC.TUB_RING_MIN_SHARE or (others.size and others.max() > RC.TUB_RING_OTHER_MAX_SHARE):
        return None
    return int(ids[best])


def merge_tub_cells(rooms: np.ndarray, fixtures: Iterable[Fixture], x: int, y: int,
                    scale: Scale) -> np.ndarray:
    """Return rooms where each tub-interior cell is relabelled to its enclosing room."""
    merged = rooms.copy()
    limit = RC.TUB_CELL_MAX_M2 * scale.px_per_m ** 2
    for fixture in fixtures:
        if fixture.kind != "bathtub":
            continue
        tub = _tub_mask(fixture, merged.shape, x, y)
        ids, counts = np.unique(merged[(tub != 0) & (merged > 0)], return_counts=True)
        for cell, inside in zip(ids.astype(int), counts):
            size = int(np.count_nonzero(merged == cell))
            if size > limit or inside < RC.TUB_CELL_INSIDE_SHARE * size:
                continue
            target = _enclosing_room(merged, tub, cell, scale)
            if target is not None:
                merged[merged == cell] = target
    return merged
