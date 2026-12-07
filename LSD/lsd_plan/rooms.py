"""Label interior connected components of a wall mask."""
from __future__ import annotations

import math
from typing import Iterable, Optional

import cv2
import numpy as np

from .config import (EXTERIOR_MAX_M2, EXTERIOR_MIN_COMPACTNESS, EXTERIOR_SEAL_M,
                     MIN_ROOM_M2)
from .types import RoomMap, Scale
from .walls import _line_kernel, _morph_pair


def _border_components(components: np.ndarray, count: int) -> np.ndarray:
    touches = np.zeros(count, dtype=bool)
    touches[components[0, :]] = touches[components[-1, :]] = True
    touches[components[:, 0]] = touches[components[:, -1]] = True
    touches[0] = False
    return touches


def _seal_exterior(walls: np.ndarray, scale: Scale, angles: Iterable[float]) -> np.ndarray:
    span = scale.px(EXTERIOR_SEAL_M)
    sealed = walls.copy()
    directions = {0.0, math.pi / 2}
    for angle in angles:
        directions.update((angle % math.pi, (angle + math.pi / 2) % math.pi))
    for angle in sorted(directions):
        kernel = _line_kernel(angle, span)
        sealed |= _morph_pair(walls, kernel, cv2.dilate, cv2.erode)

    # Restrict the extra barriers to free space that originally reached the frame.
    count, original = cv2.connectedComponents(1 - walls, connectivity=4)
    return walls | (sealed & _border_components(original, count)[original])


def find_rooms(wall_mask: np.ndarray, scale: Scale,
               band_mask: Optional[np.ndarray] = None,
               angles: Iterable[float] = ()) -> RoomMap:
    """Seal exterior leaks along wall angles in radians and label four-connected rooms."""
    sealed = _seal_exterior((wall_mask != 0).astype(np.uint8), scale, angles)
    count, components, stats, _ = cv2.connectedComponentsWithStats(1 - sealed, connectivity=4)
    areas = stats[:, cv2.CC_STAT_AREA]
    box_areas = stats[:, cv2.CC_STAT_WIDTH].astype(np.int64) * stats[:, cv2.CC_STAT_HEIGHT]
    outside = _border_components(components, count)
    outside |= ((areas > EXTERIOR_MAX_M2 * scale.px_per_m ** 2)
                & (areas < EXTERIOR_MIN_COMPACTNESS * box_areas))
    outside[0] = False

    interior = (areas >= MIN_ROOM_M2 * scale.px_per_m ** 2) & ~outside
    interior[0] = False
    room_ids = np.flatnonzero(interior)
    lookup = np.zeros(len(stats), dtype=np.int32)
    lookup[room_ids] = np.arange(1, room_ids.size + 1, dtype=np.int32)
    return RoomMap(lookup[components], outside[components], room_ids.size,
                   tuple(map(int, areas[room_ids])))
