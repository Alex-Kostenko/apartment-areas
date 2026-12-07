"""Label interior connected components of a wall mask."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .config import MIN_ROOM_M2, OUTSIDE_MAX_SHARE, OUTSIDE_TOUCH_FRAME
from .types import RoomMap, Scale


def find_rooms(wall_mask: np.ndarray, scale: Scale,
               band_mask: Optional[np.ndarray] = None) -> RoomMap:
    """Label four-connected free space. Wall bands are already in wall_mask."""
    free = (wall_mask == 0).astype(np.uint8)
    _, components, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    areas = stats[:, cv2.CC_STAT_AREA]
    outside = areas > OUTSIDE_MAX_SHARE * free.size
    if OUTSIDE_TOUCH_FRAME:
        outside[components[0, :]] = True
        outside[components[-1, :]] = True
        outside[components[:, 0]] = True
        outside[components[:, -1]] = True
    outside[0] = False

    interior = (areas >= MIN_ROOM_M2 * scale.px_per_m ** 2) & ~outside
    interior[0] = False
    room_ids = np.flatnonzero(interior)
    lookup = np.zeros(len(stats), dtype=np.int32)
    lookup[room_ids] = np.arange(1, room_ids.size + 1, dtype=np.int32)
    return RoomMap(lookup[components], outside[components], room_ids.size,
                   tuple(map(int, areas[room_ids])))
