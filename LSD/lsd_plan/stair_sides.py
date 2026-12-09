"""Prevent a stair's side allowance from wrapping around the ends of a wall."""
from __future__ import annotations

import cv2
import numpy as np

from . import config as C
from .types import Scale


def _side_walls(barrier: np.ndarray, box: np.ndarray, scale: Scale) -> tuple[np.ndarray, np.ndarray]:
    """Sample continuous side walls in the flight's own coordinate frame."""
    across, along = box[1] - box[0], box[3] - box[0]
    width, length = np.linalg.norm(across), np.linalg.norm(along)
    size = (int(np.ceil(width)) + 1, int(np.ceil(length)) + 1)
    frame = np.column_stack((across / (size[0] - 1), along / (size[1] - 1), box[0]))
    tile = cv2.warpAffine(barrier, frame, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    span = 2 * (scale.px(C.STAIR_SIDE_WALL_RUN_M) // 2) + 1
    walls = cv2.morphologyEx(tile, cv2.MORPH_OPEN, np.ones((span, 1), dtype=np.uint8))
    return walls, frame


def _side_shadows(barrier: np.ndarray, core: np.ndarray, box: np.ndarray, scale: Scale
                  ) -> tuple[tuple[slice, slice], np.ndarray]:
    sides, frame = _side_walls(barrier, box, scale)
    width = sides.shape[1]
    axis = (box[1] - box[0]) / np.linalg.norm(box[1] - box[0])
    side_pad = float((core[0] - box[0]) @ axis)
    reach = min(width // 2, scale.px(C.STAIR_CORE_WALL_MARGIN_M) + int(np.ceil(side_pad)))
    # Sweep from the tread ends outward. A landing can reach around a wall's
    # endpoint, but should not reserve the adjacent room floor behind its face.
    left = np.maximum.accumulate(sides[:, :reach][:, ::-1], axis=1)[:, ::-1]
    right = np.maximum.accumulate(sides[:, -reach:], axis=1)
    shadow = np.column_stack((left, np.zeros((len(sides), width - 2 * reach), np.uint8), right))
    corners = np.rint(box).astype(np.int32)
    x, y, w, h = cv2.boundingRect(corners)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, barrier.shape[1]), min(y + h, barrier.shape[0])
    if x1 <= x0 or y1 <= y0:
        return (slice(0, 0), slice(0, 0)), np.zeros((0, 0), dtype=bool)
    tile_frame = frame - np.array([[0, 0, x0], [0, 0, y0]])
    cut = cv2.warpAffine(shadow, tile_frame, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST)
    coverage = cv2.fillConvexPoly(np.zeros_like(cut), corners - np.array([x0, y0], dtype=np.int32), 1)
    return (slice(y0, y1), slice(x0, x1)), (coverage != 0) & (cut == 0)


def clip_side_allowance(barrier: np.ndarray, flights: list[tuple[np.ndarray, np.ndarray]],
                        scale: Scale) -> np.ndarray:
    """Union each flight's padded footprint after clipping across its side walls."""
    allowed = np.zeros(barrier.shape, dtype=bool)
    for core, box in flights:
        tile, clear = _side_shadows(barrier, core * scale.px_per_m, box * scale.px_per_m, scale)
        allowed[tile] |= clear
    return allowed


def fill_stair_side_strips(owner: np.ndarray, spill: np.ndarray, gray: np.ndarray,
                           exterior: np.ndarray) -> np.ndarray:
    """Give each strip of room-side floor to its sole adjacent apartment."""
    candidates = spill & (owner < 0) & (gray >= C.FILL_EDGE_INK_MAX_GRAY) & ~exterior
    if not candidates.any():
        return owner
    count, labels = cv2.connectedComponents(candidates.astype(np.uint8), connectivity=4)
    lowest = np.full(count, np.iinfo(owner.dtype).max, dtype=owner.dtype)
    highest = np.full(count, -1, dtype=owner.dtype)
    for strips, neighbors in (
        (labels[1:], owner[:-1]), (labels[:-1], owner[1:]),
        (labels[:, 1:], owner[:, :-1]), (labels[:, :-1], owner[:, 1:]),
    ):
        contact = (strips > 0) & (neighbors >= 0)
        np.minimum.at(lowest, strips[contact], neighbors[contact])
        np.maximum.at(highest, strips[contact], neighbors[contact])
    assigned = np.where(lowest == highest, highest, -1)
    return np.where(candidates, assigned[labels], owner)
