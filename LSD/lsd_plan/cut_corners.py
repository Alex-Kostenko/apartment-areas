"""Room corners cut off by a straight chord (door swing, exterior seal) go back to the room.

A false door chord or an exterior seal drawn across a room corner leaves a wedge of floor
smaller than a room. The wedge is bounded by wall ink and by the floor of exactly one
apartment across the chord; it never touches the outside or a stairwell.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import config as C
from .types import Scale

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def fill_cut_corners(owner: np.ndarray, walls: np.ndarray, exterior: np.ndarray,
                     stairs: np.ndarray, scale: Scale) -> np.ndarray:
    """Return a copy of `owner` with chord-cut corner wedges given to the bordering apartment."""
    free = (owner < 0) & (walls == 0) & ~exterior & (stairs == 0)
    _, components, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    limit = C.CUT_CORNER_MAX_M2 * scale.px_per_m ** 2
    blocked = exterior | (stairs != 0)
    out = owner.copy()
    for index in np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] <= limit) + 1:
        box = _padded_box(stats[index], owner.shape)
        piece = components[box] == index
        winner = _wedge_owner(piece, owner[box], walls[box] != 0, blocked[box], scale)
        if winner is not None:
            tile = out[box]
            tile[piece] = winner
    return out


def _padded_box(stat: np.ndarray, shape: tuple[int, ...]) -> tuple[slice, slice]:
    x, y, w, h, _ = stat
    return (slice(max(0, y - 1), min(shape[0], y + h + 1)), slice(max(0, x - 1), min(shape[1], x + w + 1)))


def _wedge_owner(piece: np.ndarray, owner: np.ndarray, walls: np.ndarray, blocked: np.ndarray,
                 scale: Scale) -> int | None:
    if not _compact(piece, scale):
        return None
    ring = (cv2.dilate(piece.astype(np.uint8), _CROSS) != 0) & ~piece & ~walls
    if not ring.any() or blocked[ring].any():
        return None
    neighbors = np.unique(owner[ring])
    return int(neighbors[0]) if neighbors.size == 1 and neighbors[0] >= 0 else None


def _compact(piece: np.ndarray, scale: Scale) -> bool:
    """Wide and short, measured on the shape itself so diagonal wedges qualify too."""
    padded = np.pad(piece.astype(np.uint8), 1)
    width = 2 * float(cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE).max())
    return width >= scale.px(C.CUT_CORNER_MIN_WIDTH_M) and piece.sum() <= C.CUT_CORNER_MAX_ASPECT * width ** 2
