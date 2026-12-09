"""Interior wall evidence for repeated-apartment candidates (pure functions).

Silhouettes alone cannot prove equal partitioning, so two candidates must also share
persistent interior wall tracks: long straight wall runs away from the perimeter band,
compared on the same rigid transform as the silhouette, in both directions.
"""
from __future__ import annotations

import cv2
import numpy as np

from .repeat_config import (CELL_M, MIN_STROKE_M, MIN_TRACK_AREA_M2, MIN_TRACK_MATCH,
                            PERIMETER_BAND_M, RELAXED_OUTLINE_IOU, RELAXED_TRACK_MAX,
                            RELAXED_TRACK_MIN, RELAXED_TRACK_TOL_M, TRACK_CELL_FILL,
                            TRACK_TOL_M)
from .types import Scale


def _odd(pixels: float) -> int:
    return max(1, int(round(pixels))) | 1


def _run_kernel(length: int, horizontal: bool) -> np.ndarray:
    return np.ones((1, length) if horizontal else (length, 1), np.uint8)


def long_strokes(walls: np.ndarray, scale: Scale) -> np.ndarray:
    """Wall pixels lying on straight horizontal or vertical runs of at least MIN_STROKE_M."""
    solid = (walls != 0).astype(np.uint8)
    run = _odd(MIN_STROKE_M * scale.px_per_m)
    found = np.zeros_like(solid)
    for horizontal in (True, False):
        kernel = _run_kernel(run, horizontal)
        found |= cv2.dilate(cv2.erode(solid, kernel), kernel)
    return found.astype(bool)


def interior_region(footprint: np.ndarray, scale: Scale) -> np.ndarray:
    """Footprint without its perimeter band (the band is padded so edges erode too)."""
    side = _odd(2 * PERIMETER_BAND_M * scale.px_per_m)
    padded = np.pad(footprint.astype(np.uint8), side)
    eroded = cv2.erode(padded, np.ones((side, side), np.uint8))
    return eroded[side:-side, side:-side].astype(bool)


def interior_tracks(walls: np.ndarray, footprint: np.ndarray, scale: Scale) -> np.ndarray:
    """Persistent interior wall tracks at full resolution (same shape as the inputs)."""
    return long_strokes(walls, scale) & interior_region(footprint, scale)


def to_cells(tracks: np.ndarray, scale: Scale) -> np.ndarray:
    """Common fixed downsampling to CELL_M cells; same grid as the silhouette."""
    factor = CELL_M * scale.px_per_m
    size = (max(1, int(round(tracks.shape[1] / factor))), max(1, int(round(tracks.shape[0] / factor))))
    return cv2.resize(tracks.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= TRACK_CELL_FILL


def has_evidence(cells: np.ndarray) -> bool:
    return cells.sum() * CELL_M * CELL_M >= MIN_TRACK_AREA_M2


def _coverage(source: np.ndarray, target: np.ndarray, tol: int) -> float:
    side = 2 * tol + 1
    near = cv2.dilate(target.astype(np.uint8), np.ones((side, side), np.uint8)) != 0
    return float(np.count_nonzero(source & near)) / max(1, int(source.sum()))


def shifted(cells: np.ndarray, shape: tuple[int, int], dy: int, dx: int) -> np.ndarray:
    """Place ``cells`` at offset (dy, dx) inside a zero canvas of ``shape`` (clipped)."""
    canvas = np.zeros(shape, dtype=bool)
    h, w = min(cells.shape[0], shape[0] - dy), min(cells.shape[1], shape[1] - dx)
    if h > 0 and w > 0:
        canvas[dy: dy + h, dx: dx + w] = cells[:h, :w]
    return canvas


def tracks_agree(a: np.ndarray, b: np.ndarray, dy: int, dx: int, pad: int, iou: float = 0.0) -> bool:
    """Both-direction track agreement with ``b`` moved by (dy, dx) relative to ``a``.

    ``a`` sits at offset ``pad`` in the shared canvas, matching the silhouette search.
    Absent evidence on either side is a rejection, never an assumption. Both coverages must
    reach MIN_TRACK_MATCH; only with an outline ``iou`` >= RELAXED_OUTLINE_IOU is one extra
    unilateral track tolerated (min >= RELAXED_TRACK_MIN and max >= RELAXED_TRACK_MAX).
    """
    if not (has_evidence(a) and has_evidence(b)):
        return False
    shape = (max(a.shape[0], b.shape[0]) + 2 * pad, max(a.shape[1], b.shape[1]) + 2 * pad)
    fixed, moved = shifted(a, shape, pad, pad), shifted(b, shape, dy, dx)
    tol = max(1, int(round(TRACK_TOL_M / CELL_M)))
    cover = (_coverage(fixed, moved, tol), _coverage(moved, fixed, tol))
    if min(cover) >= MIN_TRACK_MATCH:
        return True
    if iou < RELAXED_OUTLINE_IOU:
        return False
    wide = max(tol, int(round(RELAXED_TRACK_TOL_M / CELL_M)))
    if wide > tol:
        cover = (_coverage(fixed, moved, wide), _coverage(moved, fixed, wide))
    return min(cover) >= RELAXED_TRACK_MIN and max(cover) >= RELAXED_TRACK_MAX
