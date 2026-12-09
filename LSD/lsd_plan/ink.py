"""Extract dark drawing strokes from grayscale pixels."""
from __future__ import annotations

import cv2
import numpy as np

from .config import INK_ADAPTIVE_BLOCK_PX, INK_ADAPTIVE_CONTRAST, INK_MIN_COMPONENT_PX
from .plan_io import InputError


def _remove_speckles(mask):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= INK_MIN_COMPONENT_PX
    keep[0] = False
    return keep[labels].astype(np.uint8)


def ink_map(gray: np.ndarray) -> np.ndarray:
    """Return a binary uint8 mask, preserving connected thin strokes."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise InputError("gray must be a nonempty 2D uint8 image")
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    cleaned = _remove_speckles(mask)
    if cleaned.any():
        return cleaned
    adaptive = cv2.adaptiveThreshold(
        gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
        INK_ADAPTIVE_BLOCK_PX, INK_ADAPTIVE_CONTRAST,
    )
    return _remove_speckles(adaptive)
