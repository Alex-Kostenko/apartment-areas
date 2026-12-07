"""Extract thick structural ink and bridge openings along wall directions."""
from __future__ import annotations

import math
from typing import Iterable

import cv2
import numpy as np

from .config import (OPENING_MAX_M, PAIR_STUB_MIN_LEN_M, STRUCTURAL_MIN_EXT_M,
                     STRUCTURAL_OPEN_M)
from .types import Scale


def structural_walls(ink: np.ndarray, scale: Scale) -> np.ndarray:
    """Keep thick, sufficiently extended connected components of drawing ink."""
    binary = (ink != 0).astype(np.uint8)
    thickness = max(2, scale.px(STRUCTURAL_OPEN_M))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
    anchor = thickness // 2
    opened = cv2.erode(binary, kernel, anchor=(anchor, anchor))
    opposite = thickness - 1 - anchor
    opened = cv2.dilate(opened, cv2.flip(kernel, -1), anchor=(opposite, opposite))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = extent >= STRUCTURAL_MIN_EXT_M * scale.px_per_m
    keep[0] = False
    return keep[labels].astype(np.uint8)


def _line_kernel(angle, span):
    dx = round(span * math.cos(angle))
    dy = round(span * math.sin(angle))
    x, y = abs(dx), abs(dy)
    start = (max(0, -dx), max(0, -dy))
    end = (max(0, dx), max(0, dy))
    kernel = np.zeros((y + 1, x + 1), dtype=np.uint8)
    cv2.line(kernel, start, end, 1)
    return kernel


def _morph_pair(mask, kernel, first, second):
    height, width = kernel.shape
    anchor = (width // 2, height // 2)
    opposite = (width - 1 - anchor[0], height - 1 - anchor[1])
    filtered = first(mask, kernel, anchor=anchor, borderType=cv2.BORDER_CONSTANT,
                     borderValue=0)
    return second(filtered, cv2.flip(kernel, -1), anchor=opposite,
                  borderType=cv2.BORDER_CONSTANT, borderValue=0)


def wall_mask(ink: np.ndarray, band_mask: np.ndarray, scale: Scale,
              angles: Iterable[float]) -> np.ndarray:
    """Union structural ink and bands, closing gaps along wall angles in radians."""
    return wall_masks(ink, band_mask, scale, angles)[0]


def opening_mask(ink: np.ndarray, band_mask: np.ndarray, scale: Scale,
                 angles: Iterable[float]) -> np.ndarray:
    """Return only the pixels added by directional closing."""
    return wall_masks(ink, band_mask, scale, angles)[1]


def wall_masks(ink: np.ndarray, band_mask: np.ndarray, scale: Scale,
               angles: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Build the wall and opening masks together to reuse the directional closing."""
    if ink.shape != band_mask.shape:
        raise ValueError("ink and band_mask must have the same shape")
    base = structural_walls(ink, scale) | (band_mask != 0)
    result = base.copy()
    gap = int(OPENING_MAX_M * scale.px_per_m)
    support = scale.px(PAIR_STUB_MIN_LEN_M)
    directions = [0.0, math.pi / 2]
    for angle in angles:
        directions.extend((angle, angle + math.pi / 2))
    for angle in directions:
        # Require aligned wall ink before bridging, so a V corner stays open.
        aligned = _morph_pair(base, _line_kernel(angle, support), cv2.erode, cv2.dilate)
        closed = _morph_pair(aligned, _line_kernel(angle, gap), cv2.dilate, cv2.erode)
        result |= closed
    return result, result & (base == 0)
