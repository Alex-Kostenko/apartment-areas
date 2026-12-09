"""Find small paper cells inside stepped and intersecting facade walls."""
from __future__ import annotations

import cv2
import numpy as np

from .types import Scale


def facade_cells(ink: np.ndarray, exterior: np.ndarray, walls: np.ndarray, scale: Scale) -> np.ndarray:
    result = np.zeros(ink.shape, dtype=bool)
    if not exterior.any():
        return result
    near_distance = cv2.distanceTransform((~exterior).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)
    near = near_distance <= scale.px(0.54)
    touches_facade = near_distance <= scale.px(0.28)
    wall_reach = scale.px(0.07)
    border = np.ones((2 * wall_reach + 1,) * 2, np.uint8)
    step = np.ones((3, 3), np.uint8)
    h, w = ink.shape
    min_area = 0.0025 * scale.px_per_m ** 2
    max_area = 0.42 * scale.px_per_m ** 2
    for radius in sorted({scale.px(m) for m in (0.015, 0.03, 0.06)}):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
        _, labels, stats, _ = cv2.connectedComponentsWithStats((closed == 0).astype(np.uint8), connectivity=4)
        x, y, width, height, area = stats.T
        enclosed = ((area >= min_area) & (area <= max_area) & (x > 0) & (y > 0) &
                    (x + width < w) & (y + height < h))
        enclosed[0] = False
        for index in np.flatnonzero(enclosed):
            x0, y0, bw, bh, _ = stats[index]
            pad = max(radius, wall_reach) + 1
            tile = np.s_[max(0, y0 - pad):min(h, y0 + bh + pad), max(0, x0 - pad):min(w, x0 + bw + pad)]
            cell = labels[tile] == index
            if not touches_facade[tile][cell].any() or near[tile][cell].mean() < 0.85:
                continue
            distance = cv2.distanceTransform(cell.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)
            if distance.max() > scale.px(0.16):
                continue
            ring = (cv2.dilate(cell.astype(np.uint8), border) != 0) & ~cell
            if (walls[tile][ring] != 0).mean() < 0.15:
                continue
            # Restore paper lost by closing, within the original drawn edges.
            paper = ink[tile] == 0
            for _ in range(radius):
                cell = (cv2.dilate(cell.astype(np.uint8), step) != 0) & paper
            result[tile] |= cell
    return result
