"""Extend a stair landing into a passage bounded by two continuous jambs."""
from __future__ import annotations

import cv2
import numpy as np

from . import config as C
from . import stair_config as S

from .types import Scale


def stair_exit_passages(ink: np.ndarray, stairs: np.ndarray,
                        flights: list[tuple[np.ndarray, np.ndarray]], scale: Scale) -> np.ndarray:
    result = np.zeros(stairs.shape, dtype=bool)
    for core, _ in flights:
        pixels = core * scale.px_per_m
        across, along = pixels[1] - pixels[0], pixels[3] - pixels[0]
        width = round(float(np.linalg.norm(across)))
        across /= np.linalg.norm(across)
        along /= np.linalg.norm(along)
        for edge, step in ((pixels[0], -along), (pixels[3], along)):
            _add_passage(result, ink, stairs, edge, across, step, width, scale)
    return result


def _add_passage(result: np.ndarray, ink: np.ndarray, stairs: np.ndarray, edge: np.ndarray,
                 across: np.ndarray, step: np.ndarray, width: int, scale: Scale) -> None:
    side = scale.px(S.STAIR_EXIT_JAMB_REACH_M)
    overlap = scale.px(S.STAIR_EXIT_OVERLAP_M)
    depth = scale.px(S.STAIR_EXIT_MAX_M) + overlap
    shift = scale.px(C.STAIR_LANDING_PAD_M) - overlap
    origin = edge + step * shift - side * across
    frame = np.column_stack((across, step, origin))
    size = (width + 2 * side + 1, depth)
    flags = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
    tile = cv2.warpAffine(ink, frame, size, flags=flags)
    stair_tile = cv2.warpAffine(stairs, frame, size, flags=flags)
    # Allow one-pixel wobble in the drawn jambs and close short breaks along them.
    slack = cv2.dilate(tile, np.ones((1, 5), np.uint8))
    gap = scale.px(S.STAIR_EXIT_JAMB_GAP_M)
    lines = cv2.morphologyEx(slack, cv2.MORPH_CLOSE, np.ones((2 * (gap // 2) + 1, 1), np.uint8),
                            borderType=cv2.BORDER_REPLICATE)
    # Each jamb must continue from the edge of the existing landing.
    continuous = np.cumprod(lines != 0, axis=0).sum(axis=0)
    left = int(np.argmax(continuous[:2 * side + 1]))
    right = int(np.argmax(continuous[width:])) + width
    end = int(min(continuous[left], continuous[right]))
    gap_width = right - left - 1
    if end < overlap + scale.px(S.STAIR_EXIT_MIN_M) or gap_width < scale.px(S.STAIR_EXIT_WIDTH_MIN_M):
        return
    doorway = np.s_[:, left + 1:right]
    if np.count_nonzero(stair_tile[:overlap][..., left + 1:right]) < 0.65 * overlap * gap_width:
        return
    closed = np.flatnonzero(tile[doorway][:end].mean(axis=1) >= 0.50)
    if end == depth and (not closed.size or int(closed[0]) < end - gap):
        # With no visible jamb ends, a mark halfway down can be a dimension line.
        return
    if closed.size:
        end = int(closed[0])
    if end < overlap + scale.px(S.STAIR_EXIT_MIN_M):
        return
    passage = np.zeros_like(tile)
    passage[:end, left + 1:right] = 1
    corners = cv2.transform(np.array([[[0., 0.], [size[0], 0.], [size[0], depth], [0., depth]]]), frame)[0]
    x, y, w, h = cv2.boundingRect(corners.astype(np.float32))
    x0, x1 = max(0, x), min(result.shape[1], x + w)
    y0, y1 = max(0, y), min(result.shape[0], y + h)
    if x0 < x1 and y0 < y1:
        local = frame - np.array([[0, 0, x0], [0, 0, y0]])
        result[y0:y1, x0:x1] |= cv2.warpAffine(passage, local, (x1 - x0, y1 - y0),
                                               flags=cv2.INTER_NEAREST) != 0
