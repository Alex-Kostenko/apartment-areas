"""Room detection by closing door gaps between wall corners.

Adapted from RunOrVeith's answer https://stackoverflow.com/a/54277790 (CC BY-SA 4.0). The idea is the same: find the
corners of the wall drawing with a Harris detector and join corners that share a row or a column with a straight line,
which closes door and window gaps; the free space that is left splits into rooms.

Changes needed to run it on real scans:
  * OpenCV 4 API (findContours returns two values) - here no contours are needed at all;
  * wall noise is removed with a component filter instead of filling external contours, because the outer walls of a
    plan form one closed ring and filling its contour would paint the whole building as wall;
  * a line is drawn only when it really closes a gap: the wall continues behind both of its ends and it crosses free
    space. Two unrelated corners that merely line up inside a room therefore do not cut it;
  * the lines are vectorised per row/column and drawn a few pixels thick, so 4-connected labelling cannot leak.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CORNER_BLOCK = 2
CORNER_APERTURE = 3
HARRIS_K = 0.04
NOISE_WALL_M2 = 0.03
CLOSURE_THICKNESS_PX = 3
BEHIND_PX = 4


@dataclass(frozen=True)
class RoomDetection:
    """`sealed` is wall plus closing lines, `closure` only the added lines; labels count free regions (0 = sealed)."""

    sealed: np.ndarray
    closure: np.ndarray
    labels: np.ndarray
    count: int
    stats: np.ndarray


def _drop_small_walls(walls: np.ndarray, ppm: float) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats((walls != 0).astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= NOISE_WALL_M2 * ppm * ppm
    return keep[labels]


def _corners(free: np.ndarray, threshold: float) -> np.ndarray:
    response = cv2.cornerHarris(np.where(free, 255, 0).astype(np.uint8), CORNER_BLOCK, CORNER_APERTURE, HARRIS_K)
    response = cv2.dilate(response, None)
    return response > threshold * response.max()


def _wall_behind(wall_line: np.ndarray, start: int, end: int) -> bool:
    """True when the wall carries on past both ends of the span [start, end] along this line."""
    before = wall_line[max(0, start - BEHIND_PX):start]
    after = wall_line[end + 1:end + 1 + BEHIND_PX]
    return before.size > 0 and after.size > 0 and before.mean() >= 0.5 and after.mean() >= 0.5


def _close_lines(wall: np.ndarray, corners: np.ndarray, max_len: int) -> np.ndarray:
    """Closing lines along rows (transpose both inputs to do columns)."""
    closure = np.zeros_like(wall)
    for y in range(wall.shape[0]):
        xs = np.flatnonzero(corners[y])
        if xs.size < 2:
            continue
        for x1, x2 in zip(xs[:-1], xs[1:]):
            if not 1 < x2 - x1 <= max_len:
                continue
            span = wall[y, x1 + 1:x2]
            if span.all() or not _wall_behind(wall[y], x1, x2):
                continue
            closure[y, x1:x2 + 1] = True
    return closure


def detect_rooms(walls: np.ndarray, ppm: float, corners_threshold: float = 0.1, closing_max_m: float = 1.3) -> RoomDetection:
    """Split the free space of a wall mask into rooms by closing gaps up to `closing_max_m` between wall corners."""
    if not 0 <= corners_threshold <= 1:
        raise ValueError("corners_threshold must be between 0 and 1.")
    wall = _drop_small_walls(walls, ppm)
    corners = _corners(~wall, corners_threshold)
    max_len = max(2, round(closing_max_m * ppm))
    lines = _close_lines(wall, corners, max_len) | _close_lines(wall.T, corners.T, max_len).T
    thick = cv2.dilate(lines.astype(np.uint8), np.ones((CLOSURE_THICKNESS_PX,) * 2, np.uint8)) != 0
    closure = thick & ~wall
    sealed = wall | closure
    count, labels, stats, _ = cv2.connectedComponentsWithStats((~sealed).astype(np.uint8), connectivity=4)
    return RoomDetection(sealed, closure, labels, count, stats)
