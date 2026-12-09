"""Paper inside a wall stays white: between two straight parallel wall lines, or a line and the outside.

Gaps in scanned wall lines let room labels leak into double-wall cavities and hatched wall
cores, and thin wall lines are reclaimed into the room next to them. Whatever the cause,
floor paper never lies within a few centimetres of a straight wall line on both sides.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import config as C
from .fixtures import Fixture
from .types import Scale


def wall_cavities(owner: np.ndarray, ink: np.ndarray, exterior: np.ndarray,
                  fixtures: tuple[Fixture, ...], scale: Scale, angles: tuple[float, ...]) -> np.ndarray:
    """Painted paper enclosed by straight ink lines (or a line and the outside): wall, not floor."""
    solid = (ink != 0).astype(np.uint8)
    inside = np.zeros(owner.shape, dtype=bool)
    directions = _directions(angles)
    outside = exterior.astype(np.uint8)
    width = scale.px(C.WALL_CAVITY_WIDTH_M)
    long_sides = {}
    for angle in directions:
        lines = _straight_runs(solid, angle, scale)
        cavity = _sandwiched(lines | outside, angle + math.pi / 2, width)
        long_sides[angle] = cavity
        inside |= cavity
    facade = cv2.dilate(outside, _disk(scale.px(C.WALL_CAVITY_WIDTH_M * 1.6))) != 0
    returns = np.zeros_like(inside)
    for index, angle in enumerate(directions):
        # A short return runs between longer perpendicular sides of the facade.
        perpendicular = directions[(index + len(directions) // 2) % len(directions)]
        ends = cv2.dilate((long_sides[perpendicular] & facade).astype(np.uint8), _disk(width)) != 0
        lines = _straight_runs(solid, angle, scale, short=True)
        short = _sandwiched(lines, angle + math.pi / 2, width, min_reach=scale.px(0.055))
        returns |= _facade_returns(short & facade & ~inside, ends, angle, scale)
    inside |= returns
    candidates = inside & (solid == 0) & (owner >= 0)
    return candidates & ~_rims(candidates, solid, scale) & ~_fixture_zone(fixtures, owner.shape, scale)


def _facade_returns(short: np.ndarray, ends: np.ndarray, angle: float, scale: Scale) -> np.ndarray:
    result = np.zeros_like(short)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(short.astype(np.uint8), connectivity=8)
    for idx, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < scale.px(0.12) ** 2 or max(w, h) > scale.px(1.0):
            continue
        box = np.s_[y:y + h, x:x + w]
        component = labels[box] == idx
        rows, cols = np.nonzero(component)
        along = cols * math.cos(angle) + rows * math.sin(angle)
        span = along.max() - along.min()
        if span < scale.px(0.25):
            continue
        support = ends[box][component]
        reach = scale.px(0.12)
        if support[along <= along.min() + reach].any() and support[along >= along.max() - reach].any():
            result[box] |= component
    return result


def _disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _directions(angles: tuple[float, ...]) -> list[float]:
    folded = {round(a % (math.pi / 2), 3) for a in (0.0, *angles)}
    return sorted({d for a in folded for d in (a, a + math.pi / 2)})


def _line_kernel(angle: float, length: int, *, centered: bool) -> tuple[np.ndarray, tuple[int, int]]:
    size = 2 * length + 1
    kernel = np.zeros((size, size), dtype=np.uint8)
    dx, dy = length * math.cos(angle), length * math.sin(angle)
    start = (round(length - dx), round(length - dy)) if centered else (length, length)
    cv2.line(kernel, start, (round(length + dx), round(length + dy)), 1)
    return kernel, (length, length)


def _straight_runs(solid: np.ndarray, angle: float, scale: Scale, *, short: bool = False) -> np.ndarray:
    """Thin ink lines that run straight along `angle` for at least WALL_CAVITY_LINE_M.

    Ink thicker across than a drawn line (solid wall cores, caption words) is no cavity side.
    """
    across, _ = _line_kernel(angle + math.pi / 2, max(1, scale.px(C.WALL_CAVITY_LINE_MAX_THICK_M) // 2),
                             centered=True)
    thin = solid & (cv2.morphologyEx(solid, cv2.MORPH_OPEN, across) == 0)
    gap_m = C.WALL_CAVITY_RETURN_GAP_M if short else C.WALL_CAVITY_LINE_GAP_M
    gap, _ = _line_kernel(angle, max(1, scale.px(gap_m) // 2), centered=True)
    # A scanned line wobbles by a pixel over a metre: widen it before fitting the straight run.
    closed = cv2.dilate(cv2.morphologyEx(thin, cv2.MORPH_CLOSE, gap), np.ones((3, 3), np.uint8))
    length = C.WALL_CAVITY_RETURN_M if short else C.WALL_CAVITY_LINE_M
    run, _ = _line_kernel(angle, max(1, scale.px(length) // 2), centered=True)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, run, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return opened if short else opened & solid


def _sandwiched(barrier: np.ndarray, normal: float, width: int, *, min_reach: int = 1) -> np.ndarray:
    """Pixels with barrier ahead and behind along `normal`, the two distances adding up to `width` px."""
    out = np.zeros(barrier.shape, dtype=bool)
    for step in range(min_reach, width - min_reach, C.WALL_CAVITY_STEP_PX):
        out |= (_reach(barrier, normal, step, min_reach) &
                _reach(barrier, normal + math.pi, width - 1 - step, min_reach))
    return out


def _reach(barrier: np.ndarray, direction: float, length: int, min_reach: int) -> np.ndarray:
    kernel, anchor = _line_kernel(direction, length, centered=False)
    if min_reach > 1:
        cv2.circle(kernel, anchor, min_reach - 1, 0, thickness=-1)
    return cv2.dilate(barrier, kernel, anchor=anchor) != 0


def _rims(clear: np.ndarray, solid: np.ndarray, scale: Scale) -> np.ndarray:
    """Strips along a small paper cell closed by ink: the rim of an undetected bathtub, not a wall.

    Rooms reach each other through door gaps, so only a fixture interior is closed by ink alone.
    """
    _, cells, stats, _ = cv2.connectedComponentsWithStats(((solid == 0) & ~clear).astype(np.uint8), connectivity=4)
    low, high = (area * scale.px_per_m ** 2 for area in C.WALL_CAVITY_RIM_HOLE_M2)
    height, width = clear.shape
    x, y, w, h, area = stats.T
    closed = (x > 0) & (y > 0) & (x + w < width) & (y + h < height) & (low <= area) & (area <= high)
    closed[0] = False
    if not closed.any():
        return np.zeros_like(clear)
    reach = 2 * scale.px(C.WALL_CAVITY_WIDTH_M) + 1
    near = cv2.dilate(closed[cells].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    return clear & (near != 0)


def _fixture_zone(fixtures: tuple[Fixture, ...], shape: tuple[int, ...], scale: Scale) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for fixture in fixtures:
        cv2.fillConvexPoly(mask, np.rint(fixture.outline).astype(np.int32), 1)
    margin = 2 * scale.px(C.WALL_CAVITY_FIXTURE_MARGIN_M) + 1
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin))) != 0
