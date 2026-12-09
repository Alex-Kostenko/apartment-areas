"""Recognize compact counter cells from their caps and dense internal hatch."""
from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np

from . import config as C
from .fill import surrounding_owner
from .types import Scale
from .walls import _line_kernel, _morph_pair


def _caps(ink: np.ndarray, axes: np.ndarray, angle: float, scale: Scale) -> np.ndarray:
    kernel = _line_kernel(angle, scale.px(C.HATCH_CAP_MIN_M))
    opened = _morph_pair(ink, kernel, cv2.erode, cv2.dilate)
    caps = []
    for contour in cv2.findContours(opened, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        along, across = (contour[:, 0] @ axes.T).T
        lo, hi = along.min(), along.max()
        if (scale.px(C.HATCH_CAP_MIN_M) <= hi - lo <= scale.px(C.HATCH_CAP_MAX_M)
                and np.ptp(across) <= scale.px(C.HATCH_CAP_THICK_M)):
            caps.append((lo, hi, (across.min() + across.max()) / 2))
    return np.asarray(caps).reshape(-1, 3)


def _cap_pairs(caps: np.ndarray, scale: Scale) -> Iterator[tuple[float, float, float, float]]:
    low, high = np.array(C.HATCH_CELL_DEPTH_M) * scale.px_per_m
    offset = scale.px(C.HATCH_CAP_OFFSET_M)
    for left, right, top in caps:
        matched = ((caps[:, 2] - top >= low) & (caps[:, 2] - top <= high)
                   & (abs(caps[:, 0] - left) <= offset) & (abs(caps[:, 1] - right) <= offset))
        for other_left, other_right, bottom in caps[matched]:
            yield max(left, other_left), min(right, other_right), top, bottom


def _hatch_score(tile: np.ndarray, scale: Scale) -> float:
    """Measure the pitch of the ink runs, ignoring the outline of the cell."""
    height, width = tile.shape
    inset = round(height * C.HATCH_PROFILE_INSET)
    columns = tile[inset:height - inset].mean(axis=0)
    dark = columns >= C.HATCH_STROKE_SHARE
    edges = np.flatnonzero(np.diff(np.r_[False, dark, False]))
    centers = edges.reshape(-1, 2).mean(axis=1)
    if len(centers) < C.HATCH_MIN_STROKES:
        return 0.0
    pitch = np.diff(centers)
    lo, hi = np.array(C.HATCH_PITCH_M) * scale.px_per_m
    regular = (pitch >= lo) & (pitch <= hi)
    if regular.mean() < C.HATCH_MIN_REGULAR_SHARE:
        return 0.0
    period = np.median(pitch[regular])
    tolerance = C.HATCH_PITCH_TOL_M * scale.px_per_m
    aligned = (abs(pitch - period) <= tolerance) | (abs(pitch - 2 * period) <= tolerance)
    if aligned.mean() < C.HATCH_MIN_REGULAR_SHARE:
        return 0.0
    reach = scale.px(C.HATCH_BORDER_REACH_M)
    interior = columns[reach:-reach]
    contrast = interior.std()
    if interior.mean() < C.HATCH_MIN_INK_SHARE or contrast < C.HATCH_MIN_CONTRAST:
        return 0.0
    caps = min(tile[:reach + 1].max(axis=0).mean(), tile[-reach - 1:].max(axis=0).mean())
    sides = min(tile[:, :reach + 1].max(axis=1).mean(), tile[:, -reach - 1:].max(axis=1).mean())
    if min(caps, sides) < C.HATCH_BORDER_SHARE:
        return 0.0
    return float(caps + sides + regular.mean() + C.HATCH_CONTRAST_WEIGHT * contrast)


def _candidates(ink: np.ndarray, joined: np.ndarray, angle: float, scale: Scale
                ) -> Iterator[tuple[float, np.ndarray]]:
    c, s = np.cos(angle), np.sin(angle)
    axes = np.array([[c, s], [-s, c]])
    caps = _caps(joined, axes, angle, scale)
    minimum_width = max(scale.px(C.HATCH_CAP_MIN_M), 2 * scale.px(C.HATCH_BORDER_REACH_M))
    for left, right, top, bottom in _cap_pairs(caps, scale):
        if right - left < minimum_width:
            continue
        tile = cv2.warpAffine(ink, np.column_stack((axes.T, np.array([left, top]) @ axes)),
                              (round(right - left) + 1, round(bottom - top) + 1),
                              flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST)
        score = _hatch_score(tile, scale)
        if score:
            corners = np.array([(left, top), (right, top), (right, bottom), (left, bottom)])
            yield score, corners @ axes


def detect_drain_boards(ink: np.ndarray, scale: Scale, angles: tuple[float, ...]) -> tuple[np.ndarray, ...]:
    """Find the cell outline at either heading of each wall orientation."""
    reach = scale.px(C.HATCH_CAP_JOIN_M)
    joined = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2))
    candidates = sorted((item for angle in angles for turn in (0.0, np.pi / 2)
                         for item in _candidates(ink, joined, angle + turn, scale)),
                        key=lambda item: -item[0])
    boards = []
    for _, corners in candidates:
        if all(np.linalg.norm(corners.mean(axis=0) - other.mean(axis=0))
               > scale.px(C.HATCH_DUPLICATE_M) for other in boards):
            boards.append(corners)
    return tuple(boards)


def _board_region(corners: np.ndarray, shape: tuple[int, int], reach: int
                  ) -> tuple[tuple[slice, slice], np.ndarray]:
    polygon = np.rint(corners).astype(np.int32)
    x, y, width, height = cv2.boundingRect(polygon)
    x0, y0 = max(x - reach, 0), max(y - reach, 0)
    x1, y1 = min(x + width + reach, shape[1]), min(y + height + reach, shape[0])
    cell = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(cell, polygon - (x0, y0), 1)
    return (slice(y0, y1), slice(x0, x1)), cell


def fill_drain_boards(owner: np.ndarray, gray: np.ndarray, ink: np.ndarray, blocked: np.ndarray,
                      forbidden: np.ndarray, scale: Scale, angles: tuple[float, ...]
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Assign each drain board as a single fixture and preserve its original ink in the overlay."""
    out = owner.copy()
    preserve_ink = np.zeros(owner.shape, dtype=bool)
    reach = scale.px(C.FILL_POCKET_CONTACT_M)
    neighborhood = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    clearance = scale.px(C.HATCH_BORDER_REACH_M)
    border = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * clearance + 1,) * 2)
    for corners in detect_drain_boards(ink, scale, angles):
        box, outline = _board_region(corners, owner.shape, reach)
        if np.any((cv2.dilate(outline, border) != 0) & forbidden[box]):
            continue
        region = owner[box]
        rim = (cv2.dilate(outline, neighborhood) != 0) & (outline == 0) & ~blocked[box]
        winner = surrounding_owner(region, rim)
        if winner is None:
            continue
        cell = (outline != 0) & ~blocked[box]
        target = out[box]
        target[cell & (target < 0)] = winner
        preserve_ink[box] |= cell & (target == winner) & (gray[box] <= C.HATCH_PAPER_MIN_GRAY)
    return out, preserve_ink
