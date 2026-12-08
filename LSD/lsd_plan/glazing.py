"""Keep glazed window frames drawn across a wall out of the paint mask.

Old German plans draw a window ("Fenster") as a stack of parallel lines that
crosses the whole wall, with a clear glass strip in the middle and a closed
jamb box at each end. Such a window can sit between two rooms, so the exterior
check of :mod:`windows` does not see it, and broken scan lines let the room
fill run between the frame lines.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import config as C
from .types import Scale
from .zones import angle_families

_SAMPLE_SHARE = 0.45  # sample the frame lines over the middle of the strip span


@dataclass(frozen=True)
class _Strip:
    center: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    half_span: float
    half_depth: float

    def points(self, along: np.ndarray, across: np.ndarray | float) -> np.ndarray:
        return (self.center + np.asarray(along)[..., None] * self.tangent
                + np.asarray(across)[..., None] * self.normal)


def exclude_glazed_frames(owner: np.ndarray, ink: np.ndarray, gray: np.ndarray,
                          scale: Scale, angles: tuple[float, ...]) -> np.ndarray:
    """Return a copy of ``owner`` with every glazed frame and its jamb boxes unpainted."""
    if not (owner >= 0).any():
        return owner
    faint = ink | (gray < C.WINDOW_FAINT_MAX_GRAY).astype(np.uint8)
    families = angle_families(angles)
    cut = np.zeros_like(ink)
    for strokes in (ink, faint):
        for gap in C.WINDOW_OUTLINE_GAPS_M:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * scale.px(gap) + 1,) * 2)
            closed = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, kernel)
            cut |= _frames(closed, faint, scale, families)
    return np.where(cut != 0, -1, owner)


def _frames(closed: np.ndarray, faint: np.ndarray, scale: Scale,
            families: tuple[float, ...]) -> np.ndarray:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - closed, connectivity=4)
    min_span, max_span = (scale.px(m) for m in C.GLAZING_SPAN_M)
    max_depth = scale.px(C.GLAZING_DEPTH_M[1])
    x, y, w, h, area = stats.T
    extent = np.maximum(w, h)
    plausible = (extent >= min_span / math.sqrt(2)) & (extent <= max_span + max_depth) \
        & (area <= max_span * max_depth)
    plausible[0] = False
    cut = np.zeros_like(closed)
    for index in np.flatnonzero(plausible):
        box = np.s_[y[index]:y[index] + h[index], x[index]:x[index] + w[index]]
        ys, xs = np.nonzero(labels[box] == index)
        strip = _strip(np.column_stack((xs + x[index], ys + y[index])), int(area[index]), scale, families)
        if strip is None:
            continue
        jambs = [_jamb(labels, stats, index, strip, side, scale) for side in (-1, 1)]
        extents = [_frame_edge(faint, strip, side, scale) for side in (-1, 1)]
        if None in jambs or None in extents:
            continue
        if sum(lines for _, lines in extents) < C.GLAZING_MIN_LINES:
            continue
        cut |= _frame_mask(labels, stats, strip, jambs, [edge for edge, _ in extents], scale)
    return cut


def _strip(points: np.ndarray, area: int, scale: Scale, families: tuple[float, ...]) -> _Strip | None:
    center, sides, angle = cv2.minAreaRect(points.astype(np.float32))
    depth, span = sorted(side + 1 for side in sides)
    aligned = any(abs(math.remainder(math.radians(angle) - family, math.pi / 2))
                  <= math.radians(C.WINDOW_ALIGNMENT_DEG) for family in families)
    if not (aligned
            and scale.px(C.GLAZING_DEPTH_M[0]) <= depth <= scale.px(C.GLAZING_DEPTH_M[1])
            and scale.px(C.GLAZING_SPAN_M[0]) <= span <= scale.px(C.GLAZING_SPAN_M[1])
            and span >= C.GLAZING_MIN_ASPECT * depth
            and area >= C.WINDOW_MIN_RECTANGULARITY * depth * span):
        return None
    theta = math.radians(angle) + (math.pi / 2 if sides[1] > sides[0] else 0)
    tangent = np.array([math.cos(theta), math.sin(theta)])
    normal = np.array([-tangent[1], tangent[0]])
    return _Strip(np.asarray(center), tangent, normal, span / 2, depth / 2)


def _jamb(labels: np.ndarray, stats: np.ndarray, index: int, strip: _Strip, side: int,
          scale: Scale) -> int | None:
    """Label of the closed jamb box just past one end of the strip, on its axis."""
    reach = np.arange(1, scale.px(C.GLAZING_JAMB_GAP_M) + 1)
    x, y = np.rint(strip.points(side * (strip.half_span + reach), 0.0)).astype(int).T
    height, width = labels.shape
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    found = [label for label in labels[y[inside], x[inside]] if label not in (0, index)]
    if not found:
        return None
    low, high = (scale.px(math.sqrt(m2)) ** 2 for m2 in C.GLAZING_JAMB_AREA_M2)
    return found[0] if low <= stats[found[0], cv2.CC_STAT_AREA] <= high else None


def _frame_edge(faint: np.ndarray, strip: _Strip, side: int, scale: Scale) -> tuple[float, int] | None:
    """Offset of the outermost frame line on one side and the number of lines up to it.

    Lines are followed across narrow paper gaps. The frame ends at the last line
    that also runs past both ends of the glass strip (wall face or sill), so a
    caption written under the window never extends the frame into the floor.
    """
    along = np.linspace(-_SAMPLE_SHARE, _SAMPLE_SHARE, max(2, int(2 * strip.half_span))) * 2 * strip.half_span
    start, stop = (scale.px(m) for m in C.GLAZING_SHOULDER_M)
    shoulder = strip.half_span + np.arange(start, stop + 1)
    gap = scale.px(C.GLAZING_LINE_GAP_M)
    edge, lines, runs, last, previous = None, 0, 0, strip.half_depth, False
    for offset in np.arange(math.ceil(strip.half_depth), strip.half_depth + scale.px(C.GLAZING_REACH_M)):
        across = side * offset
        line = _sample(faint, strip.points(along, across)).mean() >= C.GLAZING_LINE_SHARE
        runs += int(line and not previous)
        previous = line
        if not line:
            if offset - last > gap:
                break
            continue
        last = offset
        if _is_outline(faint, strip, along, shoulder, across):
            edge, lines = float(offset), runs
    return None if edge is None else (edge, lines)


def _is_outline(faint: np.ndarray, strip: _Strip, along: np.ndarray, shoulder: np.ndarray,
                across: float) -> bool:
    """A solid line over the whole strip that continues past both of its ends."""
    rows = across + np.arange(-1, 2)[:, None]
    if _sample(faint, strip.points(along, rows)).any(axis=0).mean() < C.GLAZING_OUTLINE_SHARE:
        return False
    return all(_sample(faint, strip.points(end * shoulder, rows)).any(axis=0).mean()
               >= C.GLAZING_SHOULDER_SHARE for end in (-1, 1))


def _sample(mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    x, y = np.moveaxis(np.rint(points).astype(np.int32), -1, 0)
    height, width = mask.shape
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    return (mask[y.clip(0, height - 1), x.clip(0, width - 1)] != 0) & valid


def _frame_mask(labels: np.ndarray, stats: np.ndarray, strip: _Strip, jambs: list[int],
                edges: list[float], scale: Scale) -> np.ndarray:
    mask = np.zeros(labels.shape, np.uint8)
    half = strip.half_span + scale.px(C.GLAZING_JAMB_GAP_M) / 2
    corners = strip.points(np.array([-half, half, half, -half]),
                           np.array([-edges[0], -edges[0], edges[1], edges[1]]))
    cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 1)
    for jamb in jambs:
        x, y, w, h, _ = stats[jamb]
        box = np.s_[y:y + h, x:x + w]
        mask[box] |= (labels[box] == jamb).astype(np.uint8)
    return mask
