"""Keep shallow glazed recesses next to the exterior out of the paint mask."""
from __future__ import annotations

from dataclasses import dataclass

import math

import cv2
import numpy as np

from . import config as C
from .types import Scale
from .zones import angle_families


def exclude_window_niches(owner: np.ndarray, ink: np.ndarray, gray: np.ndarray,
                          exterior: np.ndarray, scale: Scale, angles: list[float]) -> np.ndarray:
    """Use closed glazing and jamb outlines to cut recesses at the inner face.

    A recess can belong to the room from segmentation or be added as a small
    pocket. Cutting the final paint handles both without changing room adjacency.
    """
    if not exterior.any() or not (owner >= 0).any():
        return owner
    near = cv2.distanceTransform((~exterior).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    near = near <= scale.px(C.WINDOW_EXTERIOR_REACH_M)
    families = angle_families(angles)
    faint = ink | (gray < C.WINDOW_FAINT_MAX_GRAY).astype(np.uint8)
    facade = _Facade(faint, exterior, owner >= 0, scale)
    cut = np.zeros_like(ink)
    for strokes in (ink, faint):
        for gap in C.WINDOW_OUTLINE_GAPS_M:
            closed = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, _ellipse(scale.px(gap)))
            cut |= _slivers(closed, near, facade, families)
    # Join adjacent strips across glazing and cover scan speckles inside them.
    cut = cv2.morphologyEx(cut, cv2.MORPH_CLOSE, _ellipse(scale.px(C.WINDOW_GLASS_GAP_M)))
    return np.where(cut, -1, owner)


def _ellipse(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


@dataclass(frozen=True)
class _Facade:
    ink: np.ndarray
    exterior: np.ndarray
    painted: np.ndarray
    scale: Scale


def _slivers(closed: np.ndarray, near: np.ndarray, facade: _Facade,
             families: tuple[float, ...]) -> np.ndarray:
    scale = facade.scale
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - closed, connectivity=4)
    min_span, max_span = (scale.px(m) for m in C.WINDOW_SPAN_M)
    max_depth = scale.px(C.WINDOW_DEPTH_M[1])
    x, y, w, h, area = stats.T
    extent = np.maximum(w, h)
    plausible = ((extent >= min_span / math.sqrt(2)) & (extent <= max_span + max_depth)
                 & (area <= max_span * max_depth))
    plausible[0] = False
    cut = np.zeros_like(closed)
    for index in np.flatnonzero(plausible):
        box = np.s_[y[index]:y[index] + h[index], x[index]:x[index] + w[index]]
        piece = labels[box] == index
        if not (piece & near[box]).any():
            continue
        ys, xs = np.nonzero(piece)
        center, sides, angle = cv2.minAreaRect(np.column_stack((xs, ys)).astype(np.float32))
        if not _is_strip(sides, angle, int(area[index]), scale, families):
            continue
        if (piece & facade.painted[box]).any():
            # External contour includes isolated ink dots inside the recess.
            contours, _ = cv2.findContours(piece.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = cv2.drawContours(np.zeros_like(closed[box]), contours, -1, 1, cv2.FILLED)
            cut[box] |= filled
        center = np.asarray(center) + (x[index], y[index])
        polygon = _inner_recess(facade, center, sides, angle)
        if polygon is not None:
            cv2.fillConvexPoly(cut, polygon, 1)
    return cut


def _is_strip(sides: tuple[float, float], angle: float, area: int, scale: Scale,
              families: tuple[float, ...]) -> bool:
    depth, span = sorted(side + 1 for side in sides)
    return (
        scale.px(C.WINDOW_DEPTH_M[0]) <= depth <= scale.px(C.WINDOW_DEPTH_M[1])
        and scale.px(C.WINDOW_SPAN_M[0]) <= span <= scale.px(C.WINDOW_SPAN_M[1])
        and span >= C.WINDOW_MIN_ASPECT * depth
        and area >= C.WINDOW_MIN_RECTANGULARITY * depth * span
        and any(abs(math.remainder(math.radians(angle) - family, math.pi / 2))
                <= math.radians(C.WINDOW_ALIGNMENT_DEG) for family in families)
    )


def _inner_recess(facade: _Facade, center: np.ndarray, sides: tuple[float, float],
                  angle: float) -> np.ndarray | None:
    """Find the room-side strip when breaks in its rail leave it open."""
    scale = facade.scale
    depth, span = sorted(sides)
    if not scale.px(C.WINDOW_GLASS_DEPTH_M[0]) <= depth <= scale.px(C.WINDOW_GLASS_DEPTH_M[1]):
        return None
    theta = math.radians(angle) + (math.pi / 2 if sides[1] > sides[0] else 0)
    tangent = np.array([math.cos(theta), math.sin(theta)])
    normal = np.array([-tangent[1], tangent[0]])
    along = np.linspace(-0.4 * span, 0.4 * span, int(span))
    reach_min, reach_max = (scale.px(m) for m in C.WINDOW_INNER_REACH_M)
    exterior_reach = scale.px(C.WINDOW_OUTWARD_SAMPLE_M)
    for direction in (-normal, normal):
        frame = _WindowFrame(center, tangent, direction, span / 2, depth / 2)
        outside = frame.sample(facade.exterior, along, -frame.half_depth - exterior_reach)
        if outside.mean() < C.WINDOW_EXTERIOR_SHARE:
            continue
        for reach in range(reach_min, reach_max + 1):
            edge = frame.half_depth + reach
            if _has_inner_face(facade, frame, along, edge):
                corners = frame.points(np.array([-1, 1, 1, -1]) * frame.half_span,
                                       np.array([0, 0, edge, edge]))
                return np.rint(corners).astype(np.int32)
    return None


@dataclass(frozen=True)
class _WindowFrame:
    center: np.ndarray
    tangent: np.ndarray
    inward: np.ndarray
    half_span: float
    half_depth: float

    def points(self, along: np.ndarray | float, across: np.ndarray | float) -> np.ndarray:
        return (self.center + np.asarray(along)[..., None] * self.tangent
                + np.asarray(across)[..., None] * self.inward)

    def sample(self, mask: np.ndarray, along: np.ndarray | float,
               across: np.ndarray | float) -> np.ndarray:
        x, y = np.moveaxis(np.rint(self.points(along, across)).astype(np.int32), -1, 0)
        height, width = mask.shape
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        return mask[y.clip(0, height - 1), x.clip(0, width - 1)] & valid


def _has_inner_face(facade: _Facade, frame: _WindowFrame, along: np.ndarray, edge: float) -> bool:
    scale = facade.scale
    tolerance = scale.px(C.WINDOW_RAIL_TOL_M)
    offsets = np.arange(-tolerance, tolerance + 1)[:, None]
    rail = frame.sample(facade.ink, along, edge + offsets).any(axis=0)
    if rail.mean() < C.WINDOW_RAIL_SHARE:
        return False
    floor = frame.sample(facade.painted, along, edge + scale.px(C.WINDOW_FLOOR_SAMPLE_M))
    if floor.mean() < C.WINDOW_FLOOR_SHARE:
        return False
    # The rail must continue into the adjoining wall on both sides. A cabinet
    # edge can run parallel to the glass but stops at the ends of the cabinet.
    start, stop = (scale.px(m) for m in C.WINDOW_SHOULDER_M)
    shoulder = frame.half_span + np.arange(start, stop + 1)
    jamb_tolerance = scale.px(C.WINDOW_JAMB_TOL_M)
    jamb_x = frame.half_span + np.arange(-jamb_tolerance, jamb_tolerance + 1)[:, None]
    jamb_y = np.arange(frame.half_depth + tolerance, edge)
    return jamb_y.size > 0 and all(
        frame.sample(facade.ink, side * shoulder, edge + 2 * offsets).any(axis=0).mean() >= C.WINDOW_RAIL_SHARE
        and frame.sample(facade.ink, side * jamb_x, jamb_y).mean(axis=1).max() >= C.WINDOW_JAMB_SHARE
        for side in (-1, 1)
    )
