"""Fit the clear glass strip of a glazed frame to a paper component.

Most strips are clean rectangles. In some frames a sash line stops short of a
jamb, so the strip opens into the frame cell beside it and the component is an
L: its bounding rectangle is too deep. The strip is then the band where most of
the span lies, provided that band holds most of the component.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import config as C
from .types import Scale
from .window_config import GLAZING_MIN_BAND_SHARE


@dataclass(frozen=True)
class Strip:
    center: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    half_span: float
    half_depth: float

    def points(self, along: np.ndarray, across: np.ndarray | float) -> np.ndarray:
        return (self.center + np.asarray(along)[..., None] * self.tangent
                + np.asarray(across)[..., None] * self.normal)


def fit_strip(points: np.ndarray, area: int, scale: Scale, families: tuple[float, ...]) -> Strip | None:
    """The glass strip a paper component outlines, or None if it is not one."""
    center, sides, angle = cv2.minAreaRect(points.astype(np.float32))
    if not _aligned(angle, families):
        return None
    theta = math.radians(angle) + (math.pi / 2 if sides[1] > sides[0] else 0)
    tangent = np.array([math.cos(theta), math.sin(theta)])
    normal = np.array([-tangent[1], tangent[0]])
    depth, span = sorted(side + 1 for side in sides)
    if _plausible(depth, span, area, scale):
        return Strip(np.asarray(center), tangent, normal, span / 2, depth / 2)
    return _banded_strip(points, np.asarray(center), tangent, normal, span, scale)


def _aligned(angle: float, families: tuple[float, ...]) -> bool:
    return any(abs(math.remainder(math.radians(angle) - family, math.pi / 2))
               <= math.radians(C.WINDOW_ALIGNMENT_DEG) for family in families)


def _plausible(depth: float, span: float, area: float, scale: Scale) -> bool:
    return (scale.px(C.GLAZING_DEPTH_M[0]) <= depth <= scale.px(C.GLAZING_DEPTH_M[1])
            and scale.px(C.GLAZING_SPAN_M[0]) <= span <= scale.px(C.GLAZING_SPAN_M[1])
            and span >= C.GLAZING_MIN_ASPECT * depth
            and area >= C.WINDOW_MIN_RECTANGULARITY * depth * span)


def _banded_strip(points: np.ndarray, center: np.ndarray, tangent: np.ndarray, normal: np.ndarray,
                  span: float, scale: Scale) -> Strip | None:
    """The strip as the across band covered by most positions along the component."""
    offsets = points - center
    along = np.rint(offsets @ tangent).astype(int)
    across = offsets @ normal
    low = np.full(along.max() - along.min() + 1, np.inf)
    high = np.full_like(low, -np.inf)
    np.minimum.at(low, along - along.min(), across)
    np.maximum.at(high, along - along.min(), across)
    bottom, top = float(np.median(low)), float(np.median(high))
    inside = (across >= bottom - 0.5) & (across <= top + 0.5)
    depth = top - bottom + 1
    if inside.mean() < GLAZING_MIN_BAND_SHARE or not _plausible(depth, span, int(inside.sum()), scale):
        return None
    return Strip(center + (bottom + top) / 2 * normal, tangent, normal, span / 2, depth / 2)
