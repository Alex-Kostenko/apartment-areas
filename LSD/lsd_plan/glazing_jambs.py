"""The whole jamb at each end of a glazed frame.

A jamb is drawn as a closed box inside an outer outline, with thin paper cells
between the two (an L along the outer side, a strip above or below the box).
All of it lies in the wall, so every cell boxed in by the jamb outline stays
unpainted, not just the box found on the strip axis. The thin cells vanish in
closed linework, so the jamb is everything in its zone except paper that runs
out of the zone (the floor beside it, the wall cavity past it).
"""
from __future__ import annotations

import cv2
import numpy as np

from .glazing_strip import Strip
from .types import Scale
from .window_config import GLAZING_JAMB_REACH_M, GLAZING_JAMB_TOL_M


def jamb_mask(labels: np.ndarray, stats: np.ndarray, strip: Strip, jamb: int, side: int,
              edges: list[float], scale: Scale) -> np.ndarray:
    """Everything in the jamb zone that is not paper running out of it, as a uint8 mask.

    The zone lies between the frame outlines, from the strip end to the far side
    of the jamb box plus the jamb reach. Floor beside the jamb and the wall
    cavity past it are paper components that leave the zone and stay; the box,
    the thin cells around it and the lines between them are cut.
    """
    zone = _zone(labels, stats, strip, jamb, side, edges, scale)
    ys, xs = np.nonzero(zone)
    mask = np.zeros(labels.shape, np.uint8)
    if not ys.size:
        return mask
    box = np.s_[max(0, ys.min() - 1):ys.max() + 2, max(0, xs.min() - 1):xs.max() + 2]
    local, inside = labels[box], zone[box] != 0
    leaving = np.setdiff1d(np.unique(local[~inside]), [0, jamb])
    mask[box] = inside & ~np.isin(local, leaving)
    return mask


def _zone(labels: np.ndarray, stats: np.ndarray, strip: Strip, jamb: int, side: int,
          edges: list[float], scale: Scale) -> np.ndarray:
    """Between the frame outlines, from the strip end to past the far side of the box."""
    x, y, w, h, _ = stats[jamb]
    ys, xs = np.nonzero(labels[y:y + h, x:x + w] == jamb)
    along = (np.column_stack((xs + x, ys + y)) - strip.center) @ strip.tangent * side
    far = float(along.max()) + scale.px(GLAZING_JAMB_REACH_M)
    tol = scale.px(GLAZING_JAMB_TOL_M)
    near_end, far_end = side * strip.half_span, side * far
    corners = strip.points(np.array([near_end, far_end, far_end, near_end]),
                           np.array([-edges[0] - tol, -edges[0] - tol, edges[1] + tol, edges[1] + tol]))
    zone = np.zeros(labels.shape, np.uint8)
    cv2.fillConvexPoly(zone, np.rint(corners).astype(np.int32), 1)
    return zone
