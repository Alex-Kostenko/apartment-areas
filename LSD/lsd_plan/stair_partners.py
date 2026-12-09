"""Recover the second run of a two-run stair from the raster when its tread segments are lost.

Dimension lines and figures drawn across a flight break its tread lines into fragments too short
for the segment comb, so only one run of the stair is found and its shared landing is left to the
flats around it. The missing run repeats the found run's tread lines at the same positions beside
it, which the ink shows even where the segments are broken.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

from . import config as C
from . import stair_config as SC
from .types import Scale


def tread_profile(core: np.ndarray, ink: np.ndarray, scale: Scale) -> np.ndarray:
    """Inked share of each row across the tread width, one row per pixel along the run."""
    corners = core * scale.px_per_m
    tread, run = corners[1] - corners[0], corners[3] - corners[0]
    margin = SC.STAIR_PARTNER_EDGE_MARGIN
    s = np.linspace(margin, 1 - margin, max(2, int(np.linalg.norm(tread))))
    t = np.linspace(0, 1, max(2, int(np.linalg.norm(run))))
    points = corners[0] + s[:, None, None] * tread + t[None, :, None] * run
    xs, ys = np.rint(points[..., 0]).astype(int), np.rint(points[..., 1]).astype(int)
    inside = (xs >= 0) & (xs < ink.shape[1]) & (ys >= 0) & (ys < ink.shape[0])
    values = np.where(inside, ink[np.clip(ys, 0, ink.shape[0] - 1), np.clip(xs, 0, ink.shape[1] - 1)], 0)
    return (values != 0).mean(axis=0)


def _tread_rows(profile: np.ndarray) -> np.ndarray:
    """Centre rows of the inked runs (tread lines) in a profile."""
    high = np.concatenate(([False], profile >= SC.STAIR_PARTNER_COVER, [False]))
    edges = np.flatnonzero(np.diff(high.astype(np.int8)))
    return (edges[0::2] + edges[1::2] - 1) // 2


def _repeats(rows: np.ndarray, own_share: float, profile: np.ndarray, tol: int) -> bool:
    """True when the profile has a tread line by each found tread and is not solid ink."""
    high = profile >= SC.STAIR_PARTNER_COVER
    if high.mean() > SC.STAIR_PARTNER_SOLID_RATIO * own_share:
        return False
    hits = [high[max(0, row - tol):row + tol + 1].any() for row in rows]
    return float(np.mean(hits)) >= SC.STAIR_PARTNER_MATCH_SHARE


Accept = Callable[[np.ndarray], bool]


def _partners(core: np.ndarray, ink: np.ndarray, scale: Scale, accept: Accept) -> list[np.ndarray]:
    profile = tread_profile(core, ink, scale)
    rows = _tread_rows(profile)
    if len(rows) < C.STAIR_PAIRED_TREAD_COUNT_MIN:
        return []
    own_share = float((profile >= SC.STAIR_PARTNER_COVER).mean())
    tol = max(1, scale.px(C.STAIR_TREAD_POSITION_TOL_M))
    across = (core[1] - core[0]) / np.linalg.norm(core[1] - core[0])
    offsets = np.arange(C.STAIR_PAIRED_RUN_MIN_OFFSET_M, C.STAIR_PAIRED_RUN_MAX_OFFSET_M + 1e-9,
                        SC.STAIR_PARTNER_OFFSET_STEP_M)
    found = []
    for sign in (1.0, -1.0):
        shifted = ((offset, core + sign * offset * across) for offset in offsets)
        fits = [offset for offset, other in shifted
                if _repeats(rows, own_share, tread_profile(other, ink, scale), tol) and accept(other)]
        if fits:
            found.append((core + sign * fits[len(fits) // 2] * across).astype(np.float32))
    return found


def partner_flights(cores: Iterable[np.ndarray], ink: np.ndarray, scale: Scale,
                    accept: Accept = lambda core: True) -> list[np.ndarray]:
    """Cores (metre corners) of runs repeating a found flight's treads beside it.

    ``accept`` vets each placement (for example no wall running through it); the partner sits
    in the middle of the accepted offsets on each side.
    """
    return [partner for core in cores for partner in _partners(core, ink, scale, accept)]


def padded_box(core: np.ndarray) -> np.ndarray:
    """The flight core grown by the side and landing allowances, as in the segment comb."""
    across = core[1] - core[0]
    along = core[3] - core[0]
    side = across / np.linalg.norm(across) * C.STAIR_RUN_SIDE_PAD_M
    end = along / np.linalg.norm(along) * C.STAIR_LANDING_PAD_M
    grow = np.array([-side - end, side - end, side + end, -side + end])
    return (core + grow).astype(np.float32)
