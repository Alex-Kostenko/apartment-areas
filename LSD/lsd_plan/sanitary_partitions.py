"""Recover long partition rails split into short LSD segments by fixture ink."""
from __future__ import annotations

import cv2
import numpy as np

from . import config as C
from .fixtures import Fixture, _fixture_axis
from .pairs import _polygon, _stroke_profile
from .types import Scale, WallBand


def _rail_pair(profile: np.ndarray, offsets: np.ndarray, offset: float, scale: Scale
               ) -> tuple[float, float] | None:
    edges = np.diff(profile >= C.SANITARY_PARTITION_STROKE_SHARE, prepend=False, append=False)
    strokes = np.flatnonzero(edges).reshape(-1, 2)
    candidates = []
    for (a, b), (c, d) in zip(strokes, strokes[1:]):
        if max(b - a, d - c) > scale.px(C.LINE_PROFILE_MAX_THICK_M) or c <= b:
            continue
        width = (c + d - a - b) / 2
        if not C.PAIR_GAP_MIN_M <= scale.m(width) <= C.PARTITION_GAP_MAX_M:
            continue
        first, last = offsets[a], offsets[d - 1]
        if first <= offset <= last or profile[b:c].min() > C.PAIR_INK_MAX_FRAC:
            continue
        distance = min(abs(first - offset), abs(last - offset))
        half_tub = C.BATHTUB_SIZE_M[0][1] / 2
        if scale.m(distance) <= half_tub + C.SANITARY_PARTITION_MAX_FIXTURE_DISTANCE_M:
            candidates.append((distance, first, last))
    return min(candidates)[1:] if candidates else None


def _partition(ink: np.ndarray, contour: np.ndarray, bath: Fixture, scale: Scale
               ) -> WallBand | None:
    axis = _fixture_axis(bath)
    theta = float(np.arctan2(axis[1], axis[0]) % np.pi)
    axis = np.array((np.cos(theta), np.sin(theta)))
    normal = np.array((-axis[1], axis[0]))
    points = contour.reshape(-1, 2)
    along, across = points @ axis, points @ normal
    inset = scale.px(C.SANITARY_PARTITION_END_INSET_M)
    start, end = np.ceil(along.min() + inset), np.floor(along.max() - inset)
    if scale.m(end - start) < C.SANITARY_PARTITION_MIN_RUN_M:
        return None
    offsets = np.arange(np.ceil(across.min()), np.floor(across.max()))
    profile = _stroke_profile(ink, theta, start, end, offsets)
    pair = _rail_pair(profile, offsets, np.asarray(bath.center) @ normal, scale)
    if pair is None:
        return None
    first, last = pair
    thickness = float(last - first)
    if scale.m(thickness) > C.PARTITION_GAP_MAX_M:
        return None
    # The profile gives the outer ink edges. The line-center padding used by LSD is already included.
    return WallBand(_polygon(start, end, first, last, theta, pad=0.0), theta,
                    float(end - start), thickness, "partition")


def _already_detected(band: WallBand, existing: tuple[WallBand, ...]) -> bool:
    center = tuple(map(float, band.polygon.mean(axis=0)))
    area = cv2.contourArea(band.polygon)
    return any(
        cv2.pointPolygonTest(other.polygon, center, False) >= 0
        or (abs(np.sin(band.angle - other.angle)) <= np.sin(np.deg2rad(C.PARALLEL_TOL_DEG))
            and cv2.intersectConvexConvex(band.polygon, other.polygon)[0]
            >= C.SANITARY_PARTITION_EXISTING_SHARE * area)
        for other in existing
    )


def recover_sanitary_partitions(ink: np.ndarray, zone: np.ndarray, fixtures: tuple[Fixture, ...],
                               existing: tuple[WallBand, ...], scale: Scale) -> tuple[WallBand, ...]:
    """Add the closest supported thin band alongside a tub if LSD omitted it."""
    contours, _ = cv2.findContours(zone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        baths = [item for item in fixtures if item.kind == "bathtub"
                 and cv2.pointPolygonTest(contour, item.center, False) >= 0]
        for bath in baths:
            band = _partition(ink, contour, bath, scale)
            if band is not None and not _already_detected(band, (*existing, *found)):
                found.append(band)
    return tuple(found)
