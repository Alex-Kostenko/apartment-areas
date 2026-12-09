"""Three-line chains: a double-line partition plus a parallel fixture line beside it."""
from __future__ import annotations

import math
from typing import List, Tuple

import cv2
import numpy as np

from . import config as C
from .types import Scale, WallBand

_Pair = Tuple[int, int, float, float, float, float]   # i, j, u0, u1, vi, vj


def narrow_chain(comp: List[_Pair], scale: Scale) -> List[_Pair]:
    """Keep only the thin double wall of a lopsided three-line chain.

    A counter, bathtub or door leaf drawn parallel to a partition makes a third line;
    the wide gap to it is room space, not wall. Chains with comparable gaps stay whole.
    """
    position = {}
    for i, j, _, _, vi, vj in comp:
        position.setdefault(i, vi)
        position.setdefault(j, vj)
    if len(position) != 3:
        return comp
    (a, va), (b, vb), (c, vc) = sorted(position.items(), key=lambda item: item[1])
    gaps = {(a, b): vb - va, (b, c): vc - vb}
    narrow = min(gaps, key=gaps.get)
    wide = max(gaps.values())
    if gaps[narrow] > scale.px_per_m * C.PARTITION_GAP_MAX_M or wide < C.CHAIN_SPLIT_RATIO * gaps[narrow]:
        return comp
    kept = [pair for pair in comp if {pair[0], pair[1]} == set(narrow)]
    rest = [pair for pair in comp if {pair[0], pair[1]} != set(narrow)]
    if not kept or _span(rest) > _span(kept):
        return comp  # the thin pair is the shorter one: a stair stringer beside a real wall
    return kept


def _span(pairs: List[_Pair]) -> float:
    return max(pair[3] for pair in pairs) - min(pair[2] for pair in pairs) if pairs else 0.0


def _along_overlap(first: WallBand, second: WallBand) -> float:
    area, polygon = cv2.intersectConvexConvex(first.polygon, second.polygon)
    if area <= 0 or polygon is None:
        return 0.0
    direction = np.array([np.cos(first.angle), np.sin(first.angle)])
    along = polygon.reshape(-1, 2) @ direction
    return float(along.max() - along.min())


def drop_fixture_bands(bands: List[WallBand]) -> List[WallBand]:
    """Drop a wide band lying against a longer parallel partition: its far side is a fixture outline."""
    partitions = [band for band in bands if band.kind == "partition"]
    tol = np.deg2rad(C.PARALLEL_TOL_DEG)

    def beside_partition(band: WallBand) -> bool:
        return any(
            abs(math.remainder(band.angle - other.angle, math.pi)) <= tol
            and band.length_px <= other.length_px
            and _along_overlap(band, other) >= C.PAIR_MIN_OVERLAP * min(band.length_px, other.length_px)
            for other in partitions)

    return [band for band in bands if band.kind == "partition" or not beside_partition(band)]


def drop_fixture_rings(bands: List[WallBand], shape: tuple, scale: Scale) -> List[WallBand]:
    """Drop bands that close a small ring on their own: a bathtub or shower tray rim, not a wall."""
    if not bands:
        return bands
    masks = []
    for band in bands:
        mask = np.zeros(shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [np.rint(band.polygon).astype(np.int32)], 1)
        masks.append(mask)
    union = np.clip(sum(masks), 0, 1).astype(np.uint8)
    count, components, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
    limit = C.FIXTURE_RING_MAX_M2 * scale.px_per_m ** 2
    ring = np.zeros(count, dtype=bool)
    for index, (x, y, w, h, _) in enumerate(stats[1:], 1):
        piece = (components[y:y + h, x:x + w] == index).astype(np.uint8)
        contours, hierarchy = cv2.findContours(piece, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        outer = [c for c, link in zip(contours, hierarchy[0]) if link[3] < 0] if hierarchy is not None else []
        holes = hierarchy is not None and bool((hierarchy[0][:, 3] >= 0).any())
        ring[index] = holes and sum(cv2.contourArea(c) for c in outer) <= limit
    return [band for band, mask in zip(bands, masks) if not ring[components[mask != 0]].any()]
