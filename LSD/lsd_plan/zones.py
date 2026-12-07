"""Local wall-orientation zones: which angle family governs each pixel.

Directional closings (door bridges, exterior seals) are only valid along the walls
that actually run in that direction. Applied everywhere, a diagonal closing cuts the
corners of axis-aligned rooms at 45 degrees and an axis closing turns the corners of
diagonal wings into staircases. Each pixel therefore belongs to the angle family of
its nearest long wall run, and a closing along a family is kept only in its zone.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Tuple

import cv2
import numpy as np

from . import config as C
from .types import Scale

QUARTER = math.pi / 2


def angle_families(angles: Iterable[float], cardinal: bool = True) -> Tuple[float, ...]:
    """Fold wall angles (radians) modulo 90 degrees and merge near-parallel ones."""
    folded = [0.0] if cardinal else []
    folded += [math.remainder(angle, QUARTER) for angle in angles]
    families: list = []
    for angle in folded:
        if all(_fold_distance(angle, known) > math.radians(C.PARALLEL_TOL_DEG) for known in families):
            families.append(angle)
    return tuple(families)


def family_of(angle: float, families: Tuple[float, ...]) -> int:
    """Index of the family closest to an angle (radians, any quadrant)."""
    return int(np.argmin([_fold_distance(angle, family) for family in families]))


def _fold_distance(a: float, b: float) -> float:
    return abs(math.remainder(a - b, QUARTER))


def _line(angle: float, span: int) -> np.ndarray:
    dx, dy = round(span * math.cos(angle)), round(span * math.sin(angle))
    kernel = np.zeros((abs(dy) + 1, abs(dx) + 1), np.uint8)
    cv2.line(kernel, (max(0, -dx), max(0, -dy)), (max(0, dx), max(0, dy)), 1)
    return kernel


def _aligned_runs(walls: np.ndarray, family: float, span: int) -> np.ndarray:
    runs = np.zeros_like(walls)
    for axis in (family, family + QUARTER):
        runs |= cv2.morphologyEx(walls, cv2.MORPH_OPEN, _line(axis, span),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return runs


def _outline(walls: np.ndarray, factor: float) -> np.ndarray:
    small = (walls != 0).astype(np.uint8)
    if factor < 1.0:
        small = cv2.resize(small, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        small = (small > 0).astype(np.uint8)
    # Wall outlines, not solid blobs: a thick wall must not host runs across its width.
    outline = small - cv2.erode(small, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT,
                                borderValue=0)
    # Thicken by one pixel so digitised lines a little off the family angle still match.
    return cv2.dilate(outline, np.ones((3, 3), np.uint8))


def zone_map(walls: np.ndarray, scale: Scale, families: Tuple[float, ...]) -> np.ndarray:
    """Per-family boolean masks (families x H x W) of where that family's walls govern.

    A family governs where its nearest long wall run is at most ZONE_MARGIN_M farther
    than the nearest run of any family, so junctions of two families admit both.
    """
    height, width = walls.shape
    if len(families) < 2:
        return np.ones((len(families), height, width), bool)
    factor = min(1.0, C.ZONE_PX_PER_M / scale.px_per_m)
    outline = _outline(walls, factor)
    span = max(3, int(round(C.ZONE_RUN_M * scale.px_per_m * factor)))
    margin = C.ZONE_MARGIN_M * scale.px_per_m * factor
    distance = []
    for family in families:
        runs = _aligned_runs(outline, family, span)
        distance.append(cv2.distanceTransform(1 - runs, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                        if runs.any() else np.full(runs.shape, np.inf, np.float32))
    nearest = np.min(distance, axis=0)
    masks = []
    for family_distance in distance:
        zone = (family_distance <= nearest + margin).astype(np.uint8)
        if factor < 1.0:
            zone = cv2.resize(zone, (width, height), interpolation=cv2.INTER_NEAREST)
        masks.append(zone != 0)
    return np.stack(masks)


def zone_masks(walls: np.ndarray, scale: Scale, angles: Iterable[float],
               cardinal: bool = True) -> Callable[[float], np.ndarray]:
    """Return a function mapping a closing direction to the boolean mask where it may act."""
    families = angle_families(angles, cardinal)
    zones = zone_map(walls, scale, families)

    def allowed(direction: float) -> np.ndarray:
        return zones[family_of(direction, families)]

    return allowed


def edge_runs(walls: np.ndarray, angle: float, span: int) -> np.ndarray:
    """Wall pixels on straight wall edges running along `angle` for at least `span` px.

    Only edges, not solid ink, may support a directional bridge: a diagonal line fits
    inside the solid corner of two axis walls, but no diagonal edge runs there.
    """
    solid = (walls != 0).astype(np.uint8)
    ring = np.ones((3, 3), np.uint8)
    inner = solid - cv2.erode(solid, ring, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    # A one-pixel margin lets digitised lines a little off the angle still match.
    edges = cv2.dilate(inner, ring)
    kernel = _line(angle, span)
    return cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_CONSTANT,
                            borderValue=0) & solid

