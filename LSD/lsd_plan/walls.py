"""Extract thick structural ink and bridge openings along wall directions."""
from __future__ import annotations

import math
from typing import Callable, Iterable

import cv2
import numpy as np

from . import config as C
from .config import (OPENING_MAX_M, PAIR_STUB_MIN_LEN_M, STRUCTURAL_MIN_EXT_M,
                     STRUCTURAL_OPEN_M)
from .types import Scale
from .zones import edge_runs, zone_masks


def structural_walls(ink: np.ndarray, scale: Scale) -> np.ndarray:
    """Keep thick, sufficiently extended connected components of drawing ink."""
    binary = (ink != 0).astype(np.uint8)
    thickness = max(2, scale.px(STRUCTURAL_OPEN_M))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
    anchor = thickness // 2
    opened = cv2.erode(binary, kernel, anchor=(anchor, anchor))
    opposite = thickness - 1 - anchor
    opened = cv2.dilate(opened, cv2.flip(kernel, -1), anchor=(opposite, opposite))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = extent >= STRUCTURAL_MIN_EXT_M * scale.px_per_m
    keep[0] = False
    return keep[labels].astype(np.uint8)


def _line_kernel(angle, span):
    dx = round(span * math.cos(angle))
    dy = round(span * math.sin(angle))
    x, y = abs(dx), abs(dy)
    start = (max(0, -dx), max(0, -dy))
    end = (max(0, dx), max(0, dy))
    kernel = np.zeros((y + 1, x + 1), dtype=np.uint8)
    cv2.line(kernel, start, end, 1)
    return kernel


def _morph_pair(mask, kernel, first, second):
    height, width = kernel.shape
    anchor = (width // 2, height // 2)
    opposite = (width - 1 - anchor[0], height - 1 - anchor[1])
    filtered = first(mask, kernel, anchor=anchor, borderType=cv2.BORDER_CONSTANT,
                     borderValue=0)
    return second(filtered, cv2.flip(kernel, -1), anchor=opposite,
                  borderType=cv2.BORDER_CONSTANT, borderValue=0)


def directional_close(walls: np.ndarray, angle: float, gap: int, support: int,
                      allowed: Callable[[float], np.ndarray], *,
                      solid_support: bool = True) -> np.ndarray:
    """Bridge gaps up to `gap` px along `angle` between collinear wall ends.

    Inside the zone of the angle family, ink aligned with the angle is bridged (without
    `solid_support`, any ink). Outside it, solid ink is not trusted, since a line along
    the angle fits into the solid corner of two other walls and the bridge would cut
    the corner; there only straight wall edges running along the angle are bridged.
    """
    solid = (walls != 0).astype(np.uint8)
    bridge = _line_kernel(angle, gap)
    zone = allowed(angle)
    aligned = solid
    if solid_support:
        aligned = _morph_pair(solid, _line_kernel(angle, support), cv2.erode, cv2.dilate)
    inside = _morph_pair(aligned, bridge, cv2.dilate, cv2.erode) & zone
    if zone.all():
        return inside
    edges = _morph_pair(edge_runs(solid, angle, support), bridge, cv2.dilate, cv2.erode)
    # A bridge spans open space: drop pixels that merely run alongside other ink.
    beside = cv2.dilate(solid, _line_kernel(angle + math.pi / 2, 2 * C.BRIDGE_CLEARANCE_PX))
    return inside | (edges & (solid | (beside == 0)) & ~zone)


def wall_mask(ink: np.ndarray, band_mask: np.ndarray, scale: Scale,
              angles: Iterable[float]) -> np.ndarray:
    """Union structural ink and bands, closing gaps along wall angles in radians."""
    return wall_masks(ink, band_mask, scale, angles)[0]


def opening_mask(ink: np.ndarray, band_mask: np.ndarray, scale: Scale,
                 angles: Iterable[float]) -> np.ndarray:
    """Return only the pixels added by directional closing."""
    return wall_masks(ink, band_mask, scale, angles)[1]


def wall_masks(ink: np.ndarray, band_mask: np.ndarray, scale: Scale,
               angles: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Build the wall and opening masks together to reuse the directional closing."""
    if ink.shape != band_mask.shape:
        raise ValueError("ink and band_mask must have the same shape")
    base = structural_walls(ink, scale) | (band_mask != 0)
    result = base.copy()
    gap = int(OPENING_MAX_M * scale.px_per_m)
    support = scale.px(PAIR_STUB_MIN_LEN_M)
    directions = [0.0, math.pi / 2]
    for angle in angles:
        directions.extend((angle, angle + math.pi / 2))
    allowed = zone_masks(base, scale, angles)
    for angle in directions:
        # Require aligned wall ink before bridging, so a V corner stays open.
        bridges = directional_close(base, angle, gap, support, allowed) & (base == 0)
        result |= _double_wall_doorway(base, bridges, angle, scale)
    return result, result & (base == 0)


def _double_wall_doorway(base: np.ndarray, bridges: np.ndarray, angle: float,
                         scale: Scale) -> np.ndarray:
    """Fill the strip between the two bridged lines of a doorway in a double-line wall.

    Each line is bridged on its own, which would leave the doorway split into two openings
    that each touch only one room. Thick walls (stippled or solid) are left as they are.
    """
    across = angle + math.pi / 2
    filled = _morph_pair(bridges, _line_kernel(across, scale.px(C.PARTITION_GAP_MAX_M)),
                         cv2.dilate, cv2.erode)
    thick = _morph_pair(filled | base, _line_kernel(across, scale.px(C.DOUBLE_WALL_MAX_M)),
                        cv2.erode, cv2.dilate)
    return bridges | (filled & (thick == 0))


def color_linework(rgb: np.ndarray, scale: Scale, angles) -> np.ndarray | None:
    """Supplement dark wall ink with long strokes in colored architectural linework."""
    red, green, blue = (rgb[..., index] for index in range(3))
    chroma = np.maximum.reduce([red, green, blue]) - np.minimum.reduce([red, green, blue])
    strokes = (chroma >= C.COLOR_WALL_MIN_CHROMA).astype(np.uint8)
    if strokes.mean() < C.COLOR_WALL_DRAWING_MIN_SHARE:
        return None
    return _long_strokes(strokes, scale, angles)


def faint_linework(gray: np.ndarray, scale: Scale, angles) -> np.ndarray:
    """Recover faint boundaries in a component that mixes indoor and outdoor captions."""
    strokes = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, C.INK_ADAPTIVE_BLOCK_PX,
                                    C.FAINT_WALL_ADAPTIVE_CONTRAST)
    return _long_strokes(strokes, scale, angles)


def _long_strokes(strokes, scale, angles):
    added = np.zeros_like(strokes)
    for angle in tuple(angles) or (0.0,):
        for axis in (angle, angle + math.pi / 2):
            cleaned = _morph_pair(strokes, _line_kernel(axis, scale.px(C.COLOR_WALL_INTERRUPTION_M)),
                                  cv2.dilate, cv2.erode)
            added |= _morph_pair(cleaned, _line_kernel(axis, scale.px(C.COLOR_WALL_MIN_RUN_M)),
                                 cv2.erode, cv2.dilate)
    return added


def extend_openings(walls, added, scale, angles):
    """Bridge gaps along color wall runs and return separately tagged closures."""
    base = walls | added
    result = base.copy()
    angles = tuple(angles) or (0.0,)
    allowed = zone_masks(base, scale, angles, cardinal=False)
    for angle in angles:
        for axis in (angle, angle + math.pi / 2):
            result |= directional_close(base, axis, scale.px(OPENING_MAX_M),
                                        scale.px(PAIR_STUB_MIN_LEN_M), allowed)
    return result, result & (base == 0)


def _circles(ink: np.ndarray, scale: Scale):
    factor = min(1.0, C.DOOR_DETECTION_PX_PER_M / scale.px_per_m)
    sampling = Scale(scale.px_per_m * factor)
    if min(ink.shape) * factor < sampling.px(2 * C.DOOR_RADIUS_M[0]):
        return ()
    small = cv2.resize(ink * np.uint8(255), None, fx=factor, fy=factor,
                       interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (3, 3), 0)
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1, minDist=sampling.px(C.DOOR_RADIUS_M[0]),
        param1=C.DOOR_HOUGH_EDGE_THRESHOLD, param2=C.DOOR_HOUGH_VOTES,
        minRadius=sampling.px(C.DOOR_RADIUS_M[0]), maxRadius=sampling.px(C.DOOR_RADIUS_M[1]),
    )
    return circles[0] / factor if circles is not None else ()


def _mask_samples(mask, points):
    x, y = np.rint(points).astype(np.int32).T
    valid = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    values = np.zeros(len(points), dtype=bool)
    values[valid] = mask[y[valid], x[valid]] != 0
    return values


def _chords(center, radius, angle, ink_near, wall_near, scale, require_leaf):
    arc_angles = np.radians(np.linspace(*C.DOOR_ARC_INSIDE_ANGLES_DEG, C.DOOR_ARC_SAMPLES))
    reach = scale.px(C.DOOR_JAMB_REACH_M)
    for quadrant in range(4):
        theta = angle + quadrant * math.pi / 2
        directions = np.column_stack((np.cos(theta + arc_angles), np.sin(theta + arc_angles)))
        if _mask_samples(ink_near, center + radius * directions).mean() < C.DOOR_ARC_MIN_SHARE:
            continue
        for chord_angle, leaf_angle in ((theta, theta + math.pi / 2), (theta + math.pi / 2, theta)):
            if require_leaf and not _leaf_supported(center, radius, leaf_angle, ink_near):
                continue
            direction = np.array([math.cos(chord_angle), math.sin(chord_angle)])
            jambs = center + np.array([-reach, radius + reach])[:, None] * direction
            midpoint = center + radius / 2 * direction
            if _mask_samples(wall_near, jambs).all() and not _mask_samples(wall_near, midpoint[None, :])[0]:
                yield np.rint(jambs).astype(int)


def _leaf_supported(center, radius, angle, ink_near):
    direction = np.array([math.cos(angle), math.sin(angle)])
    fractions = np.linspace(0, 1, C.DOOR_ARC_SAMPLES + 2)[1:-1]
    positions = center + radius * fractions[:, None] * direction
    return _mask_samples(ink_near, positions).mean() >= C.DOOR_LEAF_MIN_SHARE


def swing_openings(ink: np.ndarray, walls: np.ndarray, scale: Scale, angles,
                   *, require_leaf: bool = False, fixture_core: np.ndarray | None = None) -> np.ndarray:
    """Return bridge pixels for detected swing arcs with a pair of wall jambs."""
    bridges = np.zeros_like(walls, dtype=np.uint8)
    circles = _circles(ink, scale)
    if not len(circles):
        return bridges
    arc_tolerance = scale.px(C.DOOR_ARC_TOL_M)
    jamb_tolerance = scale.px(C.DOOR_JAMB_SUPPORT_M)
    ink_near = cv2.dilate(ink, np.ones((2 * arc_tolerance + 1,) * 2, np.uint8))
    wall_near = cv2.dilate(walls, np.ones((2 * jamb_tolerance + 1,) * 2, np.uint8))
    for x, y, radius in circles:
        for angle in angles or (0.0,):
            chords = _chords(np.array([x, y]), radius, angle, ink_near, wall_near, scale, require_leaf)
            for first, second in chords:
                points = np.linspace(first, second, max(2, int(np.linalg.norm(first - second))))
                if fixture_core is None or not _mask_samples(fixture_core, points).any():
                    cv2.line(bridges, tuple(first), tuple(second), 1, scale.px(C.DOOR_BRIDGE_THICK_M))
    return bridges & (walls == 0)
