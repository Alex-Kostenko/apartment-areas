"""Label interior connected components of a wall mask."""
from __future__ import annotations

import math
from typing import Callable, Iterable, Optional

import cv2
import numpy as np

from .config import (BOUNDARY_MAX_GAP_M, EXTERIOR_MAX_M2, EXTERIOR_MIN_COMPACTNESS,
                     EXTERIOR_RECOVERY_MIN_M2, EXTERIOR_RECOVERY_SEAL_M,
                     EXTERIOR_SEAL_M, MIN_ROOM_M2, PAIR_STUB_MIN_LEN_M,
                     MIN_ROOM_INRADIUS_M, PARALLEL_TOL_DEG, TINY_ROOM_M2)
from .seal_barriers import release_enclosed_seals
from .types import RoomMap, Scale
from .walls import directional_close
from .zones import zone_masks


def _border_components(components: np.ndarray, count: int) -> np.ndarray:
    touches = np.zeros(count, dtype=bool)
    touches[components[0, :]] = touches[components[-1, :]] = True
    touches[components[:, 0]] = touches[components[:, -1]] = True
    touches[0] = False
    return touches


def _seal_exterior(walls: np.ndarray, scale: Scale, angles: Iterable[float],
                   allowed: Callable[[float], np.ndarray],
                   span_m: float = EXTERIOR_SEAL_M, cardinal: bool = True) -> np.ndarray:
    span = scale.px(span_m)
    support = scale.px(PAIR_STUB_MIN_LEN_M)
    sealed = walls.copy()
    directions = {0.0, math.pi / 2} if cardinal else set()
    for angle in angles:
        directions.update((angle % math.pi, (angle + math.pi / 2) % math.pi))
    for angle in sorted(directions):
        sealed |= directional_close(walls, angle, span, support, allowed, solid_support=False)

    # Restrict the extra barriers to free space that originally reached the frame.
    count, original = cv2.connectedComponents(1 - walls, connectivity=4)
    return walls | (sealed & _border_components(original, count)[original])


def _label_rooms(sealed: np.ndarray, scale: Scale) -> RoomMap:
    count, components, stats, _ = cv2.connectedComponentsWithStats(1 - sealed, connectivity=4)
    areas = stats[:, cv2.CC_STAT_AREA]
    box_areas = stats[:, cv2.CC_STAT_WIDTH].astype(np.int64) * stats[:, cv2.CC_STAT_HEIGHT]
    outside = _border_components(components, count)
    outside |= ((areas > EXTERIOR_MAX_M2 * scale.px_per_m ** 2)
                & (areas < EXTERIOR_MIN_COMPACTNESS * box_areas))
    outside[0] = False

    interior = (areas >= MIN_ROOM_M2 * scale.px_per_m ** 2) & ~outside
    interior[0] = False
    room_ids = np.flatnonzero(interior)
    lookup = np.zeros(len(stats), dtype=np.int32)
    lookup[room_ids] = np.arange(1, room_ids.size + 1, dtype=np.int32)
    return RoomMap(lookup[components], outside[components], room_ids.size,
                   tuple(map(int, areas[room_ids])))


def _recover_rooms(rooms: RoomMap, sealed: np.ndarray, scale: Scale,
                   ink: Optional[np.ndarray] = None) -> RoomMap:
    # Scan only the exterior from the first pass, preserving all existing room labels.
    free = rooms.exterior & (sealed == 0)
    count, components, stats, _ = cv2.connectedComponentsWithStats(
        free.astype(np.uint8), connectivity=4,
    )
    outside = _border_components(components, count)
    height, width = free.shape
    reach = scale.px(BOUNDARY_MAX_GAP_M)
    lookup = np.zeros(count, dtype=np.int32)
    areas = list(rooms.areas_px)
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if outside[label] or not (
            EXTERIOR_RECOVERY_MIN_M2 <= area / scale.px_per_m**2 <= EXTERIOR_MAX_M2
            and area >= EXTERIOR_MIN_COMPACTNESS * int(w) * int(h)
        ):
            continue
        box = np.s_[max(0, y - reach):min(height, y + h + reach),
                    max(0, x - reach):min(width, x + w + reach)]
        nearby = (rooms.labels[box] > 0).astype(np.uint8)
        distance = cv2.distanceTransform(1 - nearby, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        if np.any((components[box] == label) & (distance <= reach)):
            areas.append(int(area))
            lookup[label] = len(areas)
    recovered = lookup[components]
    exterior = rooms.exterior & (recovered == 0)
    joined = rooms.labels + recovered
    labels, exterior = release_enclosed_seals(joined, exterior, exterior & (sealed != 0), ink, scale)
    gained = np.bincount(labels[labels != joined], minlength=len(areas) + 1)[1:]
    return RoomMap(labels, exterior, len(areas), tuple(int(a + g) for a, g in zip(areas, gained)))


def find_rooms(wall_mask: np.ndarray, scale: Scale,
               band_mask: Optional[np.ndarray] = None,
               angles: Iterable[float] = (), ink: Optional[np.ndarray] = None) -> RoomMap:
    """Seal exterior leaks along wall angles in radians and label four-connected rooms.

    ``ink`` lets floor sealed off inside a recovered room rejoin it.
    """
    walls = (wall_mask != 0).astype(np.uint8)
    directions = tuple(angles)
    allowed = zone_masks(walls, scale, directions)
    rooms = _label_rooms(_seal_exterior(walls, scale, directions, allowed), scale)
    if rooms.count and rooms.exterior.any():
        # Recover wing rooms before axis-aligned bridges can cut off their corners.
        oblique = tuple(angle for angle in directions
                        if abs(math.remainder(angle, math.pi / 2)) > math.radians(PARALLEL_TOL_DEG))
        if oblique:
            wing_seal = _seal_exterior(walls, scale, oblique, allowed,
                                       EXTERIOR_RECOVERY_SEAL_M, cardinal=False)
            rooms = _recover_rooms(rooms, wing_seal, scale, ink)
        wider = _seal_exterior(walls, scale, directions, allowed, EXTERIOR_RECOVERY_SEAL_M)
        return _recover_rooms(rooms, wider, scale, ink)
    return rooms


def restore_swing_split_rooms(before: RoomMap, after: RoomMap, swing: np.ndarray, physical: np.ndarray,
                            scale: Scale) -> tuple[RoomMap, set[int]]:
    """Retain small enclosed rooms erased by a swing chord through their floor."""
    if not swing.any():
        return after, set()
    obstructed = np.unique(before.labels[(after.labels > 0) | after.exterior | (physical != 0)])
    candidates = np.setdiff1d(np.unique(before.labels[swing != 0]), obstructed)
    tiny = [int(room) for room in candidates if room > 0
            and before.areas_px[room - 1] < TINY_ROOM_M2 * scale.px_per_m**2]
    if not tiny:
        return after, set()
    lookup = np.zeros(before.count + 1, dtype=np.int32)
    restored = range(after.count + 1, after.count + 1 + len(tiny))
    lookup[tiny] = restored
    areas = after.areas_px + tuple(before.areas_px[room - 1] for room in tiny)
    return RoomMap(after.labels + lookup[before.labels], after.exterior, len(areas), areas), set(restored)


def exclude_wall_cavities(labels: np.ndarray, walls: np.ndarray, scale: Scale) -> np.ndarray:
    """Drop long free-space slivers inside double walls, including diagonal walls."""
    distance = cv2.distanceTransform((walls == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    radius = np.zeros(int(labels.max()) + 1, dtype=distance.dtype)
    np.maximum.at(radius, labels.ravel(), distance.ravel())
    keep = radius >= MIN_ROOM_INRADIUS_M * scale.px_per_m
    return np.where(keep[labels], labels, 0)
