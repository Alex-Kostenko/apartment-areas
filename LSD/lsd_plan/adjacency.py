"""Room adjacency graph: shared openings, or facing rooms across a wall gap."""
from __future__ import annotations

import cv2
import numpy as np

from .config import (BOUNDARY_MIN_LEN_M, DOOR_JAMB_COLLINEAR_TOL_M, DOOR_JAMB_MIN_SUPPORT_SHARE,
                     DOOR_JAMB_PARALLEL_M, DOOR_JAMB_SUPPORT_M, DOOR_RADIUS_M,
                     OPENING_CONTACT_CORE_M, OPENING_MAX_M, OPENING_ROOM_TOUCH_M,
                     PARTY_OPENING_MIN_CONTACT_RATIO, SPLIT_LINE_MAX_M)
from .grouping import room_boundaries
from .types import RoomMap, Scale


def adjacency(rooms: RoomMap, wall_mask: np.ndarray | None, scale: Scale,
              openings: np.ndarray | None = None, *,
              party_walls: frozenset[tuple[int, int]] = frozenset()) -> dict[int, set[int]]:
    """Connect rooms via shared openings, with legacy gap matching when omitted."""
    labels = np.where(rooms.exterior, -1, rooms.labels)
    graph = {int(label): set() for label in np.unique(labels) if label > 0}
    if openings is not None:
        return _opening_edges(labels, openings, wall_mask, scale, graph, party_walls)
    if wall_mask is not None:
        labels[(labels == 0) & (wall_mask != 0)] = -1
    max_gap = OPENING_MAX_M * scale.px_per_m
    if not labels.size:
        return graph
    for raster in (labels, labels.T):
        # Only the endpoints of nonzero runs can face a different room.
        transitions = raster[:, 1:] != raster[:, :-1]
        edges = np.zeros(raster.shape, dtype=bool)
        edges[:, 1:] = transitions
        edges[:, :-1] |= transitions
        rows, cols = np.nonzero(edges & (raster != 0))
        values = raster[rows, cols]
        left, right = values[:-1], values[1:]
        facing = (
            (rows[:-1] == rows[1:]) & (np.diff(cols) - 1 <= max_gap)
            & (left > 0) & (right > 0) & (left != right)
        )
        for first, second in np.unique(np.column_stack((left[facing], right[facing])), axis=0):
            graph[int(first)].add(int(second))
            graph[int(second)].add(int(first))
    return graph


def _opening_edges(labels, openings, walls, scale, graph, party_walls):
    for _, _, _, contacts in _opening_contacts(labels, openings, walls, scale):
        _connect_contacts(graph, contacts, party_walls)
    return graph


def internal_passage_mask(rooms, openings, walls, stairs, scale, apartments):
    """Keep detected bridges between two rooms of the same apartment untinted."""
    result = np.zeros(openings.shape, dtype=bool)
    if not apartments or not openings.any():
        return result
    room_owner = {room: index for index, apartment in enumerate(apartments)
                  for room in apartment.room_ids}
    labels = np.where(rooms.exterior, 0, rooms.labels)
    physical = ((walls != 0) & (openings == 0)).astype(np.uint8)
    tolerance = scale.px(DOOR_JAMB_COLLINEAR_TOL_M)
    jambs = cv2.dilate(physical, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * tolerance + 1,) * 2))
    for area, bridge, reached, contacts in _opening_contacts(labels, openings, walls, scale):
        if len(contacts) != 2:
            continue
        first, second = (room_owner.get(room) for room, _ in contacts)
        if first is not None and first == second:
            if not np.any(reached & (rooms.exterior[area] | (stairs[area] != 0))):
                if _has_jambs(bridge, area, jambs, scale):
                    result[area] |= bridge
    return result


def _has_jambs(bridge, area, jambs, scale):
    """Require collinear wall support (>= 80% of the span) beyond both ends along the opening axis."""
    points = np.column_stack(np.nonzero(bridge)).astype(np.float64)
    if len(points) < 2:
        return False
    centered = points - points.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    axis = axes[:, -1]
    along = centered @ axis
    if np.ptp(along) < scale.px(0.75 * DOOR_RADIUS_M[0]):
        return False
    center = points.mean(axis=0) + [area[0].start, area[1].start]
    support = scale.px(DOOR_JAMB_SUPPORT_M)
    normal = np.array([-axis[1], axis[0]])
    parallel = scale.px(DOOR_JAMB_PARALLEL_M)
    return all(
        _end_supported(jambs, center, axis, normal, end + direction * np.arange(support, 3 * support + 1),
                       parallel)
        for end, direction in ((along.min(), -1), (along.max(), 1))
    )


def _end_supported(jambs, center, axis, normal, offsets, parallel):
    """True when one single parallel line has enough wall support; lines are never merged."""
    for shift in range(-parallel, parallel + 1):
        y, x = np.rint(center + offsets[:, None] * axis + shift * normal).astype(int).T
        valid = (y >= 0) & (y < jambs.shape[0]) & (x >= 0) & (x < jambs.shape[1])
        if np.count_nonzero(jambs[y[valid], x[valid]]) >= DOOR_JAMB_MIN_SUPPORT_SHARE * len(offsets):
            return True
    return False


def _opening_contacts(labels, openings, walls, scale):
    if openings.shape != labels.shape:
        raise ValueError("openings and room labels must have the same shape")
    if not openings.size:
        return
    _, components, stats, _ = cv2.connectedComponentsWithStats(
        (openings != 0).astype(np.uint8), connectivity=8
    )
    reach = scale.px(OPENING_ROOM_TOUCH_M)
    rooms = _room_cores(labels, scale)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    height, width = labels.shape
    for component, (x, y, w, h, _) in enumerate(stats[1:], 1):
        area = np.s_[max(0, y - reach):min(height, y + h + reach),
                     max(0, x - reach):min(width, x + w + reach)]
        bridge = components[area] == component
        mask = bridge.astype(np.uint8)
        passable = 1 if walls is None else (walls[area] == 0) | (mask != 0)
        for _ in range(reach):
            mask = cv2.dilate(mask, kernel) & passable
        touching, counts = np.unique(rooms[area][mask != 0], return_counts=True)
        contacts = [(int(room), pixels) for room, pixels in zip(touching, counts) if room > 0]
        yield area, bridge, mask != 0, contacts


def _room_cores(labels: np.ndarray, scale: Scale) -> np.ndarray:
    """Room labels without thin fingers, such as free pores inside a stippled wall."""
    size = max(1, scale.px(OPENING_CONTACT_CORE_M))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    core = cv2.morphologyEx((labels > 0).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    return np.where(core != 0, labels, 0)


def _connect_contacts(graph, contacts, party_walls):
    for index, (first, first_pixels) in enumerate(contacts):
        for second, second_pixels in contacts[index + 1:]:
            ratio = min(first_pixels, second_pixels) / max(first_pixels, second_pixels)
            if (first, second) not in party_walls or ratio >= PARTY_OPENING_MIN_CONTACT_RATIO:
                graph[first].add(second)
                graph[second].add(first)


def attach_line_split(groups, eligible, labels, scale):
    """Give an ungrouped room to the group it is parted from by a single drawn line only.

    A fixture outline (bath, counter edge) can cut a small piece off a room; that piece
    has no door of its own, so the door graph leaves it out of every apartment.
    """
    owner = {room: index for index, (rooms, _) in enumerate(groups) for room in rooms}
    extra = {}
    for (a, b), edge in room_boundaries(labels, scale).items():
        if edge.length_m < BOUNDARY_MIN_LEN_M or edge.thick_m > SPLIT_LINE_MAX_M:
            continue
        for loose, held in ((a, b), (b, a)):
            if loose in eligible and loose not in owner and held in owner:
                extra.setdefault(loose, set()).add(owner[held])
    added = {}
    for room, targets in extra.items():
        if len(targets) == 1:
            added.setdefault(targets.pop(), []).append(room)
    return [(tuple(sorted(rooms + tuple(added.get(index, ())))), flag)
            for index, (rooms, flag) in enumerate(groups)]
