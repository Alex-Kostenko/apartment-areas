"""Room adjacency graph: shared openings, or facing rooms across a wall gap."""
from __future__ import annotations

import cv2
import numpy as np

from .config import (BOUNDARY_MIN_LEN_M, OPENING_CONTACT_CORE_M, OPENING_MAX_M, OPENING_ROOM_TOUCH_M,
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
    if openings.shape != labels.shape:
        raise ValueError("openings and room labels must have the same shape")
    if not openings.size:
        return graph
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
        mask = (components[area] == component).astype(np.uint8)
        passable = 1 if walls is None else (walls[area] == 0) | (mask != 0)
        for _ in range(reach):
            mask = cv2.dilate(mask, kernel) & passable
        touching, counts = np.unique(rooms[area][mask != 0], return_counts=True)
        contacts = [(int(room), pixels) for room, pixels in zip(touching, counts) if room > 0]
        _connect_contacts(graph, contacts, party_walls)
    return graph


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
