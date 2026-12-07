"""Assign connected rooms to apartments using floor-plan labels."""
from __future__ import annotations

from collections import defaultdict, deque
import colorsys
from math import hypot, sqrt

import cv2
import numpy as np

from .config import (MIN_ROOM_M2, OCR_AREA_TOKEN_GAP_HEIGHT_RATIO, OPENING_MAX_M,
                     OPENING_ROOM_TOUCH_M, PRINTED_AREA_REL_TOL, TINY_ROOM_M2)
from .messages import msg
from .ocr import APARTMENT_ID_RE, is_common, is_kitchen, is_outdoor, parse_printed_area
from .types import Apartment, RoomMap, Scale, Word


def adjacency(rooms: RoomMap, wall_mask: np.ndarray | None, scale: Scale,
              openings: np.ndarray | None = None) -> dict[int, set[int]]:
    """Connect rooms via shared openings, with legacy gap matching when omitted."""
    labels = np.where(rooms.exterior, -1, rooms.labels)
    graph = {int(label): set() for label in np.unique(labels) if label > 0}
    if openings is not None:
        return _opening_edges(labels, openings, wall_mask, scale, graph)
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


def _opening_edges(labels, openings, walls, scale, graph):
    if openings.shape != labels.shape:
        raise ValueError("openings and room labels must have the same shape")
    if not openings.size:
        return graph
    _, components, stats, _ = cv2.connectedComponentsWithStats(
        (openings != 0).astype(np.uint8), connectivity=8
    )
    reach = scale.px(OPENING_ROOM_TOUCH_M)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    height, width = labels.shape
    for component, (x, y, w, h, _) in enumerate(stats[1:], 1):
        area = np.s_[max(0, y - reach):min(height, y + h + reach),
                     max(0, x - reach):min(width, x + w + reach)]
        mask = (components[area] == component).astype(np.uint8)
        passable = 1 if walls is None else (walls[area] == 0) | (mask != 0)
        for _ in range(reach):
            mask = cv2.dilate(mask, kernel) & passable
        touching = np.unique(labels[area][mask != 0])
        neighbors = {int(room) for room in touching if room > 0}
        for room in neighbors:
            graph[room].update(neighbors - {room})
    return graph


def _center(word: Word) -> tuple[float, float]:
    return (word.x0 + word.x1) / 2, (word.y0 + word.y1) / 2


def _room_words(labels: np.ndarray, words: list[Word]) -> dict[int, list[Word]]:
    assigned = defaultdict(list)
    height, width = labels.shape
    for word in words:
        x, y = _center(word)
        if 0 <= x < width and 0 <= y < height:
            room = int(labels[int(y), int(x)])
            if room > 0:
                assigned[room].append(word)
    return assigned


def _printed_areas(words: list[Word]) -> list[float]:
    ordered = sorted(words, key=lambda word: word.x0)
    areas = []
    for index, word in enumerate(ordered):
        value = parse_printed_area(word.text)
        if value is None and word.text.strip().replace(",", ".").replace(".", "", 1).isdigit():
            text, previous = word.text, word
            for neighbor in ordered[index + 1:]:
                if min(word.y1, neighbor.y1) <= max(word.y0, neighbor.y0):
                    continue
                if neighbor.x0 - previous.x1 > OCR_AREA_TOKEN_GAP_HEIGHT_RATIO * (word.y1 - word.y0):
                    break
                text += " " + neighbor.text
                value = parse_printed_area(text)
                if value is not None or neighbor.text.casefold().strip() != "m":
                    break
                previous = neighbor
        if value is not None:
            areas.append(value)
    return areas


def _groups(graph: dict[int, set[int]], eligible: set[int], kitchens: set[int]):
    remaining = set(eligible)
    for start in sorted(eligible):
        if start not in remaining:
            continue
        component = {start}
        queue = deque([start])
        remaining.remove(start)
        while queue:
            neighbors = graph[queue.popleft()] & remaining
            remaining.difference_update(neighbors)
            component.update(neighbors)
            queue.extend(sorted(neighbors))
        seeds = sorted(component & kitchens)
        if len(seeds) <= 1:
            yield tuple(sorted(component)), False
            continue
        queue = deque(seeds)
        owner = {room: room for room in seeds}
        members = {room: [room] for room in seeds}
        while queue:
            room = queue.popleft()
            for neighbor in sorted(graph[room] & component):
                if neighbor not in owner:
                    owner[neighbor] = owner[room]
                    members[owner[room]].append(neighbor)
                    queue.append(neighbor)
        for group in members.values():
            yield tuple(sorted(group)), True


def _room_geometry(labels: np.ndarray):
    y, x = np.nonzero(labels > 0)
    ids = labels[y, x]
    return np.bincount(ids), np.bincount(ids, weights=x), np.bincount(ids, weights=y)


def _apartment_ids(groups, centers, tokens, labels, order):
    candidates = []
    room_group = {room: index for index, (rooms, _) in enumerate(groups) for room in rooms}
    height, width = labels.shape
    for token in tokens:
        x, y = _center(token)
        direct = room_group.get(int(labels[int(y), int(x)])) if 0 <= x < width and 0 <= y < height else None
        for index, (cx, cy) in enumerate(centers):
            candidates.append((index != direct, hypot(x - cx, y - cy), index, token.text))
    assigned, used = {}, set()
    for _, _, index, name in sorted(candidates):
        if index not in assigned and name not in used:
            assigned[index] = name
            used.add(name)
    sequence = 1
    for index in order:
        if index not in assigned:
            while f"A{sequence}" in used:
                sequence += 1
            assigned[index] = f"A{sequence}"
            sequence += 1
    return assigned


def _details(rooms, split, kitchens, labels, area, locale):
    notes = []
    kitchen = bool(kitchens.intersection(rooms))
    printed = [value for room in rooms for value in _printed_areas(labels.get(room, []))]
    agrees = bool(printed) and abs(area - sum(printed)) <= PRINTED_AREA_REL_TOL * sum(printed)
    if not kitchen:
        notes.append("note_no_kitchen")
    if split:
        notes.append("note_many_kitchens")
    if len(rooms) > 1 and any(room not in labels for room in rooms):
        notes.append("note_unlabeled_rooms_joined")
    if printed and not agrees:
        notes.append("note_size_outlier")
    confidence = "high" if kitchen and agrees else "medium" if kitchen else "low"
    return confidence, tuple(msg(locale, key) for key in notes)


def _apartments(groups, geometry, labels, words, words_by_room, kitchens, scale, locale):
    counts, x_sums, y_sums = geometry
    sizes = [sum(counts[room] for room in rooms) for rooms, _ in groups]
    centers = [
        (sum(x_sums[r] for r in rooms) / size, sum(y_sums[r] for r in rooms) / size)
        for (rooms, _), size in zip(groups, sizes)
    ]
    order = sorted(range(len(groups)), key=centers.__getitem__)
    tokens = [word for word in words if APARTMENT_ID_RE.fullmatch(word.text)]
    ids = _apartment_ids(groups, centers, tokens, labels, order)
    owner_lookup = np.full(len(counts), -1, dtype=np.int16)
    apartments = []
    for index in order:
        rooms, split = groups[index]
        area = sizes[index] / scale.px_per_m**2
        confidence, notes = _details(rooms, split, kitchens, words_by_room, area, locale)
        hue = (len(apartments) * (sqrt(5) - 1) / 2) % 1
        color = tuple(round(channel * 255) for channel in colorsys.hsv_to_rgb(hue, 0.65, 0.95))
        owner_lookup[list(rooms)] = len(apartments)
        apartments.append(Apartment(ids[index], rooms, area, confidence, color, notes))
    owner = np.full(labels.shape, -1, dtype=np.int16)
    positive = labels > 0
    owner[positive] = owner_lookup[labels[positive]]
    return apartments, owner


def group_apartments(
    rooms: RoomMap, words: list[Word], scale: Scale, locale: str,
    openings: np.ndarray | None = None, wall_mask: np.ndarray | None = None,
) -> tuple[list[Apartment], np.ndarray, list[str]]:
    """Group rooms, returning apartments, zero-based ownership and localized warnings."""
    labels = np.where(rooms.exterior, 0, rooms.labels)
    words_by_room = _room_words(labels, words)
    graph = adjacency(rooms, wall_mask, scale, openings)
    eligible = graph.keys() - {
        room for room, tokens in words_by_room.items()
        if any(is_common(word) or is_outdoor(word) for word in tokens)
    }
    kitchens = {room for room in eligible if any(map(is_kitchen, words_by_room.get(room, ())))}
    geometry = _room_geometry(labels)
    minimum_area = (TINY_ROOM_M2 if openings is not None else MIN_ROOM_M2) * scale.px_per_m**2
    groups = [
        (group, split) for group, split in _groups(graph, eligible, kitchens)
        if (openings is not None and kitchens.intersection(group))
        or sum(geometry[0][room] for room in group) >= minimum_area
    ]
    apartments, owner = _apartments(groups, geometry, labels, words, words_by_room, kitchens, scale, locale)
    warnings = []
    if not words:
        warnings.append("warn_no_ocr")
    elif eligible and len(eligible & words_by_room.keys()) < len(eligible - words_by_room.keys()):
        warnings.append("warn_few_labels")
    if not apartments:
        warnings.append("warn_no_apartments")
    if scale.source == "assumed":
        warnings.append("warn_scale_assumed")
    return apartments, owner, [msg(locale, key) for key in warnings]
