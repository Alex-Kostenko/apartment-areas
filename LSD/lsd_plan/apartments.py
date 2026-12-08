"""Assign connected rooms to apartments using floor-plan labels."""
from __future__ import annotations

from collections import defaultdict, deque
import colorsys
from math import hypot, sqrt

import numpy as np

from .adjacency import adjacency, attach_line_split  # noqa: F401  (adjacency re-exported)
from .apartment_warnings import group_warnings
from .fixtures import Fixture
from .private_rooms import (attach_private_rooms, detached_private_rooms, recover_service_doorways,
                            room_kinds, service_barriers)
from .grouping import group_interior, party_wall_pairs, refine_groups
from .config import (OCR_ID_MIN_CONFIDENCE, MIN_ROOM_M2, LIVING_ANCHOR_MIN_M2, OCR_AREA_TOKEN_GAP_HEIGHT_RATIO, PRINTED_AREA_REL_TOL,
                     TINY_ROOM_M2)
from .messages import msg
from .ocr import (APARTMENT_ID_RE, floor_areas, has_floor_prefix, is_common, is_kitchen,
                  is_living, is_outdoor, is_private, is_shared_landing, parse_printed_area)
from .rooms import exclude_wall_cavities
from .stairs import exclude_stair_rooms
from .types import Apartment, RoomMap, Scale, WallBand, Word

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
    if any(has_floor_prefix(word.text) for word in words):
        return floor_areas(words)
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
        if direct is None:
            continue  # drawing numbers, section marks and title-block text lie outside every flat
        candidates.append((hypot(x - centers[direct][0], y - centers[direct][1]), direct, token.text))
    assigned, used = {}, set()
    for _, index, name in sorted(candidates):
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


def _details(rooms, split, kitchens, labels, area, areas, locale):
    notes = []
    kitchen = bool(kitchens.intersection(rooms))
    printed = {room: values for room in rooms if (values := _printed_areas(labels.get(room, [])))}
    explicit = any(has_floor_prefix(word.text) for room in rooms for word in labels.get(room, ()))
    checked_area = sum(areas[room] for room in printed) if explicit else area
    total = sum(map(sum, printed.values()))
    agrees = bool(printed) and abs(checked_area - total) <= PRINTED_AREA_REL_TOL * total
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
    tokens = [word for word in words
              if APARTMENT_ID_RE.fullmatch(word.text) and word.conf >= OCR_ID_MIN_CONFIDENCE]
    ids = _apartment_ids(groups, centers, tokens, labels, order)
    owner_lookup = np.full(len(counts), -1, dtype=np.int16)
    apartments = []
    for index in order:
        rooms, split = groups[index]
        area = sizes[index] / scale.px_per_m**2
        room_areas = {room: counts[room] / scale.px_per_m**2 for room in rooms}
        confidence, notes = _details(rooms, split, kitchens, words_by_room, area, room_areas, locale)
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
    stair_mask: np.ndarray | None = None, *, floor_captions: bool = False,
    fixtures: tuple[Fixture, ...] = (), partitions: tuple[WallBand, ...] = (), blocked: np.ndarray | None = None,
    restored: set[int] | None = None,
) -> tuple[list[Apartment], np.ndarray, list[str]]:
    """Group rooms, returning apartments, zero-based ownership and localized warnings."""
    labels = exclude_stair_rooms(np.where(rooms.exterior, 0, rooms.labels), stair_mask)
    thick_walls = frozenset()
    if openings is not None and wall_mask is not None and labels.size and labels.any():
        labels = exclude_wall_cavities(labels, wall_mask, scale)
        thick_walls = party_wall_pairs(labels, wall_mask, scale)
    words_by_room = _room_words(labels, words)
    graph = adjacency(rooms, wall_mask, scale, openings, party_walls=thick_walls)
    geometry = _room_geometry(labels)
    eligible = (graph.keys() & set(np.flatnonzero(geometry[0]))) - {
        room for room, tokens in words_by_room.items()
        if _excluded_caption(tokens, floor_captions)
    }
    barriers = service_barriers(rooms.exterior, blocked, stair_mask)
    if restored and wall_mask is not None and openings is not None:
        # Verify the real doorway independently of the swing chord that erased the room.
        physical = (wall_mask != 0) & (openings == 0)
        graph = {room: neighbors - restored if room not in restored else set()
                 for room, neighbors in graph.items()}
        graph = recover_service_doorways(graph, restored & eligible, labels, barriers | physical, eligible, scale)
        eligible -= {room for room in restored if not graph.get(room)}
    kitchens = {room for room in eligible if any(map(is_kitchen, words_by_room.get(room, ())))}
    room_m2 = {r: float(geometry[0][r]) / scale.px_per_m**2 for r in eligible}
    kinds = room_kinds(labels, room_m2, fixtures, words_by_room, scale)
    private = {r for r, kind in kinds.items() if kind != "unknown"}
    faces = labels if wall_mask is None else np.where(wall_mask, 0, labels)
    detached = detached_private_rooms(kinds, graph, room_m2) if wall_mask is not None and not floor_captions else set()
    if wall_mask is not None and detached:
        graph = recover_service_doorways(graph, detached, faces, barriers | (wall_mask != 0), eligible, scale)
        detached = detached_private_rooms(kinds, graph, room_m2)
    groups = _eligible_groups(graph, eligible - detached, kitchens - detached,
                              {r: area for r, area in room_m2.items() if r not in detached},
                              labels, wall_mask, openings, scale, words_by_room, floor_captions)
    groups = attach_private_rooms(groups, private, np.where(barriers, -1, faces), partitions, scale)
    groups = attach_line_split(groups, eligible - private, faces, scale)
    apartments, owner = _apartments(groups, geometry, labels, words, words_by_room, kitchens, scale, locale)
    return apartments, owner, group_warnings(apartments, eligible, words, words_by_room, scale, locale)

def _excluded_caption(tokens, floor_captions):
    if floor_captions:
        return (any(is_shared_landing(word) or is_outdoor(word) for word in tokens)
                and not any(map(is_private, tokens)))
    return any(is_common(word) or is_outdoor(word) for word in tokens)

def _eligible_groups(graph, eligible, kitchens, areas, labels, walls, openings, scale,
                     words_by_room, floor_captions):
    minimum = TINY_ROOM_M2 if openings is not None else MIN_ROOM_M2
    if floor_captions:
        anchors = {room for room in eligible if areas[room] >= LIVING_ANCHOR_MIN_M2
                   and any(map(is_living, words_by_room.get(room, ())))}
        groups = group_interior(anchors or kitchens, areas, labels, walls, graph, scale)
    else:
        groups = list(_groups(graph, eligible, kitchens))
        groups = [g for g in groups if sum(areas[r] for r in g[0]) >= minimum
                  or (openings is not None and kitchens.intersection(g[0]))]
        if openings is not None:
            groups = refine_groups(groups, areas, labels, graph, scale)
    return [g for g in groups if sum(areas[r] for r in g[0]) >= minimum
            or (openings is not None and kitchens.intersection(g[0]))]


def mixed_outdoor_rooms(rooms: RoomMap, words: list[Word]) -> np.ndarray:
    """Identify merged components that contain indoor and outdoor room captions."""
    by_room = _room_words(rooms.labels, words)
    mixed = [room for room, tokens in by_room.items()
             if any(map(is_outdoor, tokens)) and any(map(is_private, tokens))]
    return np.isin(rooms.labels, mixed)
