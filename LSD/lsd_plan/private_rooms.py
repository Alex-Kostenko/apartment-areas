"""Find and attach service rooms omitted by the doorway graph."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import cv2
import numpy as np

from . import config as C
from .fixtures import Fixture, RoomKind, classify_room
from .ocr import is_kitchen
from .types import Scale, WallBand, Word

Group = tuple[tuple[int, ...], bool]


def _fixture_room(fixture: Fixture, labels: np.ndarray, scale: Scale) -> int:
    """Vote from the rim outside the fixture, which may enclose its own component."""
    polygon = np.rint(fixture.outline).astype(np.int32)
    reach = scale.px(C.FIXTURE_ROOM_REACH_M)
    x0, y0 = np.maximum(0, polygon.min(axis=0) - reach)
    x1, y1 = polygon.max(axis=0) + reach + 1
    tile = labels[y0:y1, x0:x1]
    if not tile.size:
        return 0
    outline = np.zeros(tile.shape, dtype=np.uint8)
    cv2.fillConvexPoly(outline, polygon - (x0, y0), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    rim = cv2.dilate(outline, kernel) > outline
    votes = tile[rim & (tile > 0)]
    return int(np.bincount(votes).argmax()) if votes.size else 0


def room_kinds(labels: np.ndarray, areas: dict[int, float], fixtures: Iterable[Fixture],
               words: dict[int, list[Word]], scale: Scale) -> dict[int, RoomKind]:
    by_room = defaultdict(list)
    for fixture in fixtures:
        by_room[_fixture_room(fixture, labels, scale)].append(fixture)
    kinds = {}
    for room, area in areas.items():
        tokens = words.get(room, ())
        evidence = by_room[room] if area >= C.FIXTURE_ROOM_MIN_M2 else ()
        kind = classify_room(evidence, tokens)
        if kind == "kitchen" and area < C.FIXTURE_KITCHEN_MIN_M2 and not any(map(is_kitchen, tokens)):
            continue  # A disconnected counter run can hold several fixture symbols.
        if kind != "unknown":
            kinds[room] = kind
    return kinds


def _sample_rooms(labels: np.ndarray, face: np.ndarray, normal: np.ndarray,
                  reach: int) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.arange(reach + 1)[:, None, None] * normal
    height, width = labels.shape
    x, y = np.rint(face + offsets).astype(int).transpose(2, 0, 1)
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    values = np.where(valid, labels[y.clip(0, height - 1), x.clip(0, width - 1)], -1)
    first = (values != 0).argmax(axis=0)
    return values[first, np.arange(len(face))], first


def _partition_contacts(labels: np.ndarray, band: WallBand, scale: Scale) -> dict[tuple[int, int], int]:
    if band.kind != "partition" or band.thickness_px > scale.px_per_m * C.PARTITION_GAP_MAX_M:
        return {}
    a, b, c, d = band.polygon
    if np.linalg.norm(b - a) < np.linalg.norm(d - a):
        b, d = d, b
    span = int(np.linalg.norm(b - a))
    width = np.linalg.norm(d - a)
    if not span or not width:
        return {}
    normal = (d - a) / width
    steps = np.linspace(0, 1, span, endpoint=False)[:, None]
    reach = scale.px(C.PRIVATE_PARTITION_ROOM_REACH_M)
    left, left_gap = _sample_rooms(labels, a + steps * (b - a), -normal, reach)
    right, right_gap = _sample_rooms(labels, d + steps * (c - d), normal, reach)
    midpoint = 0.5 * (a + d + steps * ((b - a) + (c - d)))
    center, _ = _sample_rooms(labels, midpoint, normal, 0)
    near = np.minimum(left_gap, right_gap) <= scale.px(C.PRIVATE_PARTITION_NEAR_FACE_M)
    mask = (center >= 0) & near & (left > 0) & (right > 0) & (left != right)
    pairs = np.sort(np.column_stack((left[mask], right[mask])), axis=1)
    keys, counts = np.unique(pairs, axis=0, return_counts=True)
    return {tuple(map(int, key)): int(count) for key, count in zip(keys, counts)}


def attach_private_rooms(groups: list[Group], private: set[int], labels: np.ndarray,
                         partitions: Iterable[WallBand], scale: Scale) -> list[Group]:
    """Assign an orphan to the flat sharing the longest verified thin partition."""
    owners = {room: index for index, (rooms, _) in enumerate(groups) for room in rooms}
    missing = private - owners.keys()
    if not missing:
        return groups
    contacts: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for band in partitions:
        for (first, second), length in _partition_contacts(labels, band, scale).items():
            for loose, held in ((first, second), (second, first)):
                if loose in missing and held in owners:
                    contacts[loose][owners[held]] += length
    added: dict[int, list[int]] = defaultdict(list)
    for room, targets in contacts.items():
        target = min(targets, key=lambda owner: (-targets[owner], owner))
        if targets[target] >= scale.px(C.BOUNDARY_MIN_LEN_M):
            added[target].append(room)
    return [(tuple(sorted((*rooms, *added[index]))), flag) for index, (rooms, flag) in enumerate(groups)]


def detached_private_rooms(kinds: dict[int, RoomKind], graph: dict[int, set[int]],
                           areas: dict[int, float]) -> set[int]:
    """Keep isolated service rooms out of generic fragment and standalone grouping."""
    return {room for room, kind in kinds.items()
            if kind != "unknown" and areas[room] < C.APARTMENT_MIN_M2
            and not (graph[room] & areas.keys())}


def _clear_gap_contacts(labels: np.ndarray, scale: Scale) -> dict[tuple[int, int], int]:
    """Count facing room runs across artificial seals in otherwise clear space."""
    contacts: dict[tuple[int, int], int] = defaultdict(int)
    for raster in (labels, labels.T):
        rows, cols = np.nonzero(raster)
        values = raster[rows, cols]
        first, second = values[:-1], values[1:]
        gap = np.diff(cols) - 1
        clear = ((rows[:-1] == rows[1:]) & (gap > 0) & (gap <= scale.px(C.SERVICE_DOOR_SEAL_MAX_M))
                 & (first > 0) & (second > 0) & (first != second))
        pairs = np.sort(np.column_stack((first[clear], second[clear])), axis=1)
        keys, counts = np.unique(pairs, axis=0, return_counts=True)
        for (a, b), count in zip(keys, counts):
            contacts[int(a), int(b)] += int(count)
    return contacts


def recover_service_doorways(graph: dict[int, set[int]], detached: set[int], faces: np.ndarray,
                             blocked: np.ndarray, eligible: set[int], scale: Scale
                             ) -> dict[int, set[int]]:
    """Restore an unambiguous doorway where the exterior seal split clear floor space."""
    if not detached:
        return graph
    links: dict[int, set[int]] = defaultdict(set)
    for (a, b), count in _clear_gap_contacts(np.where(blocked, -1, faces), scale).items():
        if count < scale.px(C.SERVICE_DOOR_MIN_CONTACT_M):
            continue
        for room, neighbor in ((a, b), (b, a)):
            if room in detached and neighbor in eligible - detached:
                links[room].add(neighbor)
    extra: dict[int, set[int]] = defaultdict(set)
    for room, neighbors in links.items():
        if len(neighbors) == 1:
            neighbor = next(iter(neighbors))
            extra[room].add(neighbor)
            extra[neighbor].add(room)
    return {room: neighbors | extra[room] for room, neighbors in graph.items()}


def service_barriers(exterior: np.ndarray, structural: np.ndarray | None,
                     stairs: np.ndarray | None) -> np.ndarray:
    blocked = exterior if structural is None else exterior | structural
    return blocked if stairs is None else blocked | (stairs != 0)
