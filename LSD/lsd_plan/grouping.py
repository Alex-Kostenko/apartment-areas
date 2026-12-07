"""Plausibility refinement of room groups: attach fragments, split oversized flats.

Works on the room graph only. Wall thickness between rooms (median run of wall
pixels between facing rooms) tells party walls (thick, between flats) from
interior partitions (thin)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (APARTMENT_MAX_M2, APARTMENT_MIN_M2, BOUNDARY_MAX_GAP_M,
                     BOUNDARY_MIN_LEN_M, FRAGMENT_M2, FRAGMENT_PARTITION_PREFERENCE_M,
                     PARTY_WALL_M, SPLIT_LINE_MAX_M, SPLIT_MIN_THICK_M)
from .types import Scale


@dataclass(frozen=True)
class Boundary:
    length_m: float
    thick_m: float


def room_boundaries(labels: np.ndarray, scale: Scale) -> dict:
    """Map (low, high) room-id pairs to their shared boundary length and median wall thickness."""
    if not labels.size or labels.max() <= 0:
        return {}
    max_gap = BOUNDARY_MAX_GAP_M * scale.px_per_m
    base = int(labels.max()) + 1
    keys, gaps = [], []
    for raster in (labels, labels.T):
        rows, cols = np.nonzero(raster)
        values = raster[rows, cols].astype(np.int64)
        gap = np.diff(cols) - 1
        mask = (rows[:-1] == rows[1:]) & (gap > 0) & (gap <= max_gap) & (values[:-1] != values[1:])
        keys.append(np.minimum(values[:-1], values[1:])[mask] * base
                    + np.maximum(values[:-1], values[1:])[mask])
        gaps.append(gap[mask])
    keys, gaps = np.concatenate(keys), np.concatenate(gaps)
    result = {}
    for key in np.unique(keys):
        sel = gaps[keys == key]
        result[(int(key // base), int(key % base))] = Boundary(
            sel.size / scale.px_per_m, float(np.median(sel)) / scale.px_per_m)
    return result


def party_wall_pairs(labels: np.ndarray, walls: np.ndarray, scale: Scale) -> frozenset:
    """Measure true wall gaps even when the furniture fill reached into the wall."""
    bounds = room_boundaries(np.where(walls, 0, labels), scale)
    return frozenset(pair for pair, edge in bounds.items()
                     if edge.length_m >= BOUNDARY_MIN_LEN_M and edge.thick_m >= PARTY_WALL_M)


def _pair(a: int, b: int) -> tuple:
    return (a, b) if a < b else (b, a)


def _area(rooms, areas) -> float:
    return float(sum(areas.get(r, 0.0) for r in rooms))


def _link(first, second, bounds, graph):
    """Total shared boundary and thickest-wall flag between two room sets."""
    length, thick, opened = 0.0, 0.0, False
    for a in first:
        for b in second:
            edge = bounds.get(_pair(a, b))
            if edge is not None and edge.length_m >= BOUNDARY_MIN_LEN_M * 0.5:
                length += edge.length_m
                thick = max(thick, edge.thick_m) if thick == 0 else min(thick, edge.thick_m)
            opened = opened or b in graph.get(a, ())
    return length, thick, opened


def _best_neighbor(index, groups, areas, bounds, graph, cap):
    rooms = groups[index][0]
    size = _area(rooms, areas)
    tiny = size < FRAGMENT_M2
    best, best_score = None, 0.0
    for other, (members, _) in enumerate(groups):
        if other == index or size + _area(members, areas) > cap:
            continue
        length, thick, opened = _link(rooms, members, bounds, graph)
        if length < BOUNDARY_MIN_LEN_M and not opened:
            continue
        party = thick >= PARTY_WALL_M and not opened
        if party and not tiny:
            continue
        score = length * (0.4 if party else 1.0) * (1.5 if opened else 1.0)
        if not tiny and not opened and thick > FRAGMENT_PARTITION_PREFERENCE_M:
            score *= (FRAGMENT_PARTITION_PREFERENCE_M / thick) ** 2
        if score > best_score:
            best, best_score = other, score
    return best


def attach_fragments(groups, areas, bounds, graph, minimum=APARTMENT_MIN_M2, cap=APARTMENT_MAX_M2):
    """Merge groups smaller than `minimum` m2 into the neighbour they share most wall with."""
    groups = list(groups)
    while True:
        merged = False
        for index in sorted(range(len(groups)), key=lambda i: _area(groups[i][0], areas)):
            if _area(groups[index][0], areas) >= minimum:
                return groups
            target = _best_neighbor(index, groups, areas, bounds, graph, cap)
            if target is not None:
                rooms = tuple(sorted(groups[index][0] + groups[target][0]))
                keep = [g for i, g in enumerate(groups) if i not in (index, target)]
                groups = keep + [(rooms, groups[index][1] or groups[target][1])]
                merged = True
                break
        if not merged:
            return groups


def _components(rooms, edges):
    remaining, parts = set(rooms), []
    while remaining:
        stack, part = [remaining.pop()], set()
        part.update(stack)
        while stack:
            node = stack.pop()
            for nxt in edges.get(node, ()):
                if nxt in remaining:
                    remaining.discard(nxt)
                    part.add(nxt)
                    stack.append(nxt)
        parts.append(tuple(sorted(part)))
    return parts


def _strength(a, b, bounds):
    """Cost of cutting the connection a-b: short and thick connections are cheap."""
    edge = bounds.get(_pair(a, b))
    if edge is None:
        return 0.5
    return edge.length_m / (4.0 if edge.thick_m >= SPLIT_MIN_THICK_M else 1.0)


def _split_edges(rooms, bounds, graph):
    """Door graph inside a group; parts attached by wall contact alone hang on their longest boundary."""
    edges = {r: set(graph.get(r, ())) & set(rooms) for r in rooms}
    parts = _components(rooms, edges)
    for part in sorted(parts, key=len)[:-1]:
        shared = [(bounds[_pair(a, b)].length_m, a, b) for a in part for b in rooms
                  if b not in part and _pair(a, b) in bounds]
        if shared:
            _, a, b = max(shared)
            edges[a].add(b)
            edges[b].add(a)
    return edges


def _bisect(rooms, areas, bounds, graph, minimum):
    """Cheapest single connection whose removal leaves two parts of at least `minimum` m2."""
    edges = _split_edges(rooms, bounds, graph)
    best, best_cost = None, None
    for a in rooms:
        for b in edges[a]:
            if a >= b:
                continue
            edges[a].discard(b)
            edges[b].discard(a)
            parts = _components(rooms, edges)
            edges[a].add(b)
            edges[b].add(a)
            cost = _strength(a, b, bounds)
            if len(parts) == 2 and min(_area(p, areas) for p in parts) >= minimum \
                    and (best_cost is None or cost < best_cost):
                best, best_cost = parts, cost
    return best


def split_oversized(groups, areas, bounds, graph, cap=APARTMENT_MAX_M2, minimum=APARTMENT_MIN_M2):
    """Recursively cut groups larger than `cap` m2 at their cheapest connection."""
    out, queue = [], list(groups)
    while queue:
        rooms, flag = queue.pop()
        parts = _bisect(rooms, areas, bounds, graph, minimum) if _area(rooms, areas) > cap else None
        if parts is None:
            out.append((rooms, flag))
        else:
            queue.extend((part, True) for part in parts)
    return out


def refine_groups(groups, room_areas_m2, labels, graph, scale: Scale):
    """Split oversized groups on thick walls, then attach fragments to neighbours."""
    if not any(_area(rooms, room_areas_m2) >= APARTMENT_MIN_M2 for rooms, _ in groups):
        return list(groups)  # scale or drawing is not apartment-sized: nothing to judge against
    bounds = room_boundaries(labels, scale)
    split = split_oversized(groups, room_areas_m2, bounds, graph)
    attached = attach_fragments(split, room_areas_m2, bounds, graph)
    joined = attach_fragments(attached, room_areas_m2, bounds, graph, minimum=FRAGMENT_M2, cap=float("inf"))
    return split_oversized(joined, room_areas_m2, bounds, graph)


def _interior_links(bounds, graph, areas):
    pairs = set(bounds) | {(_pair(a, b)) for a in areas for b in graph.get(a, ()) if b in areas}
    for a, b in pairs:
        if a not in areas or b not in areas:
            continue
        edge = bounds.get((a, b), Boundary(0.0, 0.0))
        opened = b in graph.get(a, ())
        if opened or (edge.length_m >= BOUNDARY_MIN_LEN_M and edge.thick_m < PARTY_WALL_M):
            yield (not opened, -edge.length_m, edge.thick_m, a, b)


def group_interior(anchors, areas, labels, walls, graph, scale):
    """Join door-linked rooms first, then use the longest non-structural boundaries.

    Each populated living room anchors its own group. Retain disconnected rooms
    as separate groups when a boundary cannot establish their ownership.
    """
    bounds = room_boundaries(np.where(walls, 0, labels) if walls is not None else labels, scale)
    owners = {room: room for room in areas}
    members = {room: [room] for room in areas}
    sizes = dict(areas)
    for _, _, _, a, b in sorted(_interior_links(bounds, graph, areas)):
        first, second = owners[a], owners[b]
        if first == second or (first in anchors and second in anchors):
            continue
        if sizes[first] + sizes[second] > APARTMENT_MAX_M2:
            continue
        if second in anchors:
            first, second = second, first
        for room in members[second]:
            owners[room] = first
        members[first].extend(members.pop(second))
        sizes[first] += sizes.pop(second)
    return [(tuple(sorted(rooms)), False) for rooms in members.values() if rooms]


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
