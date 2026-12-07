"""Grouping of detected rooms into flats: door graph, shared landings, kitchen-based splitting."""
from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from itertools import combinations

import cv2
import numpy as np

from plan_text import RoomText

# A shared landing joins neighbouring flats through their entrance doors. It is small, and removing it
# leaves at least two parts that are each big enough to be a flat; a flat's own lobby never does.
HUB_MAX_AREA_M2 = 5.5
HUB_MAX_ROOMS = 2
SPLIT_MIN_M2 = 100.0
FLAT_PART_M2 = 32.0
MIN_CLEAR_OPENING_M = 0.25
PORTAL_REACH_M = 0.85
MAX_GAP_FRAGMENT_M2 = 1.15


def connections(labels: np.ndarray, openings: np.ndarray, walls: np.ndarray, allowed: set[int],
                ppm: float) -> dict:
    """Link rooms through continuous clear gaps along the normals of the closing lines.

    Rays stop at structural walls and at the first room-sized region, including exclusions.
    Tiny cells between repeated closing lines are transparent to the ray.
    """
    graph = {room: {} for room in allowed}
    height, width = labels.shape
    blocked = walls != 0
    yy, xx = np.nonzero(openings & ~blocked)
    usable = np.zeros(int(labels.max()) + 1, bool)
    usable[list(allowed)] = True
    cells = np.bincount(labels.ravel(), minlength=len(usable))
    stop = usable | (cells >= MAX_GAP_FRAGMENT_M2 * ppm * ppm)
    stop[0] = False
    reach = max(2, round(ppm * PORTAL_REACH_M))
    minimum = max(2, round(ppm * MIN_CLEAR_OPENING_M))

    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        sides = []
        for sign in (-1, 1):
            hit = np.zeros(len(xx), dtype=np.int32)
            active = np.ones(len(xx), bool)
            for distance in range(1, reach + 1):
                y = yy + sign * dy * distance
                x = xx + sign * dx * distance
                active &= (0 <= y) & (y < height) & (0 <= x) & (x < width)
                idx = np.flatnonzero(active)
                clear = ~blocked[y[idx], x[idx]]
                if dx and dy:
                    # A diagonal step cannot slip between two wall pixels at a corner.
                    clear &= ~blocked[y[idx] - sign * dy, x[idx]]
                    clear &= ~blocked[y[idx], x[idx] - sign * dx]
                active[idx] = clear
                idx = idx[active[idx]]
                targets = labels[y[idx], x[idx]]
                finished = idx[stop[targets]]
                hit[finished] = targets[stop[targets]]
                active[finished] = False
                if not active.any():
                    break
            sides.append(hit)

        left, right = sides
        valid = usable[left] & usable[right] & (left != right)
        along = yy if dx else xx
        samples = np.unique(np.column_stack((np.minimum(left[valid], right[valid]),
                                             np.maximum(left[valid], right[valid]), along[valid])), axis=0)
        # Several rays can hit the same doorway coordinate. Measure contiguous coordinates once.
        previous = (-1, -1, -2)
        run = 0
        for a, b, pos in samples:
            run = run + 1 if previous == (a, b, pos - 1) else 1
            if run == minimum:
                graph[int(a)][int(b)] = graph[int(b)][int(a)] = 1.0
            previous = (a, b, pos)
    return graph


def regroup(graph: dict, seeds: dict[int, str]) -> dict[int, str]:
    if not seeds:
        groups = {}
        group_count = 0
        for room in sorted(graph):
            if room in groups:
                continue
            group_count += 1
            group = f"A{group_count}"
            stack = [room]
            groups[room] = group
            while stack:
                for other in graph[stack.pop()]:
                    if other not in groups:
                        groups[other] = group
                        stack.append(other)
        return groups
    best = {room: 0.0 for room in seeds}
    groups = seeds.copy()
    queue = [(0.0, room) for room in seeds]
    heapq.heapify(queue)
    while queue:
        distance, room = heapq.heappop(queue)
        if distance != best[room]:
            continue
        for other, cost in graph[room].items():
            step = distance + cost
            if step < best.get(other, math.inf):
                best[other], groups[other] = step, groups[room]
                heapq.heappush(queue, (step, other))
    return groups


def _parts(graph: dict, area: dict[int, float], removed: frozenset[int], within: set[int]) -> list[float]:
    """Total room area of each connected part of `within` once `removed` rooms are taken out."""
    seen = set(removed)
    totals = []
    for start in within:
        if start in seen:
            continue
        total, stack = 0.0, [start]
        seen.add(start)
        while stack:
            node = stack.pop()
            total += area[node]
            for other in graph[node]:
                if other in within and other not in seen:
                    seen.add(other)
                    stack.append(other)
        totals.append(total)
    return totals


def _components(graph: dict, hubs: set[int]) -> list[set[int]]:
    seen, result = set(hubs), []
    for start in graph:
        if start in seen:
            continue
        part, stack = {start}, [start]
        seen.add(start)
        while stack:
            for other in graph[stack.pop()]:
                if other not in seen:
                    seen.add(other)
                    part.add(other)
                    stack.append(other)
        result.append(part)
    return result


def find_hubs(graph: dict, area: dict[int, float]) -> set[int]:
    """Small shared rooms (landings, stair strips) that join several flats.

    A group of up to HUB_MAX_ROOMS small rooms is shared when taking it out splits a connected piece of at least
    SPLIT_MIN_M2 into at least two parts of FLAT_PART_M2 or more. A flat's own lobby never qualifies: removing it
    leaves single rooms, and a piece below SPLIT_MIN_M2 is a single flat anyway. Two rooms are tried together
    because a landing and a stair strip often link the same pair of flats on two sides.
    """
    hubs: set[int] = set()
    changed = True
    while changed:
        changed = False
        for part in _components(graph, hubs):
            if sum(area[room] for room in part) < SPLIT_MIN_M2:
                continue
            small = [room for room in part if area[room] <= HUB_MAX_AREA_M2 and len(graph[room]) >= 2]
            best: tuple[float, tuple[int, ...]] | None = None
            for size in range(1, HUB_MAX_ROOMS + 1):
                for group in combinations(small, size):
                    totals = _parts(graph, area, frozenset(group), part)
                    flats = [t for t in totals if t >= FLAT_PART_M2]
                    if len(flats) >= 2 and (best is None or min(flats) > best[0]):
                        best = (min(flats), group)
                if best:
                    break
            if best:
                hubs.update(best[1])
                changed = True
                break
    return hubs


def without_rooms(graph: dict, removed: set[int]) -> dict:
    return {room: {other: cost for other, cost in links.items() if other not in removed}
            for room, links in graph.items() if room not in removed}


def keep_flats(groups: dict[int, str], area: dict[int, float], minimum: float) -> dict[int, str]:
    """Drop groups below `minimum` m2 (stair strips, shafts, balconies) and number the rest A1, A2, ..."""
    total = Counter()
    for room, name in groups.items():
        total[name] += area[room]
    order = [name for name in dict.fromkeys(groups.values()) if total[name] >= minimum]
    names = {name: f"A{index}" for index, name in enumerate(order, 1)}
    return {room: names[name] for room, name in groups.items() if name in names}


def split_by_kitchens(groups: dict[int, str], graph: dict, texts: dict[int, RoomText],
                      area: dict[int, float]) -> dict[int, str]:
    """Split a group that holds several kitchens into one flat per kitchen, by distance through doors.

    Done only when every resulting part is big enough for a flat, so a kitchen word read twice in one flat is harmless.
    """
    kitchens = defaultdict(list)
    for room, name in groups.items():
        if room in texts and texts[room].kitchen:
            kitchens[name].append(room)
    result = dict(groups)
    for name, rooms in kitchens.items():
        if len(rooms) < 2:
            continue
        members = {room for room, owner in groups.items() if owner == name}
        subgraph = {room: {other: cost for other, cost in graph[room].items() if other in members} for room in members}
        parts = regroup(subgraph, {room: f"{name}.{index}" for index, room in enumerate(rooms)})
        sizes = Counter()
        for room, part in parts.items():
            sizes[part] += area[room]
        if len(sizes) == len(rooms) and min(sizes.values()) >= FLAT_PART_M2:
            result.update(parts)
    return result
