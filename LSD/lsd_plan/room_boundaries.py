"""Separate measurement contours at narrow openings within an apartment."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .types import Scale

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def propagate_room_ids(rooms: np.ndarray, inside: np.ndarray) -> np.ndarray:
    pending = inside & (rooms == 0)
    while pending.any():
        nearby = cv2.dilate(rooms, _CROSS)
        reached = pending & (nearby != 0)
        if not reached.any():
            break
        rooms[reached] = nearby[reached]
        pending[reached] = False
    return rooms


def _room_axis(inside: np.ndarray, angles: tuple[float, ...]) -> float:
    contours, _ = cv2.findContours(inside.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = (0.0, *angles)
    scores = np.zeros(len(candidates))
    for contour in contours:
        corners = cv2.approxPolyDP(contour, 2, True).reshape(-1, 2)
        deltas = np.roll(corners, -1, axis=0) - corners
        length = np.linalg.norm(deltas, axis=1)
        heading = np.arctan2(deltas[:, 1], deltas[:, 0])
        for i, candidate in enumerate(candidates):
            error = (heading - candidate + math.pi / 4) % (math.pi / 2) - math.pi / 4
            scores[i] += length[np.abs(error) <= math.radians(5)].sum()
    return math.remainder(candidates[int(np.argmax(scores))], math.pi / 2)


def _doorway_cores(inside: np.ndarray, scale: Scale, angle: float) -> np.ndarray:
    wall = (~inside).astype(np.uint8)
    length = 2 * (scale.px(1.0) // 2) + 1
    closed = wall.copy()
    for direction in (angle, angle + math.pi / 2):
        if abs(math.sin(direction)) < 1e-3:
            kernel = np.ones((1, length), np.uint8)
        elif abs(math.cos(direction)) < 1e-3:
            kernel = np.ones((length, 1), np.uint8)
        else:
            half = length // 2
            kernel = np.zeros((length, length), np.uint8)
            dx, dy = round(half * math.cos(direction)), round(half * math.sin(direction))
            cv2.line(kernel, (half - dx, half - dy), (half + dx, half + dy), 1)
        closed |= cv2.morphologyEx(wall, cv2.MORPH_CLOSE, kernel)
    return closed == 0


def split_room_boundaries(rooms: np.ndarray, inside: np.ndarray, scale: Scale,
                          angles: tuple[float, ...], physical: np.ndarray | None = None) -> np.ndarray:
    minimum = 3 * scale.px_per_m ** 2
    ids, areas = np.unique(rooms[rooms != 0], return_counts=True)
    large = ids[areas >= 2 * minimum]
    if not large.size:
        return rooms
    angle = _room_axis(inside, angles)
    cores = _doorway_cores(inside, scale, angle)
    physical_cores = None
    next_id = int(rooms.max()) + 1
    for room in large:
        region = rooms == room
        pieces, kept = _room_cores(region, cores, minimum)
        if kept.size < 2 and physical is not None and abs(angle) > math.radians(5):
            # In diagonal wings a thin wall may be covered by the paint.
            if physical_cores is None:
                clearance = 2 * scale.px(0.03) + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (clearance, clearance))
                free = cv2.erode((inside & (physical == 0)).astype(np.uint8), kernel)
                physical_cores = _doorway_cores(free != 0, scale, angle)
            pieces, kept = _room_cores(region, physical_cores, minimum)
        if kept.size < 2:
            continue
        seeds = np.zeros_like(rooms)
        for index, piece in enumerate(kept):
            seeds[pieces == piece] = room if index == 0 else next_id
            if index:
                next_id += 1
        propagate_room_ids(seeds, region)
        reached = seeds != 0
        rooms[reached] = seeds[reached]
    return rooms


def _room_cores(region: np.ndarray, cores: np.ndarray, minimum: float) -> tuple[np.ndarray, np.ndarray]:
    _, pieces, stats, _ = cv2.connectedComponentsWithStats((region & cores).astype(np.uint8), connectivity=4)
    sizes = stats[:, cv2.CC_STAT_AREA]
    kept = np.flatnonzero(sizes[1:] >= minimum) + 1
    if sizes[kept].sum() < 0.8 * region.sum():
        kept = kept[:0]
    return pieces, kept
