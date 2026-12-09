"""Doorway-neck split of under-segmented rooms (T26).

A room whose clear space has two wide cores joined only by a doorway-sized neck becomes two rooms.
Cores come from the distance transform; the split line is placed where wall continuation bridges
the opening. Pixels outside ``inside`` (door thresholds, walls) stay unlabelled, and no pixel inside
is ever unlabelled by the split.
"""
from __future__ import annotations

import cv2
import numpy as np

from .room_boundaries import _doorway_cores, _room_axis, propagate_room_ids
from .room_config import ROOM_MIN_M2, ROOM_NECK_MAX_M, ROOM_NECK_MIN_M
from .types import Scale


def split_necks(rooms: np.ndarray, inside: np.ndarray, scale: Scale,
                angles: tuple[float, ...] = ()) -> np.ndarray:
    """Return a copy of ``rooms`` with doorway-neck splits applied; the input is not mutated."""
    out = np.where(inside, rooms, 0).astype(rooms.dtype)
    if not out.any():
        return out
    continuation = _continuation_mask(inside, scale, angles)
    next_id = int(out.max()) + 1
    for label in np.unique(out[out != 0]):
        count, comps = cv2.connectedComponents((out == label).astype(np.uint8), connectivity=4)
        for index in range(1, count):
            pieces = _split_component(comps == index, continuation, scale)
            for piece in range(2, int(pieces.max()) + 1):
                out[pieces == piece] = next_id
                next_id += 1
    return out


def _continuation_mask(inside: np.ndarray, scale: Scale, angles: tuple[float, ...]) -> np.ndarray:
    """Pixels not bridged by a wall continuation across an opening up to the maximal neck width."""
    wide = Scale(scale.px_per_m * ROOM_NECK_MAX_M, scale.source)
    return _doorway_cores(inside, wide, _room_axis(inside, angles))


def _split_component(region: np.ndarray, continuation: np.ndarray, scale: Scale) -> np.ndarray:
    """Piece ids 1..k for one connected component (all ones when it is not split)."""
    seeds = _core_seeds(region, scale)
    if int(seeds.max()) < 2:
        return region.astype(np.int32)
    # Fill clear space first, then the bridged opening, so the cut follows the wall continuation.
    # cv2.dilate rejects CV_32S; float32 holds integer ids exactly (ids << 2**24).
    pieces = seeds.astype(np.float32)
    propagate_room_ids(pieces, region & (continuation | (seeds != 0)))
    propagate_room_ids(pieces, region)
    return _verified_pieces(pieces.astype(np.int32), scale)


def _core_seeds(region: np.ndarray, scale: Scale) -> np.ndarray:
    padded = cv2.copyMakeBorder(region.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    core = distance > ROOM_NECK_MAX_M * scale.px_per_m / 2.0
    _, seeds = cv2.connectedComponents(core.astype(np.uint8), connectivity=4)
    return seeds.astype(np.int32)


def _verified_pieces(pieces: np.ndarray, scale: Scale) -> np.ndarray:
    """Keep only splits across a doorway-wide border between room-sized pieces."""
    ids = [int(i) for i in np.unique(pieces[pieces != 0])]
    parent = {i: i for i in ids}
    borders = _borders(pieces)
    low, high = ROOM_NECK_MIN_M * scale.px_per_m, ROOM_NECK_MAX_M * scale.px_per_m
    for (a, b), length in borders.items():
        if not low <= length <= high:
            _union(parent, a, b)
    min_px = ROOM_MIN_M2 * scale.px_per_m ** 2
    for piece in sorted(ids, key=lambda i: int((pieces == i).sum())):
        merged_area = sum(int((pieces == i).sum()) for i in ids if _find(parent, i) == _find(parent, piece))
        if merged_area < min_px:
            _union(parent, piece, _longest_neighbour(borders, piece))
    return _relabel(pieces, parent)


def _borders(pieces: np.ndarray) -> dict[tuple[int, int], int]:
    """Number of 4-adjacent pixel pairs between every two touching pieces."""
    pairs = []
    for first, second in ((pieces[:, :-1], pieces[:, 1:]), (pieces[:-1], pieces[1:])):
        touching = (first != 0) & (second != 0) & (first != second)
        pairs.append(np.stack([np.minimum(first, second)[touching], np.maximum(first, second)[touching]], axis=1))
    stacked = np.concatenate(pairs)
    if not stacked.size:
        return {}
    unique, counts = np.unique(stacked, axis=0, return_counts=True)
    return {(int(a), int(b)): int(n) for (a, b), n in zip(unique, counts)}


def _longest_neighbour(borders: dict[tuple[int, int], int], piece: int) -> int:
    neighbours = {(b if a == piece else a): n for (a, b), n in borders.items() if piece in (a, b)}
    return max(neighbours, key=neighbours.get) if neighbours else piece


def _find(parent: dict[int, int], i: int) -> int:
    while parent[i] != i:
        i = parent[i]
    return i


def _union(parent: dict[int, int], a: int, b: int) -> None:
    root_a, root_b = _find(parent, a), _find(parent, b)
    if root_a != root_b:
        parent[max(root_a, root_b)] = min(root_a, root_b)


def _relabel(pieces: np.ndarray, parent: dict[int, int]) -> np.ndarray:
    roots = sorted({_find(parent, i) for i in parent})
    out = np.zeros_like(pieces)
    for new, root in enumerate(roots, start=1):
        for i in parent:
            if _find(parent, i) == root:
                out[pieces == i] = new
    return out
