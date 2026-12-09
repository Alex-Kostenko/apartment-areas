"""Room fragment merge (T26): tiny or narrow pieces join the neighbour with the longest shared border.

Policy for disconnected pieces: every 4-connected component is judged on its own. A room-sized
component keeps its id even when the same id has other components elsewhere; a fragment-sized
component is merged away. Pixels outside ``inside`` (door thresholds, walls) stay unlabelled.
"""
from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from .room_config import ROOM_MIN_M2, ROOM_MIN_WIDTH_M, ROOM_STUB_M2
from .room_necks import split_necks
from .types import Scale

__all__ = ["merge_fragments", "split_necks"]

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


class _Piece(NamedTuple):
    label: int
    area_px: int
    tile: tuple[slice, slice]   # bounding box grown by one pixel, clipped to the array
    mask: np.ndarray            # component mask inside ``tile``
    fragment: bool


def merge_fragments(rooms: np.ndarray, inside: np.ndarray, scale: Scale) -> np.ndarray:
    """Return a copy of ``rooms`` where fragments are merged into their best neighbour."""
    out = np.where(inside, rooms, 0).astype(rooms.dtype)
    # Every pass that continues removes at least one fragment, so this bound is never reached.
    for _ in range(int(np.count_nonzero(out)) + 1):
        if not _merge_pass(out, _pieces(out, scale)):
            break
    _drop_stubs(out, _pieces(out, scale), scale)
    return out


def _drop_stubs(out: np.ndarray, pieces: list[_Piece], scale: Scale) -> None:
    """Unlabel tiny fragments that no neighbour can absorb; their pixels become unassigned."""
    max_px = ROOM_STUB_M2 * scale.px_per_m ** 2
    for piece in pieces:
        if piece.fragment and piece.area_px < max_px and _best_neighbour(out, piece, None) is None:
            out[piece.tile][piece.mask] = 0


def _merge_pass(out: np.ndarray, pieces: list[_Piece]) -> bool:
    fragments = sorted((p for p in pieces if p.fragment), key=lambda p: p.area_px)
    stable = {p.label for p in pieces if not p.fragment}
    moved = False
    for piece in fragments:
        target = _best_neighbour(out, piece, stable)
        if target is not None:
            out[piece.tile][piece.mask] = target
            moved = True
    if moved:
        return True
    # Only fragments touch each other: merge the smallest one, then re-evaluate.
    for piece in fragments:
        target = _best_neighbour(out, piece, None)
        if target is not None:
            out[piece.tile][piece.mask] = target
            return True
    return False


def _best_neighbour(out: np.ndarray, piece: _Piece, stable: set[int] | None) -> int | None:
    """Neighbouring label sharing the most border pixels; ``stable`` restricts the candidates."""
    ring = (cv2.dilate(piece.mask.astype(np.uint8), _CROSS) != 0) & ~piece.mask
    labels = out[piece.tile][ring].astype(int)
    labels = labels[(labels != 0) & (labels != piece.label)]
    if stable is not None:
        labels = labels[np.isin(labels, list(stable))]
    if not labels.size:
        return None
    values, counts = np.unique(labels, return_counts=True)
    return int(values[np.argmax(counts)])


def _pieces(out: np.ndarray, scale: Scale) -> list[_Piece]:
    min_px = ROOM_MIN_M2 * scale.px_per_m ** 2
    min_width_px = ROOM_MIN_WIDTH_M * scale.px_per_m
    height, width = out.shape
    pieces: list[_Piece] = []
    for label in np.unique(out[out != 0]):
        count, comps, stats, _ = cv2.connectedComponentsWithStats((out == label).astype(np.uint8), connectivity=4)
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            tile = np.s_[max(y - 1, 0):min(y + h + 1, height), max(x - 1, 0):min(x + w + 1, width)]
            mask = comps[tile] == index
            fragment = area < min_px or _width_px(mask) < min_width_px
            pieces.append(_Piece(int(label), int(area), tile, mask, bool(fragment)))
    return pieces


def _width_px(mask: np.ndarray) -> float:
    """Twice the largest inscribed radius; the image border does not count as open space."""
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return 2.0 * float(cv2.distanceTransform(padded, cv2.DIST_L2, 3).max())
