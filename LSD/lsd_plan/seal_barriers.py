"""Return recovery seals that ended up inside one room to that room.

A leaky room is recovered from the exterior after a long directional closing
seals its openings. The closing also fills concave corners of the room that are
shorter than the seal span along a wall direction (the floor between a wall
corner and a window jamb, for example), and those seal pixels used to stay
exterior: the floor was never painted and the fill was trimmed away from it.

A seal piece bordered by one room and by no remaining exterior is not outside.
Its paper reachable from the room floor without crossing a line is floor of that
room. Cells boxed in by lines (a thin wall cavity, window frame cells) are left
unassigned, like the barriers of the first sealing pass.
"""
from __future__ import annotations

import cv2
import numpy as np

from .types import Scale
from .window_config import SEAL_LINE_GAP_M

_SHIFTS = ((np.s_[1:], np.s_[:-1]), (np.s_[:-1], np.s_[1:]))


def release_enclosed_seals(labels: np.ndarray, exterior: np.ndarray, seals: np.ndarray,
                           ink: np.ndarray | None, scale: Scale) -> tuple[np.ndarray, np.ndarray]:
    """New ``labels`` and ``exterior`` with enclosed seal pieces taken out of the exterior.

    ``seals`` marks exterior free space covered by the recovery seal. Without
    ``ink`` the pieces only leave the exterior.
    """
    owners = _enclosing_rooms(labels, exterior, seals)
    if not owners.any():
        return labels, exterior
    outside = exterior & (owners == 0)
    if ink is None:
        return labels, outside
    floor = _reachable_floor(labels, owners, ink, scale)
    return np.where(floor, owners, labels), outside


def _enclosing_rooms(labels: np.ndarray, exterior: np.ndarray, seals: np.ndarray) -> np.ndarray:
    """Per pixel, the single room enclosing its seal piece, or 0."""
    count, pieces = cv2.connectedComponents(seals.astype(np.uint8), connectivity=4)
    if count <= 1:
        return np.zeros(labels.shape, dtype=labels.dtype)
    outside = exterior & ~seals
    lowest = np.full(count, np.iinfo(labels.dtype).max, dtype=np.int64)
    highest = np.zeros(count, dtype=np.int64)
    leaks = _border_pieces(pieces, count)
    for piece, neighbor_label, neighbor_outside in _neighbor_pairs(pieces, labels, outside):
        rooms = (piece > 0) & (neighbor_label > 0)
        np.minimum.at(lowest, piece[rooms], neighbor_label[rooms])
        np.maximum.at(highest, piece[rooms], neighbor_label[rooms])
        leaks[np.unique(piece[(piece > 0) & neighbor_outside])] = True
    owner = np.where((lowest == highest) & ~leaks, highest, 0).astype(labels.dtype)
    owner[0] = 0
    return owner[pieces]


def _reachable_floor(labels: np.ndarray, owners: np.ndarray, ink: np.ndarray, scale: Scale) -> np.ndarray:
    """Seal pixels joined to their own room's floor by paper, small line gaps closed."""
    size = 2 * scale.px(SEAL_LINE_GAP_M) + 1
    lines = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    candidates = owners > 0
    paper = (lines == 0) & (candidates | (labels > 0))
    count, cells = cv2.connectedComponents(paper.astype(np.uint8), connectivity=4)
    room_of_cell = np.zeros(count, dtype=np.int64)
    floor = paper & ~candidates
    room_of_cell[cells[floor]] = labels[floor]
    return paper & candidates & (room_of_cell[cells] == owners)


def _border_pieces(pieces: np.ndarray, count: int) -> np.ndarray:
    touches = np.zeros(count, dtype=bool)
    for edge in (pieces[0, :], pieces[-1, :], pieces[:, 0], pieces[:, -1]):
        touches[edge] = True
    return touches


def _neighbor_pairs(pieces: np.ndarray, labels: np.ndarray, outside: np.ndarray):
    """Yield aligned (piece, neighbour label, neighbour is exterior) views for 4-neighbours."""
    for here, there in _SHIFTS:
        yield pieces[here], labels[there], outside[there]
        yield pieces[there], labels[here], outside[here]
        yield pieces[:, here], labels[:, there], outside[:, there]
        yield pieces[:, there], labels[:, here], outside[:, here]
