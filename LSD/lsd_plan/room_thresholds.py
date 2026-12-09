"""Confirmed internal door passages: the only thresholds excluded from counted room pixels."""
from __future__ import annotations

import numpy as np

from .adjacency import internal_passage_mask


def confirmed_passages(rooms, openings, walls, stairs, scale, apartments, suppressed, verified_faces):
    """Return ``(inferred, verified)`` bool masks.

    ``inferred`` are jamb-supported bridges between two rooms of one flat, minus the faces known to
    be false bridges. ``verified`` are the hand-checked passage faces of the residential sheet.
    Raw openings are never used.
    """
    inferred = internal_passage_mask(rooms, openings, walls, stairs, scale, apartments)
    for face in suppressed:
        inferred[face] = False
    verified = np.zeros(inferred.shape, dtype=bool)
    for face in verified_faces:
        verified[face] = True
    return inferred, verified
