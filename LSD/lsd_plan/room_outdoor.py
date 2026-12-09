"""Weight of an outdoor room (balcony, loggia, terrace) in the flat total (T26, WoFlV § 4 Nr. 4).

The reduced weight needs independent evidence that this flat alone uses the room: its footprint
touches exactly one other room of the flat (a single connection), no other flat's floor lies next
to it, and no caption names a shared landing or stairs. Anything ambiguous weighs zero.
"""
from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from . import room_config as RC
from .ocr import is_common, is_shared_landing
from .types import Scale, Word


def is_exclusive_outdoor(rooms: np.ndarray, room: int, touching: int, foreign: np.ndarray | None,
                         tokens: Iterable[Word], scale: Scale) -> bool:
    """True only with independent evidence of single-flat use."""
    if touching != 1 or foreign is None:
        return False
    if any(is_shared_landing(word) or is_common(word) for word in tokens):
        return False
    reach = scale.px(RC.OUTDOOR_NEIGHBOUR_GAP_M)
    footprint = (rooms == room).astype(np.uint8)
    zone = cv2.dilate(footprint, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2))
    return not bool(np.any(foreign & (zone != 0)))


def outdoor_weight(exclusive: bool) -> float:
    return RC.OUTDOOR_AREA_WEIGHT if exclusive else 0.0
