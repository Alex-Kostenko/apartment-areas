"""Bounded deskew OCR fallback for room captions of diagonal apartments (T26).

Runs only inside room measurement, only for an apartment that lacks caption-typed kitchen,
bath/wc or living rooms, and only on that apartment's own crop of the original plan. The recovered words are
used to type rooms; they never feed apartment grouping, walls or ownership.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

import cv2
import numpy as np

from . import room_config as RC
from .apartments import _room_words
from .ocr import run_ocr
from .orientation import angle_distance
from .room_types import label_type
from .types import Scale, Word

_BF_MISREAD = re.compile(r"^[^\w]*[B8]\s*[.,:]?\s*F\s*[.,:]?(?=\s*\d|\s*$)", re.IGNORECASE)
_NEEDED = ({"kitchen"}, {"bath", "wc"}, {"living"})


def normalize_floor_prefix(text: str) -> str:
    """Rotated scans read 'B.F.' as '8.F.' or 'BF,'; F.F. (window area) is left alone."""
    match = _BF_MISREAD.match(text)
    return text if match is None else "B.F." + text[match.end():]


def needs_deskew(rooms: np.ndarray, words: list[Word]) -> bool:
    """True when the captions of this apartment name no kitchen, no bath/wc or no living room."""
    found = {label_type(word.text) for tokens in _room_words(rooms, words).values() for word in tokens}
    return not all(found & kinds for kinds in _NEEDED)


def _local_axis(inside: np.ndarray) -> float | None:
    """Apartment's own minAreaRect axis (rad), folded to (-45, 45] degrees."""
    points = cv2.findNonZero(inside.astype(np.uint8))
    if points is None:
        return None
    degrees = float(cv2.minAreaRect(points)[2])
    return float(np.deg2rad(((degrees + 45.0) % 90.0) - 45.0))


def local_deskew_angle(inside: np.ndarray, angles: tuple[float, ...]) -> float | None:
    """Dominant wall angle (rad) nearest to the apartment's own orientation, if it is skewed."""
    local = _local_axis(inside)
    if local is None:
        return None
    best = min(angles, key=lambda angle: angle_distance(angle, local), default=None)
    if best is None or angle_distance(best, local) > np.deg2rad(RC.DESKEW_AXIS_AGREE_DEG):
        best = local  # projected angles missing or far from this flat: trust its own axis
    return float(best) if abs(best) >= np.deg2rad(RC.DESKEW_MIN_DEG) else None


def deskew_trials(angle: float) -> list[float]:
    """Rotation degrees to try, in order: both signs of the axis, then of its orthogonal complement.

    The complement is the same axis turned by 90 degrees toward zero, so a plan whose rects read
    near 90 degrees is also tried with its captions turned the other quarter.
    """
    degrees = float(np.rad2deg(angle))
    complement = degrees - np.copysign(90.0, degrees)
    return [degrees, -degrees, complement, -complement]


def _rotate(crop: np.ndarray, degrees: float) -> tuple[np.ndarray, np.ndarray]:
    height, width = crop.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    out_w, out_h = int(height * sin + width * cos), int(height * cos + width * sin)
    matrix[0, 2] += out_w / 2 - width / 2
    matrix[1, 2] += out_h / 2 - height / 2
    rotated = cv2.warpAffine(crop, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return rotated, matrix


def _unrotate(words: list[Word], matrix: np.ndarray) -> list[Word]:
    inverse = cv2.invertAffineTransform(matrix)
    back = []
    for word in words:
        corners = np.array([[word.x0, word.y0, 1], [word.x1, word.y0, 1],
                            [word.x0, word.y1, 1], [word.x1, word.y1, 1]], dtype=np.float64)
        xs, ys = (corners @ inverse.T).T
        back.append(replace(word, text=normalize_floor_prefix(word.text), x0=float(xs.min()),
                            x1=float(xs.max()), y0=float(ys.min()), y1=float(ys.max())))
    return back


def _overlap(a: Word, b: Word) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    smaller = min((a.x1 - a.x0) * (a.y1 - a.y0), (b.x1 - b.x0) * (b.y1 - b.y0))
    return 0.0 if w <= 0 or h <= 0 or smaller <= 0 else w * h / smaller


def _displaced(word: Word, kind: str | None, other: Word) -> bool:
    """True when ``word`` may replace the overlapping ``other``; typed words outrank noise."""
    other_kind = label_type(other.text)
    if kind is not None:
        return other_kind is None or (other_kind == kind and other.conf < word.conf)
    return other_kind is None and other.conf < word.conf


def merge_words(existing: list[Word], extra: list[Word]) -> list[Word]:
    """Union by space, type-aware: a known caption beats noise at the same site whatever its
    confidence, an already typed word is only replaced by a more confident word of its own type."""
    merged = list(existing)
    for word in extra:
        if word.conf < RC.DESKEW_MIN_CONF:
            continue
        kind = label_type(word.text)
        clash = [i for i, other in enumerate(merged) if _overlap(word, other) >= RC.DESKEW_OVERLAP]
        if all(_displaced(word, kind, merged[i]) for i in clash):
            merged = [other for i, other in enumerate(merged) if i not in clash]
            merged.append(word)
    return merged


def _score(rooms: np.ndarray, words: list[Word]) -> tuple[int, int, float]:
    """Confidently captioned rooms, their typed words, summed confidence of those words."""
    per_room = {room: [w for w in tokens if w.conf >= RC.DESKEW_MIN_CONF and label_type(w.text)]
                for room, tokens in _room_words(rooms, words).items()}
    captions = [w for tokens in per_room.values() for w in tokens]
    return (sum(1 for tokens in per_room.values() if tokens), len(captions),
            float(sum(w.conf for w in captions)))


def augment_words(rgb: np.ndarray | None, tile: tuple[slice, slice], inside: np.ndarray,
                  rooms: np.ndarray, words: list[Word], angles: tuple[float, ...], scale: Scale,
                  ocr: Callable[..., list[Word]] = run_ocr) -> list[Word]:
    """``words`` in tile coordinates plus deskewed OCR words, or ``words`` unchanged.

    Each rotation is merged against the original words alone (numbers of competing rotations are
    never unioned). The first trial that names every needed type wins; otherwise the trial with the
    best score stays, and types still missing fall back to fixtures downstream.
    """
    if rgb is None or not needs_deskew(rooms, words):
        return words
    angle = local_deskew_angle(inside, angles)
    if angle is None:
        return words
    keep = cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8),
                      iterations=max(1, int(RC.DESKEW_MASK_MARGIN_M * scale.px_per_m))) != 0
    crop = np.where(keep[..., None], rgb[tile], 255).astype(np.uint8)
    best, best_score = words, _score(rooms, words)
    for degrees in deskew_trials(angle):  # image y points down: keep the reading orientation
        rotated, matrix = _rotate(crop, degrees)
        merged = merge_words(words, _unrotate(ocr(rotated, scale=scale), matrix))
        if not needs_deskew(rooms, merged):
            return merged
        score = _score(rooms, merged)
        if score > best_score:
            best, best_score = merged, score
    return best
