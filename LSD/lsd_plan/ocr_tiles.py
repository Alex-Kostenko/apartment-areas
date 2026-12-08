"""Split a large plan into overlapping OCR tiles; each word belongs to the one tile whose core holds its centre.

Small handwritten labels (≈ 12 px at 70 px/m) become unreadable when a whole sheet is shrunk to fit
Tesseract, so recognition runs on full-resolution tiles instead.
"""
from __future__ import annotations

from typing import NamedTuple

from .types import Word


class Tile(NamedTuple):
    """Read window (x0, y0)-(x1, y1) and its core (cx0, cy0)-(cx1, cy1); cores partition the image."""

    x0: int
    y0: int
    x1: int
    y1: int
    cx0: int
    cy0: int
    cx1: int
    cy1: int


def _spans(length: int, size: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """(start, end, core start, core end) along one axis."""
    if length <= size:
        return [(0, length, 0, length)]
    step = size - overlap
    starts = list(range(0, length - size, step)) + [length - size]
    spans = []
    for index, start in enumerate(starts):
        core_start = 0 if index == 0 else (start + starts[index - 1] + size) // 2
        core_end = length if index == len(starts) - 1 else (starts[index + 1] + start + size) // 2
        spans.append((start, start + size, core_start, core_end))
    return spans


def plan_tiles(height: int, width: int, size: int, overlap: int) -> list[Tile]:
    """Tiles of at most `size` px with `overlap` px shared between neighbours."""
    if size <= overlap:
        raise ValueError("tile size must exceed the overlap")
    return [Tile(x0, y0, x1, y1, cx0, cy0, cx1, cy1)
            for y0, y1, cy0, cy1 in _spans(height, size, overlap)
            for x0, x1, cx0, cx1 in _spans(width, size, overlap)]


def owns(tile: Tile, word: Word) -> bool:
    """Whether the word (image coordinates) is reported by this tile."""
    x = (word.x0 + word.x1) / 2
    y = (word.y0 + word.y1) / 2
    return tile.cx0 <= x < tile.cx1 and tile.cy0 <= y < tile.cy1
