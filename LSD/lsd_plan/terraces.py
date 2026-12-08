"""Identify outdoor strips between a façade and a light perimeter outline."""
from __future__ import annotations

import numpy as np

from . import config as C
from .types import RoomMap, Scale


def _rays(labels: np.ndarray, ink: np.ndarray, scale: Scale, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Count scanlines with a light exterior edge or a substantial shared wall."""
    rows, cols = np.nonzero(labels)
    values = labels[rows, cols]
    gap = np.diff(cols)
    crossing = ((rows[:-1] == rows[1:]) & (values[:-1] > 0) & (values[:-1] != values[1:])
                & (gap <= scale.px(C.EXTERIOR_RECOVERY_SEAL_M)))
    rooms, neighbors = values[:-1][crossing], values[1:][crossing]
    lines, starts, widths = rows[:-1][crossing], cols[:-1][crossing], gap[crossing]
    steps = np.arange(1, scale.px(C.TERRACE_WALL_SAMPLE_M) + 1)
    columns = np.minimum(starts[:, None] + steps, labels.shape[1] - 1)
    strokes = (ink[lines[:, None], columns] != 0) & (steps < widths[:, None])
    runs = np.count_nonzero(np.diff(strokes, axis=1, prepend=False) & strokes, axis=1)
    thickness = strokes.sum(axis=1)
    light = (neighbors < 0) & (runs <= 1) & (thickness <= scale.px(C.TERRACE_EDGE_INK_M))
    solid = (neighbors > 0) & ((runs >= C.WINDOW_LINES - 1) | (thickness >= scale.px(C.STRUCTURAL_THICK_M)))
    light_rooms = _count_rays(rooms[light], lines[light], labels.shape[0], count)
    solid_rooms = _count_rays(rooms[solid], lines[solid], labels.shape[0], count)
    return light_rooms, solid_rooms


def _count_rays(rooms: np.ndarray, lines: np.ndarray, height: int, count: int) -> np.ndarray:
    distinct = np.unique(rooms.astype(np.int64) * height + lines)
    return np.bincount(distinct // height, minlength=count)


def _scanline_span(labels: np.ndarray, count: int) -> np.ndarray:
    starts = (labels > 0) & np.diff(labels, axis=1, prepend=0).astype(bool)
    rows, cols = np.nonzero(starts)
    rooms = labels[rows, cols]
    first = np.full(count, labels.shape[0])
    last = np.full(count, -1)
    np.minimum.at(first, rooms, rows)
    np.maximum.at(last, rooms, rows)
    return last - first + 1


def exclude_terraces(rooms: RoomMap, walls: np.ndarray, ink: np.ndarray, scale: Scale) -> RoomMap:
    """Mark narrow exterior-facing rooms with a stronger boundary on their inner side."""
    labels = np.where(rooms.exterior, -1, np.where(walls, 0, rooms.labels))
    if labels.max() <= 0 or not rooms.exterior.any():
        return rooms
    count = rooms.count + 1
    height, width = _scanline_span(labels, count), _scanline_span(labels.T, count)
    outdoor = np.zeros(count, dtype=bool)
    for raster, strokes, span, depth in ((labels, ink, height, width), (labels.T, ink.T, width, height)):
        light_forward, solid_forward = _rays(raster, strokes, scale, count)
        light_reverse, solid_reverse = _rays(raster[:, ::-1], strokes[:, ::-1], scale, count)
        support = np.maximum(scale.px(C.TERRACE_MIN_EDGE_M), C.TERRACE_EDGE_SHARE * span)
        outdoor |= (span >= C.TERRACE_MIN_ASPECT * depth) & (
            ((light_forward >= support) & (solid_reverse >= support))
            | ((light_reverse >= support) & (solid_forward >= support))
        )
    excluded = outdoor[rooms.labels]
    return RoomMap(np.where(excluded, 0, rooms.labels), rooms.exterior | excluded,
                   rooms.count, tuple(0 if outdoor[i] else area
                                      for i, area in enumerate(rooms.areas_px, 1)))
