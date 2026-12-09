"""Identify outdoor strips between a façade and a light perimeter outline."""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import config as C
from .types import RoomMap, Scale


def _rays(labels: np.ndarray, ink: np.ndarray, scale: Scale, count: int, *, oblique: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Count scanlines with a light exterior edge or a substantial shared wall."""
    rows, cols = np.nonzero(labels)
    values = labels[rows, cols]
    gap = np.diff(cols)
    sample = scale.px(0.70 if oblique else C.TERRACE_WALL_SAMPLE_M)
    crossing = ((rows[:-1] == rows[1:]) & (values[:-1] > 0) & (values[:-1] != values[1:])
                & (gap <= (sample if oblique else scale.px(C.EXTERIOR_RECOVERY_SEAL_M))))
    rooms, neighbors = values[:-1][crossing], values[1:][crossing]
    lines, starts, widths = rows[:-1][crossing], cols[:-1][crossing], gap[crossing]
    steps = np.arange(1, sample + 1)
    columns = np.minimum(starts[:, None] + steps, labels.shape[1] - 1)
    strokes = (ink[lines[:, None], columns] != 0) & (steps < widths[:, None])
    runs = np.count_nonzero(np.diff(strokes, axis=1, prepend=False) & strokes, axis=1)
    thickness = strokes.sum(axis=1)
    light = (neighbors < 0) & (runs <= 1) & (thickness <= scale.px(C.TERRACE_EDGE_INK_M))
    solid = (neighbors > 0) & ((runs >= C.WINDOW_LINES - 1) | (thickness >= scale.px(C.STRUCTURAL_THICK_M)))
    if oblique:
        # A thin double railing can have several strokes. The house wall on the
        # opposite side spans a wider gap and has substantial ink in that gap.
        light = (neighbors < 0) & (widths <= scale.px(0.33)) & (thickness <= scale.px(0.13)) & (runs <= 3)
        solid = (neighbors > 0) & (widths >= scale.px(0.30)) & (thickness >= scale.px(0.07)) & (runs >= 2)
        light |= _railing_cavity(rows, cols, values, ink, scale, np.flatnonzero(crossing), steps) \
            & (rooms == 1) & (neighbors > 0)
    light_rooms = _count_rays(rooms[light], lines[light], labels.shape[0], count)
    solid_rooms = _count_rays(rooms[solid], lines[solid], labels.shape[0], count)
    return light_rooms, solid_rooms


def _railing_cavity(rows: np.ndarray, cols: np.ndarray, values: np.ndarray, ink: np.ndarray,
                    scale: Scale, start: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Rays whose candidate room reaches exterior through one thin foreign strip.

    A narrow room squeezed into a railing cavity splits the railing from the
    balcony. The strip is accepted only when exterior follows within a short
    span, the candidate does not reappear, and ink stays railing-like.
    """
    exterior = np.flatnonzero(values < 0)
    own = np.flatnonzero(values == 1)
    if not len(exterior) or not len(own) or not len(start):
        return np.zeros(len(start), dtype=bool)
    first = np.searchsorted(exterior, start, side="right")
    end = exterior[np.minimum(first, len(exterior) - 1)]
    after = np.searchsorted(own, start, side="right")
    next_own = np.where(after < len(own), own[np.minimum(after, len(own) - 1)], len(values))
    span = cols[end] - cols[start]
    valid = ((first < len(exterior)) & (rows[end] == rows[start]) & (end > start)
             & (span <= scale.px(0.40)) & (end - start - 1 <= scale.px(0.22)) & (next_own > end))
    columns = np.minimum(cols[start][:, None] + steps, ink.shape[1] - 1)
    strokes = (ink[rows[start][:, None], columns] != 0) & (steps < span[:, None])
    runs = np.count_nonzero(np.diff(strokes, axis=1, prepend=False) & strokes, axis=1)
    return valid & (strokes.sum(axis=1) <= scale.px(0.20)) & (runs <= 5)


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


def exclude_terraces(rooms: RoomMap, walls: np.ndarray, ink: np.ndarray, scale: Scale,
                     angles: tuple[float, ...] = ()) -> RoomMap:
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
    _exclude_oblique(labels, ink, scale, angles, outdoor)
    excluded = outdoor[rooms.labels]
    return RoomMap(np.where(excluded, 0, rooms.labels), rooms.exterior | excluded,
                   rooms.count, tuple(0 if outdoor[i] else area
                                      for i, area in enumerate(rooms.areas_px, 1)))



def _exclude_oblique(labels: np.ndarray, ink: np.ndarray, scale: Scale,
                     angles: tuple[float, ...], outdoor: np.ndarray) -> None:
    axes = tuple(math.remainder(angle, math.pi / 2) for angle in angles
                 if abs(math.remainder(angle, math.pi / 2)) > math.radians(5))
    if not axes:
        return
    rows, cols = np.nonzero(labels > 0)
    ids = labels[rows, cols]
    counts = np.bincount(ids, minlength=len(outdoor)) / scale.px_per_m ** 2
    candidates = np.flatnonzero((counts >= 1.5) & (counts <= 14) & ~outdoor)
    padding = scale.px(0.72)
    for room in candidates:
        selected = ids == room
        yy, xx = rows[selected], cols[selected]
        y0, x0 = max(0, yy.min() - padding), max(0, xx.min() - padding)
        y1, x1 = yy.max() + padding + 1, xx.max() + padding + 1
        tile, strokes = labels[y0:y1, x0:x1], ink[y0:y1, x0:x1]
        if not (tile < 0).any():
            continue
        # Collapse all other rooms to a single interior label.
        tile = np.where(tile == room, 1, np.where(tile > 0, 2, tile)).astype(np.float32)
        h, w = tile.shape
        size = math.ceil(math.hypot(w, h))
        for angle in axes:
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), math.degrees(angle), 1)
            matrix[:, 2] += [(size - w) / 2, (size - h) / 2]
            raster = cv2.warpAffine(tile, matrix, (size, size), flags=cv2.INTER_NEAREST).astype(np.int32)
            turned = cv2.warpAffine(strokes, matrix, (size, size), flags=cv2.INTER_NEAREST)
            _, _, width, height = cv2.boundingRect((raster == 1).astype(np.uint8))
            if width >= height:
                raster, turned, width, height = raster.T, turned.T, height, width
            if height < 1.8 * width or width > scale.px(1.7):
                continue
            # Measure rays from this particular room; other rooms still count as endpoints.
            forward, forward_solid = _rays(raster, turned, scale, 3, oblique=True)
            reverse, reverse_solid = _rays(raster[:, ::-1], turned[:, ::-1], scale, 3, oblique=True)
            support = max(scale.px(C.TERRACE_MIN_EDGE_M), height * 0.45)
            if min(forward[1], reverse_solid[1]) >= support or min(reverse[1], forward_solid[1]) >= support:
                outdoor[room] = True
                break
