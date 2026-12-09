"""Detect stair flights from regularly spaced, aligned tread segments."""
from __future__ import annotations

from typing import Iterable, Optional

import cv2
import numpy as np

from . import config as C
from .segments import seg_angle, seg_length
from .stair_exits import stair_exit_passages
from .stair_partners import padded_box, partner_flights
from .stair_sides import clip_side_allowance
from .types import Scale


def _tread_rows(lines: np.ndarray, along: float, across: float) -> np.ndarray:
    """Combine the edges and fragments of each tread in local metre coordinates."""
    mids = (lines[:, 0] + lines[:, 1]) / 2
    reach = C.STAIR_TREAD_COUNT_MAX * C.STAIR_TREAD_PITCH_MAX_M
    local = lines[(abs(mids - along) <= C.STAIR_TREAD_ALIGNMENT_M)
                  & (abs(lines[:, 2] - across) <= reach)]
    local = local[np.argsort(local[:, 2])]
    rows = []
    start = 0
    while start < len(local):
        end = np.searchsorted(local[:, 2], local[start, 2] + C.STAIR_TREAD_POSITION_TOL_M,
                              side="right")
        row = local[start:end]
        rows.append((row[:, 0].min(), row[:, 1].max(), np.median(row[:, 2])))
        start = end
    return np.asarray(rows).reshape(-1, 3)


def _comb(rows: np.ndarray, across: float) -> np.ndarray:
    """Fit a tread lattice, allowing one missing tread between observed treads."""
    tol = C.STAIR_TREAD_POSITION_TOL_M
    anchor = np.argmin(abs(rows[:, 2] - across))
    offsets = rows[:, 2] - rows[anchor, 2]
    best = np.empty((0, 3))
    for pitch in np.arange(C.STAIR_TREAD_PITCH_MIN_M, C.STAIR_TREAD_PITCH_MAX_M + 1e-9,
                           C.STAIR_TREAD_PITCH_STEP_M):
        slots = np.rint(offsets / pitch).astype(int)
        error = abs(offsets - slots * pitch)
        candidates = np.flatnonzero(error <= tol)
        candidates = candidates[np.argsort(error[candidates])]
        _, first = np.unique(slots[candidates], return_index=True)
        picked = np.sort(candidates[first])
        steps = np.diff(slots[picked])
        gaps = np.diff(rows[picked, 2])
        splits = np.flatnonzero((steps > 2) | (abs(gaps - steps * pitch) > C.STAIR_TREAD_GAP_TOL_M)) + 1
        for group in np.split(picked, splits):
            if anchor not in group or len(group) <= len(best):
                continue
            span = slots[group[-1]] - slots[group[0]] + 1
            if not C.STAIR_PAIRED_TREAD_COUNT_MIN <= len(group) <= C.STAIR_TREAD_COUNT_MAX or span - len(group) > 1:
                continue
            best = rows[group]
    return best


def _box(low: np.ndarray, high: np.ndarray, axes: np.ndarray) -> np.ndarray:
    x0, y0 = low
    x1, y1 = high
    return (np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ axes).astype(np.float32)


def _same_flight(core: np.ndarray, other: np.ndarray, min_area: float) -> bool:
    if cv2.pointPolygonTest(other, tuple(map(float, core.mean(axis=0))), False) >= 0:
        return True
    overlap, _ = cv2.intersectConvexConvex(core, other)
    return overlap > C.STAIR_RUN_DUPLICATE_SHARE * min_area


def _paired_flight(core: np.ndarray, other: np.ndarray) -> bool:
    """A fragmented comb can corroborate a parallel flight alongside it."""
    across_treads = core[1] - core[0]
    other_tread = other[1] - other[0]
    direction = across_treads / np.linalg.norm(across_treads)
    normal = np.array([-direction[1], direction[0]])
    delta = core.mean(axis=0) - other.mean(axis=0)
    parallel = abs(other_tread @ normal) <= np.linalg.norm(other_tread) * np.sin(
        np.deg2rad(C.PARALLEL_TOL_DEG))
    return (parallel and abs(delta @ normal) <= C.STAIR_PAIRED_RUN_END_TOL_M
            and C.STAIR_PAIRED_RUN_MIN_OFFSET_M <= abs(delta @ direction)
            <= C.STAIR_PAIRED_RUN_MAX_OFFSET_M)


def _flight_boxes(segments: np.ndarray, scale: Scale, angles: Iterable[float]):
    headings = seg_angle(segments)
    tol = np.deg2rad(C.PARALLEL_TOL_DEG)
    directions = [a + turn for a in angles for turn in (0, np.pi / 2)]
    directions.extend(np.unique(np.round(headings / (tol / 2))) * (tol / 2))
    endpoints = segments[:, :4].reshape(-1, 2, 2) / scale.px_per_m
    for angle in directions:
        parallel = abs((headings - angle + np.pi / 2) % np.pi - np.pi / 2) <= tol
        if np.count_nonzero(parallel) < C.STAIR_PAIRED_TREAD_COUNT_MIN:
            continue
        c, s = np.cos(angle), np.sin(angle)
        axes = np.array([[c, s], [-s, c]])
        projected = endpoints[parallel] @ axes.T
        u, v = projected[:, :, 0], projected[:, :, 1]
        lines = np.column_stack((u.min(axis=1), u.max(axis=1), v.mean(axis=1)))
        for left, right, across in lines:
            rows = _tread_rows(lines, (left + right) / 2, across)
            if len(rows) < C.STAIR_PAIRED_TREAD_COUNT_MIN:
                continue
            comb = _comb(rows, across)
            if len(comb) == 0:
                continue
            low = np.array([comb[:, 0].min(), comb[0, 2]])
            high = np.array([comb[:, 1].max(), comb[-1, 2]])
            if C.STAIR_TREAD_WIDTH_MIN_M <= high[0] - low[0] <= C.STAIR_TREAD_WIDTH_MAX_M:
                pad = np.array([C.STAIR_RUN_SIDE_PAD_M, C.STAIR_LANDING_PAD_M])
                yield len(comb), _box(low, high, axes), _box(low - pad, high + pad, axes)


def _straddles_wall(core: np.ndarray, walls: np.ndarray, scale: Scale) -> bool:
    """True when a wall runs along the flight through the middle of its treads.

    Kitchen counters next to a staircase repeat the tread rhythm; a comb fitted across
    both has the separating wall running through it, which a real flight never has.
    """
    corners = core * scale.px_per_m
    tread, run = corners[1] - corners[0], corners[3] - corners[0]
    width, length = np.linalg.norm(tread), np.linalg.norm(run)
    margin = min(0.5, C.STAIR_CORE_WALL_MARGIN_M * scale.px_per_m / max(width, 1.0))
    s = np.linspace(margin, 1 - margin, max(2, int(width)))
    t = np.linspace(0, 1, max(2, int(length)))
    points = corners[0] + s[:, None, None] * tread + t[None, :, None] * run
    xs = np.clip(np.rint(points[..., 0]).astype(int), 0, walls.shape[1] - 1)
    ys = np.clip(np.rint(points[..., 1]).astype(int), 0, walls.shape[0] - 1)
    covered = (walls[ys, xs] != 0).mean(axis=1)
    return bool(covered.max(initial=0) >= C.STAIR_CORE_WALL_SHARE)


def _confine(mask: np.ndarray, cores: np.ndarray, walls: np.ndarray, scale: Scale,
             flights: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Keep the landing allowance only where free space reaches a flight without crossing a wall.

    Thin lines (treads, landing edges) are not barriers; hatched walls are solidified first.
    """
    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (scale.px(C.STAIR_BARRIER_CLOSE_M),) * 2)
    thick = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (scale.px(C.STRUCTURAL_THICK_M),) * 2)
    barrier = cv2.morphologyEx(cv2.morphologyEx((walls != 0).astype(np.uint8), cv2.MORPH_CLOSE, close),
                               cv2.MORPH_OPEN, thick)
    free = (mask != 0) & (barrier == 0)
    count, components = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    size = 2 * scale.px(C.STAIR_CORE_TOUCH_M) + 1
    near = cv2.dilate(cores, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    keep = np.zeros(count, dtype=bool)
    keep[np.unique(components[(near != 0) & free])] = True
    keep[0] = False
    confined = keep[components]
    side_spill = confined & ~clip_side_allowance(barrier, flights, scale) & (walls == 0) & (cores == 0)
    return confined.astype(np.uint8), side_spill


def detect_stairs(segments: np.ndarray, scale: Scale, angles: Iterable[float],
                  *, shape: Optional[tuple[int, int]] = None,
                  walls: Optional[np.ndarray] = None,
                  ink: Optional[np.ndarray] = None) -> tuple[np.ndarray, int]:
    """Return a 0/1 mask and the number of distinct flights. Angles are in radians.

    Pass the raster shape when available. Otherwise use the segment bounds with
    enough room for the enlarged boxes, keeping the origin at (0, 0). With a wall
    mask, combs crossed lengthwise by a wall (counters beside the flight) are rejected
    and the landing allowance stops at walls instead of spilling into rooms beyond. With an ink
    mask, a run whose treads repeat beside a found flight joins it (the other half of the stair).
    """
    stairs, spill, count = stair_masks(segments, scale, angles, shape=shape, walls=walls, ink=ink)
    return stairs & ~spill, count


def stair_masks(segments: np.ndarray, scale: Scale, angles: Iterable[float],
                *, shape: Optional[tuple[int, int]] = None,
                walls: Optional[np.ndarray] = None,
                ink: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Return the stair barrier and separately tag wall-side spill for paint cleanup."""
    lengths = seg_length(segments) / scale.px_per_m if len(segments) else np.empty(0)
    treads = segments[(lengths >= C.STAIR_TREAD_FRAGMENT_MIN_M)
                      & (lengths <= C.STAIR_TREAD_WIDTH_MAX_M)]
    flights = sorted(_flight_boxes(treads, scale, angles), key=lambda flight: -flight[0])
    if walls is not None:
        flights = [flight for flight in flights if not _straddles_wall(flight[1], walls, scale)]
    strong = [core for count, core, _ in flights if count >= C.STAIR_TREAD_COUNT_MIN]
    if shape is None:
        points = [segments[:, :4].reshape(-1, 2)]
        points.extend(box * scale.px_per_m for _, _, box in flights)
        xmax, ymax = np.concatenate(points).max(axis=0, initial=-1)
        shape = int(np.ceil(ymax)) + 1, int(np.ceil(xmax)) + 1
    mask = np.zeros(shape, dtype=np.uint8)
    core_mask = np.zeros(shape, dtype=np.uint8)
    cores = []
    accepted = []
    for count, core, box in flights:
        if count < C.STAIR_TREAD_COUNT_MIN and not any(_paired_flight(core, other) for other in strong):
            continue
        _add_flight(core, box, cores, accepted, mask, core_mask, scale)
    if ink is not None:
        def clear(core: np.ndarray) -> bool:
            return walls is None or not _straddles_wall(core, walls, scale)
        for core in partner_flights([core for core, _ in cores], ink, scale, clear):
            _add_flight(core, padded_box(core), cores, accepted, mask, core_mask, scale)
    if walls is not None and cores:
        mask, spill = _confine(mask, core_mask, walls, scale, accepted)
        if ink is not None:
            exits = stair_exit_passages(ink, mask & ~spill, accepted, scale)
            mask |= exits
            spill &= ~exits
    else:
        spill = np.zeros(shape, dtype=bool)
    return mask, spill, len(cores)


def _add_flight(core: np.ndarray, box: np.ndarray, cores: list, accepted: list,
                mask: np.ndarray, core_mask: np.ndarray, scale: Scale) -> None:
    """Paint a new flight and its allowance into the masks being built; skip repeats."""
    area = cv2.contourArea(core)
    if any(_same_flight(core, other, min(area, other_area)) for other, other_area in cores):
        return
    cores.append((core, area))
    accepted.append((core, box))
    cv2.fillConvexPoly(mask, np.rint(box * scale.px_per_m).astype(np.int32), 1)
    cv2.fillConvexPoly(core_mask, np.rint(core * scale.px_per_m).astype(np.int32), 1)


def exclude_stair_rooms(labels: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    """Clear stair pixels and any room with a majority of its area on stairs."""
    if mask is None or not mask.any():
        return labels
    covered = mask != 0
    sizes = np.bincount(labels.ravel())
    overlap = np.bincount(labels[covered], minlength=len(sizes))
    common = overlap > C.STAIR_COMMON_SHARE * sizes
    return np.where(covered | common[labels], 0, labels)
