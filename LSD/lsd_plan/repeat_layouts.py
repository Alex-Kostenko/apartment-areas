"""Repeated apartment layouts from final ownership silhouettes plus interior wall evidence.

Same-scale full silhouettes are compared by translation only (small search) under the eight
D4 orientations. No rescaling apart from one fixed common downsampling. Shape repair
(``_suppress_spurs``) acts on a comparison mask only; ``owner`` is never modified.

Silhouettes cannot prove that interiors match: squares with different partitioning share a
footprint. With ``walls`` given, a pair is accepted only when persistent interior wall tracks
agree in both directions under the same rigid transform, which then also permits a small
contour mismatch. Without ``walls`` the strict geometry-only candidate test is used.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .repeat_config import (CELL_M, DIM_TOL_M, MAJOR_PIECE_FRAC, MAX_EVIDENCE_MISMATCH, MIN_AREA_M2,
                            MIN_IOU, SEARCH_M, SPUR_WIDTH_M, WALL_DIM_TOL_FRAC, WALL_GAP_M)
from .repeat_interior import interior_tracks, to_cells, tracks_agree
from .types import Scale


@dataclass(frozen=True)
class Footprint:
    sil: np.ndarray                    # bool cells, bbox-cropped
    tracks: np.ndarray | None = None   # bool cells on the same grid, None without wall input


def _cells(scale: Scale, metres: float) -> int:
    return max(1, int(round(metres / CELL_M)))


def _kernel(scale: Scale, metres: float, odd: bool = False) -> np.ndarray:
    side = max(1, int(round(metres * scale.px_per_m)))
    side = side | 1 if odd else side
    return np.ones((side, side), np.uint8)


def _suppress_spurs(mask: np.ndarray, scale: Scale, blocked: np.ndarray | None = None) -> np.ndarray:
    """Comparison shape: close wall-width gaps, drop detached slivers, then narrow spurs.

    Pieces of one apartment split by walls stay joined (closing, never into ``blocked``
    pixels owned by others). Every piece with a major share of the largest one is kept.
    """
    solid = mask.astype(np.uint8)
    opened = cv2.morphologyEx(solid, cv2.MORPH_OPEN, _kernel(scale, SPUR_WIDTH_M))
    closed = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, _kernel(scale, WALL_GAP_M, odd=True))
    closed = closed.astype(bool)
    if blocked is not None:
        closed &= ~blocked
    closed |= mask
    count, labels = cv2.connectedComponents(closed.astype(np.uint8), connectivity=4)
    core = np.bincount(labels[opened != 0], minlength=count)
    core[0] = 0
    if core.max(initial=0) == 0:
        return np.zeros_like(mask, dtype=bool)
    keep = core >= MAJOR_PIECE_FRAC * core.max()
    joined = (keep[labels] & closed).astype(np.uint8)
    return cv2.morphologyEx(joined, cv2.MORPH_OPEN, _kernel(scale, SPUR_WIDTH_M)).astype(bool)


def _downsample(crop: np.ndarray, scale: Scale) -> np.ndarray:
    factor = CELL_M * scale.px_per_m
    size = (max(1, int(round(crop.shape[1] / factor))), max(1, int(round(crop.shape[0] / factor))))
    return cv2.resize(crop.astype(np.float32), size, interpolation=cv2.INTER_AREA)


def _owner_boxes(owner: np.ndarray) -> dict[int, tuple[int, int, int, int]]:
    """Bounding box (top, bottom, left, right; exclusive ends) per apartment label, one pass."""
    ys, xs = np.nonzero(owner >= 0)
    labels = owner[ys, xs]
    boxes: dict[int, tuple[int, int, int, int]] = {}
    for label in np.unique(labels):
        sel = labels == label
        boxes[int(label)] = (int(ys[sel].min()), int(ys[sel].max()) + 1,
                             int(xs[sel].min()), int(xs[sel].max()) + 1)
    return boxes


def _footprint(label: int, owner: np.ndarray, scale: Scale, walls: np.ndarray | None,
               box: tuple[int, int, int, int] | None = None) -> Footprint | None:
    """Cleaned, bbox-cropped, fixed-cell downsampled silhouette (and interior tracks).

    Morphology runs on the owner's bbox plus kernel context only; closing never reaches
    farther than its kernel from the mask, so the result equals the full-frame one.
    """
    if box is None:
        box = _owner_boxes(owner).get(label)
        if box is None:
            return None
    margin = max(_kernel(scale, WALL_GAP_M, odd=True).shape[0], _kernel(scale, SPUR_WIDTH_M).shape[0]) + 1
    top, left = max(0, box[0] - margin), max(0, box[2] - margin)
    bottom, right = min(owner.shape[0], box[1] + margin), min(owner.shape[1], box[3] + margin)
    local = owner[top:bottom, left:right]
    mask = local == label
    clean = _suppress_spurs(mask, scale, (local >= 0) & ~mask)
    rows, cols = np.where(clean)
    if rows.size == 0:
        return None
    window = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    sil = _downsample(clean[window], scale) >= 0.5
    if walls is None:
        return Footprint(sil)
    tracks = interior_tracks(walls[top:bottom, left:right][window], clean[window], scale)
    return Footprint(sil, to_cells(tracks, scale))


def _orient(cells: np.ndarray, index: int) -> np.ndarray:
    base = np.fliplr(cells) if index >= 4 else cells
    return np.rot90(base, index % 4)


def _best_shift(a: np.ndarray, b: np.ndarray, search: int) -> tuple[float, int, int, int]:
    """Best (IoU, intersection, dy, dx) of ``b`` against ``a`` over shifts within ``search``."""
    height, width = max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1])
    fixed = np.zeros((height + 2 * search, width + 2 * search), dtype=bool)
    fixed[search: search + a.shape[0], search: search + a.shape[1]] = a
    best, union_base = (0.0, 0, 0, 0), int(a.sum()) + int(b.sum())
    for dy in range(2 * search + 1):
        for dx in range(2 * search + 1):
            moved = np.zeros_like(fixed)
            moved[dy: dy + b.shape[0], dx: dx + b.shape[1]] = b
            inter = int(np.count_nonzero(fixed & moved))
            iou = inter / max(1, union_base - inter)
            if iou > best[0]:
                best = (iou, inter, dy, dx)
    return best


def contour_mismatch(inter: int, a: np.ndarray, b: np.ndarray) -> float:
    """Unmatched share of the larger silhouette at an aligned overlap of ``inter`` cells."""
    return 1.0 - inter / max(1, int(a.sum()), int(b.sum()))


def _near_dims(a: np.ndarray, b: np.ndarray, scale: Scale, with_walls: bool) -> bool:
    """Bbox gate: strict absolute tolerance for geometry only, broad relative one with walls."""
    if not with_walls:
        tol = _cells(scale, DIM_TOL_M)
        return all(abs(x - y) <= tol for x, y in zip(a.shape, b.shape))
    extents = all(abs(x - y) <= WALL_DIM_TOL_FRAC * min(x, y) for x, y in zip(a.shape, b.shape))
    sa, sb = int(a.sum()), int(b.sum())
    return extents and abs(sa - sb) <= WALL_DIM_TOL_FRAC * max(1, min(sa, sb))


def _match(a: Footprint, b: Footprint, scale: Scale) -> bool:
    search = _cells(scale, SEARCH_M)
    with_walls = a.tracks is not None and b.tracks is not None
    for index in range(8):
        cand = _orient(b.sil, index)
        if not _near_dims(a.sil, cand, scale, with_walls):
            continue
        iou, inter, dy, dx = _best_shift(a.sil, cand, search)
        if not with_walls:
            if iou >= MIN_IOU:
                return True
        elif (contour_mismatch(inter, a.sil, cand) <= MAX_EVIDENCE_MISMATCH
              and tracks_agree(a.tracks, _orient(b.tracks, index), dy, dx, search, iou)):
            return True
    return False


def _footprints(owner: np.ndarray, scale: Scale, walls: np.ndarray | None) -> dict[int, Footprint]:
    min_cells = MIN_AREA_M2 / (CELL_M * CELL_M)
    found = {}
    for label, box in _owner_boxes(owner).items():
        fp = _footprint(label, owner, scale, walls, box)
        if fp is not None and fp.sil.sum() >= min_cells:
            found[label] = fp
    return found


def repeat_layouts(owner: np.ndarray, scale: Scale, walls: np.ndarray | None = None) -> list[list[int]]:
    """Complete-link groups of apartment indexes with matching silhouettes.

    ``walls``: physical wall mask aligned with ``owner`` (same shape). When given, interior
    wall evidence is required for every pair; when omitted only geometry is compared.
    """
    if walls is not None and walls.shape != owner.shape:
        raise ValueError(f"walls {walls.shape} must align with owner {owner.shape}")
    prints = _footprints(owner, scale, walls)
    groups: list[list[int]] = []
    for label in sorted(prints):
        for group in groups:
            if all(_match(prints[m], prints[label], scale) for m in group):
                group.append(label)
                break
        else:
            groups.append([label])
    return [g for g in groups if len(g) > 1]
