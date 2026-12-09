"""Segment detection (LSD with HoughLinesP fallback), filters and merging of collinear segments."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from . import config as C
from .types import Scale

_EMPTY = np.zeros((0, 5), dtype=np.float32)


def seg_length(segments: np.ndarray) -> np.ndarray:
    s = np.asarray(segments, dtype=np.float64).reshape(-1, segments.shape[-1])
    return np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])


def seg_angle(segments: np.ndarray) -> np.ndarray:
    """Segment direction angle, rad, mod pi, in [0, pi)."""
    s = np.asarray(segments, dtype=np.float64).reshape(-1, segments.shape[-1])
    return np.mod(np.arctan2(s[:, 3] - s[:, 1], s[:, 2] - s[:, 0]), np.pi)


def _lsd(gray: np.ndarray) -> np.ndarray:
    det = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, 1.0)
    lines, widths, _, _ = det.detect(gray)
    if lines is None:
        return _EMPTY
    return np.hstack([lines.reshape(-1, 4), widths.reshape(-1, 1)]).astype(np.float32)


def _hough(gray: np.ndarray, min_len: int) -> np.ndarray:
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 30, minLineLength=min_len, maxLineGap=3)
    if lines is None:
        return _EMPTY
    return np.hstack([lines.reshape(-1, 4), np.ones((len(lines), 1))]).astype(np.float32)


def _raw(gray: np.ndarray, min_len: int) -> np.ndarray:
    if hasattr(cv2, "createLineSegmentDetector"):
        try:
            return _lsd(gray)
        except cv2.error:
            pass
    return _hough(gray, min_len)


def _tiles(h: int, w: int, size: int, overlap: int):
    step = max(1, size - overlap)
    for y in range(0, max(1, h - overlap), step):
        for x in range(0, max(1, w - overlap), step):
            yield x, y, min(w, x + size), min(h, y + size)


def _detect_tiled(gray: np.ndarray, min_len: int) -> np.ndarray:
    h, w = gray.shape
    if max(h, w) <= C.SEG_TILE_TRIGGER_PX:
        return _raw(gray, min_len)
    parts = []
    for x0, y0, x1, y1 in _tiles(h, w, C.SEG_TILE_PX, C.SEG_TILE_OVERLAP_PX):
        seg = _raw(np.ascontiguousarray(gray[y0:y1, x0:x1]), min_len)
        if len(seg):
            parts.append(seg + np.array([x0, y0, x0, y0, 0], dtype=np.float32))
    if not parts:
        return _EMPTY
    return merge_collinear(np.vstack(parts), 1.5, 3.0)


def reject_speckle(segments: np.ndarray, scale: Scale) -> np.ndarray:
    """Removes clusters of many short segments in a small area."""
    if len(segments) == 0:
        return segments
    length = seg_length(segments)
    short = length < scale.px_per_m * C.SPECKLE_SHORT_M
    if not short.any():
        return segments
    cell = max(1.0, scale.px_per_m * C.SPECKLE_CELL_M)
    mid = (segments[:, :2] + segments[:, 2:4]) / 2.0
    ij = np.floor(mid / cell).astype(np.int64)
    counts: dict = {}
    for a, b in ij[short]:
        counts[(a, b)] = counts.get((a, b), 0) + 1
    keep = np.ones(len(segments), dtype=bool)
    for k in np.nonzero(short)[0]:
        a, b = ij[k]
        n = sum(counts.get((a + da, b + db), 0) for da in (-1, 0, 1) for db in (-1, 0, 1))
        keep[k] = n < C.SPECKLE_MIN_COUNT
    return segments[keep]


def detect_segments(gray: np.ndarray, scale: Scale) -> np.ndarray:
    """(N,5) [x1,y1,x2,y2,width]; filtered by length and speckles."""
    g = np.ascontiguousarray(gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY))
    if g.dtype != np.uint8:
        g = g.astype(np.uint8)
    min_len = scale.px_per_m * C.SEGMENT_MIN_LEN_M
    seg = _detect_tiled(g, int(min_len))
    if len(seg) == 0:
        return _EMPTY
    seg = seg[seg_length(seg) >= min_len]
    return reject_speckle(seg, scale).astype(np.float32)


def _group_ids(segments: np.ndarray, tol: float, gap: float, ang_tol: float) -> np.ndarray:
    n = len(segments)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ang = seg_angle(segments)
    mid = (segments[:, :2] + segments[:, 2:4]) / 2.0
    p1, p2 = segments[:, :2].astype(np.float64), segments[:, 2:4].astype(np.float64)
    for i in range(n):
        d = np.abs(ang - ang[i])
        d = np.minimum(d, np.pi - d)
        cand = np.nonzero(d[i + 1:] <= ang_tol)[0] + i + 1
        if len(cand) == 0:
            continue
        c, s = np.cos(ang[i]), np.sin(ang[i])
        off = -(mid[cand, 0] - mid[i, 0]) * s + (mid[cand, 1] - mid[i, 1]) * c
        ui = np.array([p1[i, 0] * c + p1[i, 1] * s, p2[i, 0] * c + p2[i, 1] * s])
        uj1 = p1[cand, 0] * c + p1[cand, 1] * s
        uj2 = p2[cand, 0] * c + p2[cand, 1] * s
        lo, hi = np.minimum(uj1, uj2), np.maximum(uj1, uj2)
        sep = np.maximum(lo - ui.max(), ui.min() - hi)
        for j in cand[(np.abs(off) <= tol) & (sep <= gap)]:
            parent[find(int(j))] = find(i)
    return np.array([find(i) for i in range(n)])


def _merge_group(group: np.ndarray) -> np.ndarray:
    length = seg_length(group)
    total = length.sum()
    if total == 0:
        return group[np.argmax(group[:, 4])].astype(np.float32, copy=True)
    w = length / total
    ang = seg_angle(group)
    theta = 0.5 * np.arctan2((w * np.sin(2 * ang)).sum(), (w * np.cos(2 * ang)).sum())
    pts = np.vstack([group[:, :2], group[:, 2:4]]).astype(np.float64)
    mid = (group[:, :2] + group[:, 2:4]).astype(np.float64) / 2.0
    origin = (mid * w[:, None]).sum(axis=0)
    d = np.array([np.cos(theta), np.sin(theta)])
    u = (pts - origin) @ d
    a, b = origin + u.min() * d, origin + u.max() * d
    return np.array([a[0], a[1], b[0], b[1], group[:, 4].max()], dtype=np.float32)


def merge_collinear(segments: np.ndarray, tol: float, gap: Optional[float] = None,
                    angle_tol_deg: float = 1.0) -> np.ndarray:
    """Merges collinear segments: distance between the lines <= tol px, gap along them <= gap px."""
    seg = np.asarray(segments, dtype=np.float32)
    if len(seg) < 2:
        return seg.copy()
    gap_px = tol * 2 if gap is None else gap
    ids = _group_ids(seg, tol, gap_px, np.deg2rad(angle_tol_deg))
    out = [_merge_group(seg[ids == g]) if (ids == g).sum() > 1 else seg[ids == g][0]
           for g in np.unique(ids)]
    return np.array(out, dtype=np.float32).reshape(-1, 5)
