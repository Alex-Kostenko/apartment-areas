"""Wall bands: pairs of parallel segments at wall-like spacing (hollow/double walls)."""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from . import config as C
from .chains import drop_fixture_bands, narrow_chain
from .segments import merge_collinear, seg_angle, seg_length
from .types import Scale, WallBand
_Pair = Tuple[int, int, float, float, float, float]   # i, j, u0, u1, vi, vj

def _directions(angles) -> List[float]:
    """Each dominant angle plus multiples of pi/4 (perpendicular and "Y" branches), without duplicates."""
    out: List[float] = []
    for a in angles:
        for k in range(4):
            t = (a + k * np.pi / 4) % np.pi
            d = [min(abs(t - o), np.pi - abs(t - o)) for o in out]
            if not d or min(d) > np.deg2rad(C.PARALLEL_TOL_DEG):
                out.append(float(t))
    return out

def _to_frame(lines: np.ndarray, theta: float):
    c, s = np.cos(theta), np.sin(theta)
    x1, y1, x2, y2 = (lines[:, k].astype(np.float64) for k in range(4))
    u1, u2 = x1 * c + y1 * s, x2 * c + y2 * s
    v1, v2 = -x1 * s + y1 * c, -x2 * s + y2 * c
    swap = u1 > u2
    return (np.where(swap, u2, u1), np.where(swap, u1, u2),
            np.where(swap, v2, v1), np.where(swap, v1, v2))

def _v_at(u0, u1, v0, v1, i: int, u: float) -> float:
    span = u1[i] - u0[i]
    return float(v0[i] if span <= 1e-9 else v0[i] + (v1[i] - v0[i]) * (u - u0[i]) / span)

def _stroke_profile(ink, theta, lo, hi, offsets):
    c, s = np.cos(theta), np.sin(theta)
    u = np.arange(lo, hi)
    v = np.asarray(offsets)[..., None]
    x = np.floor(u * c - v * s + 0.5).astype(int)
    y = np.floor(u * s + v * c + 0.5).astype(int)
    valid = (x >= 0) & (y >= 0) & (x < ink.shape[1]) & (y < ink.shape[0])
    pixels = ink[y.clip(0, ink.shape[0] - 1), x.clip(0, ink.shape[1] - 1)] > 0
    count = valid.sum(axis=-1)
    return (pixels & valid).sum(axis=-1) / np.maximum(count, 1)

def _collapse_strokes(fr, ink: np.ndarray, theta: float, gmin: float):
    """Two edges of one thick line (2–3 px scan) → one line along the stroke centre."""
    u0, u1, v0, v1 = (a.copy() for a in fr)
    vm = (v0 + v1) / 2.0
    order = list(np.argsort(vm))
    dead = set()
    for a, i in enumerate(order):
        if i in dead:
            continue
        for j in order[a + 1:]:
            if vm[j] - vm[i] >= 0.9 * gmin:
                break
            lo, hi = max(u0[i], u0[j]), min(u1[i], u1[j])
            if j in dead or hi - lo < 0.5 * min(u1[i] - u0[i], u1[j] - u0[j]):
                continue
            if _stroke_profile(ink, theta, lo, hi, (vm[i] + vm[j]) / 2.0) >= 0.6:
                v0[i], v1[i] = (v0[i] + v0[j]) / 2.0, (v1[i] + v1[j]) / 2.0
                u0[i], u1[i] = min(u0[i], u0[j]), max(u1[i], u1[j])
                vm[i] = (v0[i] + v1[i]) / 2.0
                dead.add(j)
    keep = np.array([k for k in range(len(u0)) if k not in dead], dtype=int)
    return u0[keep], u1[keep], v0[keep], v1[keep]

def _candidate_pairs(fr, theta: float, ink: np.ndarray, scale: Scale) -> List[_Pair]:
    u0, u1, v0, v1 = fr
    gmin, gmax = scale.px_per_m * C.PAIR_GAP_MIN_M, scale.px_per_m * C.PAIR_GAP_MAX_M
    min_ov = scale.px_per_m * C.PAIR_STUB_MIN_LEN_M
    vm = (v0 + v1) / 2.0
    order = np.argsort(vm)
    pairs: List[_Pair] = []
    for a, i in enumerate(order):
        for j in order[a + 1:]:
            dv = vm[j] - vm[i]
            if dv > gmax + 1.0:
                break
            lo, hi = max(u0[i], u0[j]), min(u1[i], u1[j])
            ov = hi - lo
            short = min(u1[i] - u0[i], u1[j] - u0[j])
            if ov < min_ov or ov < C.PAIR_MIN_OVERLAP * short:
                continue
            mid = (lo + hi) / 2.0
            vi, vj = _v_at(u0, u1, v0, v1, int(i), mid), _v_at(u0, u1, v0, v1, int(j), mid)
            if not (gmin <= vj - vi <= gmax):
                continue
            if _stroke_profile(ink, theta, lo, hi, (vi + vj) / 2) <= C.PAIR_INK_MAX_FRAC:
                pairs.append((int(i), int(j), lo, hi, vi, vj))
    return pairs

def _components(pairs: List[_Pair]) -> List[List[_Pair]]:
    """Pairs sharing a line over an overlapping span form one band (a chain of 2–3 lines)."""
    parent = list(range(len(pairs)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in range(len(pairs)):
        for b in range(a + 1, len(pairs)):
            pa, pb = pairs[a], pairs[b]
            if {pa[0], pa[1]} & {pb[0], pb[1]} and min(pa[3], pb[3]) > max(pa[2], pb[2]):
                parent[find(a)] = find(b)
    groups: dict = {}
    for k, p in enumerate(pairs):
        groups.setdefault(find(k), []).append(p)
    return list(groups.values())

def _polygon(ua, ub, va, vb, theta: float, pad: float = 1.0) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    corners = [(ua, va - pad), (ub, va - pad), (ub, vb + pad), (ua, vb + pad)]
    return np.array([[u * c - v * s, u * s + v * c] for u, v in corners], dtype=np.float32)

def _merge_along(boxes: list, gap: float) -> list:
    """Merges bands with equal v-bounds across gaps <= gap."""
    boxes = sorted(boxes)
    out: list = []
    for b in boxes:
        for k, o in enumerate(out):
            if abs(o[2] - b[2]) <= 1.5 and abs(o[3] - b[3]) <= 1.5 and b[0] - o[1] <= gap \
                    and b[1] >= o[0]:
                out[k] = (o[0], max(o[1], b[1]), (o[2] + b[2]) / 2, (o[3] + b[3]) / 2)
                break
        else:
            out.append(b)
    return out

def _bands_for_direction(segments, ink, scale: Scale, theta: float) -> list:
    ang = seg_angle(segments)
    d = np.abs(ang - theta)
    sel = segments[np.minimum(d, np.pi - d) <= np.deg2rad(C.PARALLEL_TOL_DEG)]
    sel = sel[seg_length(sel) >= scale.px_per_m * C.PAIR_STUB_MIN_LEN_M * 0.5] if len(sel) else sel
    if len(sel) < 2:
        return []
    gmin = scale.px_per_m * C.PAIR_GAP_MIN_M
    lines = merge_collinear(sel, float(np.clip(0.6 * gmin, 1.2, 2.4)),
                            scale.px_per_m * C.LINE_GAP_M)
    fr = _collapse_strokes(_to_frame(lines, theta), ink, theta, gmin)
    boxes = []
    for comp in map(lambda c: narrow_chain(c, scale), _components(_candidate_pairs(fr, theta, ink, scale))):
        if len({j for pair in comp for j in pair[:2]}) <= C.PAIR_MAX_LINES:
            boxes.append((min(p[2] for p in comp), max(p[3] for p in comp),
                          min(p[4] for p in comp), max(p[5] for p in comp)))
    return [(theta, *b) for b in _merge_along(boxes, scale.px_per_m * C.LINE_GAP_M)
            if not _window_profile(ink, scale, theta, b)]

def _touches(poly: np.ndarray, other: np.ndarray, tol: float) -> bool:
    """Whether the polygons touch (distance <= tol): samples perimeter points of both."""
    for p, q in ((poly, other), (other, poly)):
        edge = np.vstack([np.linspace(p[k], p[(k + 1) % 4], 12, endpoint=False) for k in range(4)])
        for pt in edge:
            if cv2.pointPolygonTest(q.reshape(-1, 1, 2), (float(pt[0]), float(pt[1])), True) >= -tol:
                return True
    return False

def _to_band(raw, scale: Scale) -> WallBand:
    theta, ua, ub, va, vb = raw
    thick = vb - va
    kind = "partition" if scale.m(thick) <= C.PARTITION_GAP_MAX_M else "structural"
    return WallBand(polygon=_polygon(ua, ub, va, vb, theta), angle=float(theta),
                    length_px=float(ub - ua), thickness_px=float(thick), kind=kind)

def _window_profile(ink, scale, theta, box):
    lo, hi, va, vb = box
    if vb - va > scale.px_per_m * C.PARTITION_GAP_MAX_M:
        return False
    radius = scale.px(C.PAIR_PROFILE_RADIUS_M)
    v = (va + vb) / 2 + np.arange(-radius, radius + 1)
    profile = _stroke_profile(ink, theta, lo, hi, v)
    return np.count_nonzero(np.diff(profile >= C.LINE_PROFILE_MIN_INK, prepend=False,
                                    append=False)) > 2 * C.PAIR_MAX_LINES

def _thin_bands(segments, ink, scale, directions):
    """Recover thin partitions from two continuous ink strokes beside an LSD segment."""
    angles, lengths = seg_angle(segments), seg_length(segments)
    min_len = scale.px_per_m * C.PAIR_MIN_LEN_M
    radius = scale.px(C.PAIR_PROFILE_RADIUS_M)
    offsets = np.arange(-radius, radius + 1)
    bands = []
    for i in np.flatnonzero(lengths >= min_len):
        theta = angles[i]
        if all(min(abs(theta - d), np.pi - abs(theta - d)) > np.deg2rad(C.PARALLEL_TOL_DEG)
               for d in directions):
            continue
        u0, u1, v0, v1 = (row[0] for row in _to_frame(segments[i:i + 1], theta))
        v = (v0 + v1) / 2 + offsets
        profile = _stroke_profile(ink, theta, u0, u1, v)
        edges = np.diff(profile >= C.LINE_PROFILE_MIN_INK, prepend=False, append=False)
        strokes = np.flatnonzero(edges).reshape(-1, 2)
        if not 2 <= len(strokes) <= C.PAIR_MAX_LINES:
            continue
        index = 0
        if len(strokes) == C.PAIR_MAX_LINES:
            gaps = strokes[1:, 0] - strokes[:-1, 1]
            choices = np.flatnonzero((strokes[:-1, 1] <= radius) & (radius < strokes[1:, 0]))
            if not choices.size or gaps[0] == gaps[1]:
                continue
            index = choices[0]
        (a, b), (c, d) = strokes[index:index + 2]
        if (max(b - a, d - c) > scale.px(C.LINE_PROFILE_MAX_THICK_M)
                or c - b > scale.px(C.PAIR_PROFILE_MAX_GAP_M)
                or profile[b:c].min() > C.PAIR_INK_MAX_FRAC):
            continue
        bands.append((theta, u0, u1, float(v[a]), float(v[d - 1])))
    return bands

def find_wall_bands(segments: np.ndarray, ink: np.ndarray, scale: Scale, angles) -> List[WallBand]:
    """Wall bands for each dominant angle (+ perpendicular, ±45° for "Y")."""
    if not len(segments) or not len(angles):
        return []
    ink_a = np.asarray(ink)
    longs, stubs = [], []
    directions = _directions(angles)
    for theta in directions:
        for raw in _bands_for_direction(segments, ink_a, scale, theta):
            length = raw[2] - raw[1]
            if length >= scale.px_per_m * C.PAIR_MIN_LEN_M:
                longs.append(raw)
            elif (length >= scale.px_per_m * C.PAIR_STUB_MIN_LEN_M
                  and raw[4] - raw[3] <= scale.px_per_m * C.PAIR_GAP_MAX_M):
                stubs.append(raw)
    out = [_to_band(r, scale) for r in longs]
    touch = scale.px_per_m * C.PAIR_TOUCH_M
    long_polys = [b.polygon for b in out]
    for raw in stubs:
        band = _to_band(raw, scale)
        if any(_touches(band.polygon, lp, touch) for lp in long_polys):
            out.append(band)
    for raw in _thin_bands(segments, ink_a, scale, directions):
        band = _to_band(raw, scale)
        center = tuple(map(float, band.polygon.mean(axis=0)))
        if not any(b.length_px >= band.length_px * C.PAIR_MIN_OVERLAP
                   and cv2.pointPolygonTest(b.polygon, center, False) >= 0 for b in out):
            out.append(band)
    return drop_fixture_bands(out)
def bands_mask(bands, shape) -> np.ndarray:
    """uint8 255 inside bands (including the gap between the outer lines)."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for b in bands:
        cv2.fillPoly(mask, [np.rint(b.polygon).astype(np.int32)], 255)
    return mask
