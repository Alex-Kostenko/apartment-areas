"""Dominant drawing angles (mod pi/2): the main one plus diagonal "wings"."""
from __future__ import annotations

import numpy as np

from . import config as C
from .segments import seg_angle, seg_length
from .types import Scale

_QUARTER = np.pi / 2


def angle_distance(a: float, b: float) -> float:
    """Smallest distance between angles modulo pi/2, rad, [0, pi/4]."""
    d = abs(a - b) % _QUARTER
    return float(min(d, _QUARTER - d))


def _fold(a: np.ndarray) -> np.ndarray:
    """Angle in (-pi/4, pi/4]."""
    f = np.mod(a + np.pi / 4, _QUARTER) - np.pi / 4
    return np.where(f <= -np.pi / 4 + 1e-12, f + _QUARTER, f)


def _signed_diff(a: np.ndarray, b: float) -> np.ndarray:
    return np.mod(a - b + np.pi / 4, _QUARTER) - np.pi / 4


def dominant_angles(segments: np.ndarray, scale: Scale, max_angles: int = 4) -> list:
    """Angles in (-pi/4, pi/4], by descending weight (total length)."""
    if len(segments) == 0:
        return []
    length = seg_length(segments)
    ang = np.mod(seg_angle(segments), _QUARTER)
    total = float(length.sum())
    if total <= 0:
        return []
    bin_rad = np.deg2rad(C.ANGLE_BIN_DEG)
    nb = max(4, int(round(_QUARTER / bin_rad)))
    hist = np.bincount(np.minimum((ang / _QUARTER * nb).astype(int), nb - 1),
                       weights=length, minlength=nb)
    win = np.deg2rad(C.ANGLE_PEAK_WINDOW_DEG)
    centers = (np.arange(nb) + 0.5) * _QUARTER / nb
    found = []
    for _ in range(max_angles):
        h = hist.copy()
        # suppressed bins: all that fall inside the windows of found peaks
        for peak, _ in found:
            h[np.abs(_signed_diff(centers, peak)) <= 2 * win] = 0
        if h.max() <= 0:
            break
        guess = centers[int(h.argmax())]
        near = (np.abs(_signed_diff(ang, guess)) <= win)
        w = length * near
        if w.sum() <= 0:
            break
        share = float(w.sum()) / total
        if found and share < C.DOMINANT_ANGLE_MIN_SHARE:
            break
        z = (w * np.exp(4j * ang)).sum()
        refined = float(_fold(np.array([np.angle(z) / 4.0]))[0])
        found.append((refined, share))
    found.sort(key=lambda t: -t[1])
    return [a for a, _ in found]
