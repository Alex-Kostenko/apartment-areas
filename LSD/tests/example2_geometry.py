"""Fill-edge geometry helper for the example2 regressions: share of contour along wall angles."""
from __future__ import annotations

import math

import cv2
import numpy as np

PAD = 20


def edge_alignment(mask: np.ndarray, angles_deg) -> float:
    """Share of the fill outline length running along one of the wall angles (mod 90°, 8° tolerance).
    mask is a crop with PAD margin; segments whose midpoint is in the margin (crop frame) are not counted."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    h, w = mask.shape
    good = total = 0.0
    for c in contours:
        poly = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2).astype(float)
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            length = float(np.hypot(*(b - a)))
            mx, my = (a + b) / 2
            if length < 12 or not (PAD <= mx < w - PAD and PAD <= my < h - PAD):
                continue
            ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 90
            total += length
            if any(min(abs(ang - t % 90), 90 - abs(ang - t % 90)) <= 8 for t in angles_deg):
                good += length
    return good / total if total else 1.0
