"""Render an RGB floor plan with apartment fills, per-room areas and apartment totals."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .config import OVERLAY_ALPHA
from .types import Apartment

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_REF_PX_PER_M = 70.0          # text caps below are defined at this source resolution
_ROOM_CAP, _TOTAL_CAP = 0.46, 0.7
_MIN_SCALE = 0.25             # smaller text is illegible: the label is dropped instead
_STEP = 0.02
_PAD = 2
_ACCENT = 3                   # width of the apartment-colour bar on the total panel
_TOTAL_TINT = 0.16
_ROOM_BG = (246, 246, 243)
_INK = (28, 28, 28)


def _badge_size(label: str, scale: float, extra: int = 0) -> tuple[int, int, int]:
    (width, height), baseline = cv2.getTextSize(label, _FONT, scale, 1)
    return width + 2 * _PAD + extra, height + baseline + 2 * _PAD, height


def _fit(label: str, cap: float, floor: float, accepts, extra: int = 0) -> float | None:
    """Largest text scale in [floor, cap] whose badge size ``accepts`` (width, height)."""
    scale = cap
    while scale >= floor:
        if accepts(*_badge_size(label, scale, extra)[:2]):
            return scale
        scale -= _STEP
    return None


def min_badge_height(px_per_m: float) -> int:
    """Short side of the smallest legal room badge, in pixels, at this plan resolution."""
    return _badge_size("8.8 m2", _MIN_SCALE * px_per_m / _REF_PX_PER_M)[1]


def _stamp(output: np.ndarray, rect: tuple[int, int, int, int], allowed: np.ndarray, background,
           label: str, scale: float, accent=None, vertical: bool = False) -> None:
    """Draw an antialiased badge, touching only ``allowed`` pixels (apartment floor, not walls).

    A ``vertical`` badge is drawn upright and rotated 90 degrees counter-clockwise into ``rect``.
    """
    x0, y0, x1, y1 = rect
    extra = _ACCENT if accent is not None else 0
    height = _badge_size(label, scale, extra)[2]
    rows, cols = (x1 - x0, y1 - y0) if vertical else (y1 - y0, x1 - x0)
    crop = np.empty((rows, cols, 3), dtype=np.uint8)
    crop[:] = background
    if accent is not None:
        crop[:, :_ACCENT] = accent
    cv2.putText(crop, label, (extra + _PAD, _PAD + height), _FONT, scale, _INK, 1, cv2.LINE_AA)
    if vertical:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    keep = allowed[y0:y1, x0:x1]
    output[y0:y1, x0:x1][keep] = crop[keep]


def _place_rooms(output: np.ndarray, mask: np.ndarray, apartment: Apartment, unit: float) -> list[tuple]:
    """Room value badges, centred in each room's safe box. Returns the reserved rectangles."""
    height, width = mask.shape
    reserved = []
    for room in apartment.room_areas:
        if room.label_box is None:
            continue
        x0, y0, x1, y1 = room.label_box
        vertical = x1 - x0 < y1 - y0       # tall box: badge rotated 90 degrees
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)
        span_w, span_h = (y1 - y0, x1 - x0) if vertical else (x1 - x0, y1 - y0)
        label = f"{room.area_m2:.1f} m2"
        scale = _fit(label, _ROOM_CAP * unit, _MIN_SCALE * unit,
                     lambda w, h: w <= span_w and h <= span_h)
        if scale is None:
            continue
        w, h, _ = _badge_size(label, scale)
        if vertical:
            w, h = h, w                    # on-image footprint of the rotated badge
        left, top = x0 + (x1 - x0 - w) // 2, y0 + (y1 - y0 - h) // 2
        rect = (left, top, left + w, top + h)
        _stamp(output, rect, mask, _ROOM_BG, label, scale, vertical=vertical)
        reserved.append(rect)
    return reserved


def _place_total(output: np.ndarray, mask: np.ndarray, apartment: Apartment, reserved: list[tuple],
                 unit: float) -> None:
    """ID + total on a tinted panel at the deepest free point, clear of the room badges."""
    free = mask.copy()
    for x0, y0, x1, y1 in reserved:
        free[max(y0 - _PAD, 0):y1 + _PAD, max(x0 - _PAD, 0):x1 + _PAD] = False
    bx, by, bw, bh = cv2.boundingRect(free.astype(np.uint8))
    if bw == 0:
        return
    crop = np.ascontiguousarray(free[by:by + bh, bx:bx + bw]).astype(np.uint8)
    distance = cv2.distanceTransform(np.pad(crop, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    _, radius, _, (cx, cy) = cv2.minMaxLoc(distance)
    label = f"{apartment.id}  {apartment.area_m2:.1f} m2"
    # A badge whose half-diagonal stays inside the distance circle lies fully on free floor.
    scale = _fit(label, _TOTAL_CAP * unit, _MIN_SCALE * unit,
                 lambda w, h: math.hypot(w, h) / 2 <= radius - 1, _ACCENT)
    if scale is None:
        return
    w, h, _ = _badge_size(label, scale, _ACCENT)
    left, top = bx + cx - w // 2, by + cy - h // 2
    rect = (left, top, left + w, top + h)
    if not np.all(free[top:top + h, left:left + w]):
        return
    factor = (1 - _TOTAL_TINT) + _TOTAL_TINT * np.asarray(apartment.color) / 255
    _stamp(output, rect, mask, np.rint(255 * factor).astype(np.uint8), label, scale, apartment.color)


def render_overlay(
    plan_rgb: np.ndarray, owner: np.ndarray, apartments: list[Apartment],
    wall_white_mask: np.ndarray | None = None, px_per_m: float = _REF_PX_PER_M,
) -> bytes:
    """Encode a PNG overlay, preserving ink contrast and protected wall bands.

    Every room with a ``label_box`` gets its own value badge; the apartment badge takes the
    deepest remaining free spot. Badges only ever replace pixels the apartment fill covers.
    """
    output = plan_rgb.copy()
    protected = wall_white_mask.astype(bool) if wall_white_mask is not None else None
    unit = px_per_m / _REF_PX_PER_M
    for index, apartment in enumerate(apartments):
        mask = owner == index
        if protected is not None:
            mask &= ~protected
        if not mask.any():
            continue
        # Multiplicative tint equals alpha blending on white and leaves black ink black.
        factor = (1 - OVERLAY_ALPHA) + OVERLAY_ALPHA * np.asarray(apartment.color) / 255
        output[mask] = np.rint(plan_rgb[mask] * factor).astype(np.uint8)
        reserved = _place_rooms(output, mask, apartment, unit)
        _place_total(output, mask, apartment, reserved, unit)
    success, png = cv2.imencode(".png", cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
    if not success:
        raise ValueError("Could not encode the plan overlay")
    return png.tobytes()
