"""Render an RGB floor plan with apartment fills and labels."""
from __future__ import annotations

import cv2
import numpy as np

from .config import OVERLAY_ALPHA
from .types import Apartment

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _draw_label(image: np.ndarray, original: np.ndarray, mask: np.ndarray, apartment: Apartment) -> None:
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    _, radius, _, (x, y) = cv2.minMaxLoc(distance)
    label = f"{apartment.id}  {apartment.area_m2:.1f} m2"
    padding = 2
    (unit_width, unit_height), unit_baseline = cv2.getTextSize(label, _FONT, 1, 1)
    # A square inscribed in the distance circle is fully owned by this apartment.
    half_side = int(np.floor(np.nextafter(radius / np.sqrt(2), 0)))
    available = 2 * half_side + 1 - 2 * padding
    font_scale = min(1.0, (available - 2) / max(unit_width, unit_height + unit_baseline))
    if font_scale <= 0:
        return
    (width, height), baseline = cv2.getTextSize(label, _FONT, font_scale, 1)
    box_height = height + baseline
    left, top = x - width // 2, y - box_height // 2
    region = np.s_[top - padding:top + box_height + padding, left - padding:left + width + padding]
    if not np.all(mask[region]):
        return
    # Keep an apartment-tinted label panel instead of cutting a white hole.
    factor = (1 - OVERLAY_ALPHA) + OVERLAY_ALPHA * np.asarray(apartment.color) / 255
    image[region] = np.rint(255 * factor).astype(np.uint8)
    cv2.putText(image, label, (left, top + height), _FONT, font_scale, (0, 0, 0), 1, cv2.LINE_AA)


def render_overlay(
    plan_rgb: np.ndarray, owner: np.ndarray, apartments: list[Apartment],
    wall_white_mask: np.ndarray | None = None,
) -> bytes:
    """Encode a PNG overlay, preserving ink contrast and protected wall bands."""
    output = plan_rgb.copy()
    protected = wall_white_mask.astype(bool) if wall_white_mask is not None else None
    for index, apartment in enumerate(apartments):
        mask = owner == index
        if protected is not None:
            mask &= ~protected
        if not mask.any():
            continue
        # Multiplicative tint equals alpha blending on white and leaves black ink black.
        factor = (1 - OVERLAY_ALPHA) + OVERLAY_ALPHA * np.asarray(apartment.color) / 255
        output[mask] = np.rint(plan_rgb[mask] * factor).astype(np.uint8)
        _draw_label(output, plan_rgb, mask.astype(np.uint8), apartment)
    success, png = cv2.imencode(".png", cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
    if not success:
        raise ValueError("Could not encode the plan overlay")
    return png.tobytes()
