"""Fill evaluation against the reference: ECC alignment on ink maps, then IoU over "painted" pixels."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

SATURATION_MIN = 40


def painted_mask(rgb: np.ndarray) -> np.ndarray:
    """A pixel counts as painted if it is noticeably coloured (not grey/white)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[..., 1] > SATURATION_MIN) & (hsv[..., 2] > 80)


def ink_of(gray: np.ndarray) -> np.ndarray:
    return (gray < 128).astype(np.float32)


def align_ecc(moving_ink: np.ndarray, fixed_ink: np.ndarray, iters: int = 200) -> Optional[np.ndarray]:
    """Affine alignment moving → fixed (downscaled copies for speed). None if it does not converge."""
    f = 0.25
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5)
    try:
        a = cv2.GaussianBlur(cv2.resize(fixed_ink, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (5, 5), 0)
        b = cv2.GaussianBlur(cv2.resize(moving_ink, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA), (5, 5), 0)
        _, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_AFFINE, crit, None, 5)
    except cv2.error:
        return None
    warp = warp.copy()
    warp[:, 2] /= f
    return warp


def iou(pred: np.ndarray, ref: np.ndarray) -> float:
    union = np.logical_or(pred, ref).sum()
    return float(np.logical_and(pred, ref).sum() / union) if union else 1.0


def _bbox(mask: np.ndarray, pad: int) -> tuple:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return (0, mask.shape[0], 0, mask.shape[1])
    return (max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad), max(0, xs.min() - pad),
            min(mask.shape[1], xs.max() + pad))


def label_boxes(rgb: np.ndarray) -> np.ndarray:
    """White label boxes on the sample are not part of the fill, so they are excluded from the comparison."""
    white = (rgb.min(axis=2) >= 250).astype(np.uint8)
    boxes = cv2.morphologyEx(white, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9)))
    return cv2.dilate(boxes, np.ones((5, 5), np.uint8)) > 0


def evaluate(pred_rgb: np.ndarray, pred_gray: np.ndarray, ref_rgb: np.ndarray, roi_pad: int = 30,
             pred_painted: np.ndarray = None) -> dict:
    """IoU before and after alignment, only inside the reference's bounding box (the reference may cover part of the plan)."""
    h, w = pred_gray.shape
    ref = cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_AREA)
    ref_gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    pred_mask = painted_mask(pred_rgb) if pred_painted is None else pred_painted.astype(bool)
    ref_mask = painted_mask(ref)
    skip = label_boxes(ref)
    warp = align_ecc(ink_of(ref_gray), ink_of(pred_gray))
    if warp is not None:
        flags = cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP
        ref_mask = cv2.warpAffine(ref_mask.astype(np.uint8), warp, (w, h), flags=flags) > 0
        skip = cv2.warpAffine(skip.astype(np.uint8), warp, (w, h), flags=flags) > 0
    keep = ~skip
    y0, y1, x0, x1 = _bbox(ref_mask, roi_pad)
    raw_ref = painted_mask(ref)
    ry0, ry1, rx0, rx1 = _bbox(raw_ref, roi_pad)
    raw = iou((pred_mask & ~label_boxes(ref))[ry0:ry1, rx0:rx1], (raw_ref & ~label_boxes(ref))[ry0:ry1, rx0:rx1])
    value = iou((pred_mask & keep)[y0:y1, x0:x1], (ref_mask & keep)[y0:y1, x0:x1])
    return {"iou_raw": raw, "iou": value, "aligned": warp is not None}
