"""Оцінка заливки проти еталона: вирівнювання ECC за картами чорнила, потім IoU по «зафарбованих» пікселях."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

SATURATION_MIN = 40


def painted_mask(rgb: np.ndarray) -> np.ndarray:
    """Піксель вважається зафарбованим, якщо він помітно кольоровий (не сірий/білий)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[..., 1] > SATURATION_MIN) & (hsv[..., 2] > 80)


def ink_of(gray: np.ndarray) -> np.ndarray:
    return (gray < 128).astype(np.float32)


def align_ecc(moving_ink: np.ndarray, fixed_ink: np.ndarray, iters: int = 200) -> Optional[np.ndarray]:
    """Афінне вирівнювання moving → fixed (зменшені копії для швидкості). None, якщо не зійшлось."""
    f = 0.25
    a = cv2.GaussianBlur(cv2.resize(fixed_ink, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (5, 5), 0)
    b = cv2.GaussianBlur(cv2.resize(moving_ink, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA), (5, 5), 0)
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5)
    try:
        _, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_AFFINE, crit, None, 5)
    except cv2.error:
        return None
    warp = warp.copy()
    warp[:, 2] /= f
    return warp


def iou(pred: np.ndarray, ref: np.ndarray) -> float:
    union = np.logical_or(pred, ref).sum()
    return float(np.logical_and(pred, ref).sum() / union) if union else 1.0


def evaluate(pred_rgb: np.ndarray, pred_gray: np.ndarray, ref_rgb: np.ndarray) -> dict:
    """Повертає IoU до й після вирівнювання. ref_rgb масштабується до розміру pred."""
    h, w = pred_gray.shape
    ref = cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_AREA)
    ref_gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    pred_mask, ref_mask = painted_mask(pred_rgb), painted_mask(ref)
    raw = iou(pred_mask, ref_mask)
    warp = align_ecc(ink_of(ref_gray), ink_of(pred_gray))
    if warp is None:
        return {"iou_raw": raw, "iou": raw, "aligned": False}
    aligned = cv2.warpAffine(ref_mask.astype(np.uint8), warp, (w, h), flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP)
    return {"iou_raw": raw, "iou": iou(pred_mask, aligned > 0), "aligned": True}
