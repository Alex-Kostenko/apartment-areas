from __future__ import annotations

import numpy as np

from lsd_plan.evaluate import evaluate, iou, painted_mask


def _img():
    rgb = np.full((200, 300, 3), 255, np.uint8)
    rgb[50:150, 60:240] = (240, 120, 120)
    gray = np.full((200, 300), 255, np.uint8)
    gray[48:52, 60:240] = 0
    gray[148:152, 60:240] = 0
    gray[50:150, 58:62] = 0
    gray[50:150, 238:242] = 0
    return rgb, gray


def test_painted_mask_ignores_gray_and_white():
    rgb, _ = _img()
    m = painted_mask(rgb)
    assert m[100, 100] and not m[10, 10]


def test_iou_identical_and_disjoint():
    a = np.zeros((10, 10), bool); a[:5] = True
    assert iou(a, a) == 1.0 and iou(a, ~a) == 0.0


def test_evaluate_recovers_shift():
    rgb, gray = _img()
    ref = np.roll(rgb, 6, axis=1)
    ref_gray_shift = np.roll(gray, 6, axis=1)
    res = evaluate(rgb, gray, np.where(ref_gray_shift[..., None] < 128, 0, ref).astype(np.uint8))
    assert res["iou"] >= res["iou_raw"]
    assert res["iou"] > 0.85
