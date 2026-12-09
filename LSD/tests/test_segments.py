import cv2
import numpy as np

from lsd_plan.segments import (detect_segments, merge_collinear, reject_speckle,
                               seg_angle, seg_length)
from lsd_plan.types import Scale

S = Scale(70.0, "manual")


def canvas(n=500):
    return np.full((n, n), 255, np.uint8)


def test_length_angle():
    s = np.array([[0, 0, 3, 4, 1], [0, 0, -5, 0, 1]], np.float32)
    assert np.allclose(seg_length(s), [5, 5])
    assert np.allclose(seg_angle(s), [np.arctan2(4, 3), 0.0])


def test_detects_thin_line():
    img = canvas()
    cv2.line(img, (50, 100), (400, 100), 0, 1)
    seg = detect_segments(img, S)
    assert len(seg) >= 1
    assert seg_length(seg).max() > 300


def test_short_segments_filtered():
    img = canvas()
    cv2.line(img, (50, 100), (60, 100), 0, 1)
    assert len(detect_segments(img, S)) == 0


def test_empty_image():
    assert detect_segments(canvas(), S).shape == (0, 5)


def test_merge_collinear_joins_gap_and_keeps_distinct():
    s = np.array([[0, 10, 50, 10, 1], [60, 10, 120, 10, 1], [0, 30, 100, 30, 1]], np.float32)
    m = merge_collinear(s, 1.5, 15)
    assert len(m) == 2
    assert max(seg_length(m)) == 120 or abs(max(seg_length(m)) - 120) < 1e-3


def test_merge_does_not_mutate():
    s = np.array([[0, 10, 50, 10, 1], [60, 10, 120, 10, 1]], np.float32)
    c = s.copy()
    merge_collinear(s, 1.5, 15)
    assert np.array_equal(s, c)


def test_speckle_rejected_long_kept():
    rng = np.random.default_rng(0)
    pts = rng.uniform(100, 110, (30, 2))
    shorts = np.array([[x, y, x + 8, y + 3, 1] for x, y in pts], np.float32)
    longs = np.array([[0, 300, 200, 300, 1]], np.float32)
    out = reject_speckle(np.vstack([shorts, longs]), S)
    assert len(out) == 1 and seg_length(out)[0] == 200


def test_tiled_matches_single():
    img = np.full((3300, 3300), 255, np.uint8)
    cv2.line(img, (100, 1000), (3200, 1000), 0, 1)
    seg = detect_segments(img, S)
    assert seg_length(seg).max() > 3000
    assert np.sum(seg_length(seg) > 1000) == 1
