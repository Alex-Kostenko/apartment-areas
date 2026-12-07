import cv2
import numpy as np
import pytest

from lsd_plan.orientation import dominant_angles
from lsd_plan.pairs import bands_mask, find_wall_bands
from lsd_plan.segments import detect_segments
from lsd_plan.types import Scale

S = Scale(70.0, "manual")


def canvas(n=700):
    return np.full((n, n), 255, np.uint8)


def dline(img, p, q, off, ang, th=1):
    """Лінія p->q, зсунута по нормалі на off px."""
    n = np.array([-np.sin(ang), np.cos(ang)]) * off
    cv2.line(img, (int(round(p[0] + n[0])), int(round(p[1] + n[1]))),
             (int(round(q[0] + n[0])), int(round(q[1] + n[1]))), 0, th, cv2.LINE_AA)


def double_wall(img, p, q, gap=6, th=1):
    ang = np.arctan2(q[1] - p[1], q[0] - p[0])
    dline(img, p, q, 0, ang, th)
    dline(img, p, q, gap, ang, th)


def run(img):
    ink = (img < 128).astype(np.uint8)
    seg = detect_segments(img, S)
    angs = dominant_angles(seg, S)
    return find_wall_bands(seg, ink, S, angs or [0.0]), ink


def spans(bands):
    return sorted(round(b.length_px) for b in bands)


@pytest.mark.parametrize("deg", [0, 40, 45, 90])
@pytest.mark.parametrize("th", [1, 2])
def test_double_wall_any_angle(deg, th):
    img = canvas()
    a = np.deg2rad(deg)
    p = (200, 200)
    q = (200 + 350 * np.cos(a), 200 + 350 * np.sin(a))
    double_wall(img, p, q, th=th)
    bands, _ = run(img)
    assert len(bands) == 1
    b = bands[0]
    assert abs(b.length_px - 350) < 12
    assert 4 <= b.thickness_px <= 11
    d = abs(b.angle - a % np.pi)
    assert min(d, np.pi - d) < np.deg2rad(1.5)
    assert b.kind == "partition"


def test_mask_covers_gap_and_lines():
    img = canvas()
    double_wall(img, (100, 300), (500, 300), gap=6)
    bands, _ = run(img)
    m = bands_mask(bands, img.shape)
    assert m.dtype == np.uint8
    assert (m[300:307, 200:400] == 255).all()
    assert m[250, 300] == 0


def test_structural_kind():
    img = canvas()
    double_wall(img, (100, 300), (500, 300), gap=20)
    bands, _ = run(img)
    assert len(bands) == 1 and bands[0].kind == "structural"


def test_door_gap_splits_and_scan_dropout_merges():
    img = canvas()
    double_wall(img, (50, 300), (250, 300))
    double_wall(img, (350, 300), (600, 300))
    bands, _ = run(img)
    assert len(bands) == 2
    img2 = canvas()
    double_wall(img2, (50, 300), (600, 300))
    cv2.line(img2, (300, 300), (306, 300), 255, 1)  # розрив скану 6 px
    bands2, _ = run(img2)
    assert len(bands2) == 1 and bands2[0].length_px > 500


def test_stub_touching_long_accepted():
    img = canvas()
    double_wall(img, (50, 300), (600, 300))
    double_wall(img, (300, 306), (300, 360))   # стубб ~0.77 м, торкається знизу
    bands, _ = run(img)
    assert len(bands) == 2
    assert min(b.length_px for b in bands) < 80


def test_isolated_short_pair_rejected():
    img = canvas()
    double_wall(img, (200, 200), (250, 200))
    bands, _ = run(img)
    assert bands == []


def test_isolated_stub_rejected_long_elsewhere():
    img = canvas()
    double_wall(img, (50, 100), (600, 100))
    double_wall(img, (300, 400), (350, 400))
    bands, _ = run(img)
    assert len(bands) == 1


def test_four_line_window_rejected():
    img = canvas()
    for off in (0, 5, 10, 15):
        dline(img, (100, 300), (500, 300), off, 0)
    bands, _ = run(img)
    assert bands == []


def test_ink_between_lines_rejects():
    img = canvas()
    double_wall(img, (100, 300), (500, 300), gap=8)
    img[303:306, 100:500] = 0          # заливка між лініями
    bands, _ = run(img)
    assert bands == []


def test_speckle_noise_no_bands():
    img = canvas()
    rng = np.random.default_rng(1)
    for x, y in rng.integers(50, 650, (400, 2)):
        img[y, x] = 0
    bands, _ = run(img)
    assert bands == []


def test_bathtub_rectangle_rejected():
    img = canvas()
    cv2.rectangle(img, (200, 200), (260, 250), 0, 1)   # 0.86 x 0.71 м
    bands, _ = run(img)
    assert bands == []


def test_diagonal_wing_with_perpendicular_arm():
    img = canvas(900)
    a = np.deg2rad(41)
    p = (150, 150)
    q = (150 + 500 * np.cos(a), 150 + 500 * np.sin(a))
    double_wall(img, p, q)
    # відгалуження під кутом +45 від крила
    b0 = (150 + 250 * np.cos(a), 150 + 250 * np.sin(a))
    a2 = a + np.pi / 4
    b1 = (b0[0] + 200 * np.cos(a2), b0[1] + 200 * np.sin(a2))
    double_wall(img, (b0[0] + 6 * -np.sin(a), b0[1] + 6 * np.cos(a)),
                (b1[0] + 6 * -np.sin(a), b1[1] + 6 * np.cos(a)))
    bands, _ = run(img)
    assert len(bands) >= 2


def test_empty_inputs():
    img = canvas()
    assert find_wall_bands(np.zeros((0, 5), np.float32), img, S, [0.0]) == []
    assert bands_mask([], (10, 10)).sum() == 0
