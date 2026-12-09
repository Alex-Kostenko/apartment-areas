import numpy as np

from lsd_plan.orientation import angle_distance, dominant_angles
from lsd_plan.types import Scale

S = Scale(70.0, "manual")


def seg(angle_deg, n, length=100.0, x=0.0):
    a = np.deg2rad(angle_deg)
    return [[x + i * 10, 0, x + i * 10 + length * np.cos(a), length * np.sin(a), 1] for i in range(n)]


def test_angle_distance():
    assert abs(angle_distance(0.0, np.pi / 2)) < 1e-9
    assert abs(angle_distance(0.1, -0.1) - 0.2) < 1e-9
    assert abs(angle_distance(np.pi / 4, 0) - np.pi / 4) < 1e-9


def test_empty():
    assert dominant_angles(np.zeros((0, 5)), S) == []


def test_main_and_wing():
    s = np.array(seg(0, 10) + seg(90, 10) + seg(41.5, 6) + seg(131.5, 4), float)
    a = dominant_angles(s, S)
    assert len(a) == 2
    assert abs(a[0]) < np.deg2rad(0.3)
    assert abs(np.rad2deg(a[1]) - 41.5) < 0.6


def test_wing_not_exactly_45_refined():
    s = np.array(seg(0, 10) + seg(43.2, 5), float)
    a = dominant_angles(s, S)
    assert abs(np.rad2deg(a[1]) - 43.2) < 0.4


def test_small_share_ignored():
    s = np.array(seg(0, 20) + seg(30, 1, length=20), float)
    assert len(dominant_angles(s, S)) == 1


def test_wraparound_near_zero():
    s = np.array(seg(0.3, 5) + seg(-0.3, 5) + seg(89.8, 5), float)
    a = dominant_angles(s, S)
    assert len(a) == 1 and abs(a[0]) < np.deg2rad(0.4)


def test_max_angles():
    s = np.array(seg(0, 10) + seg(20, 9) + seg(40, 8) + seg(60, 7), float)
    assert len(dominant_angles(s, S, max_angles=2)) == 2
