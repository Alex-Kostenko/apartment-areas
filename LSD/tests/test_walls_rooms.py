from __future__ import annotations

import math

import cv2
import numpy as np

from lsd_plan.ink import ink_map
from lsd_plan.rooms import find_rooms
from lsd_plan.types import Scale
from lsd_plan.walls import structural_walls, wall_mask


def test_ink_preserves_thin_lines_and_removes_speckles():
    gray = np.full((40, 60), 240, np.uint8)
    gray[10, 5:50] = 20
    gray[12, 5:50] = 20
    gray[25, 20:22] = 5
    original = gray.copy()
    ink = ink_map(gray)
    assert ink.dtype == np.uint8
    assert ink.sum() == 90
    assert np.all(ink[10, 5:50] == 1)
    assert np.array_equal(gray, original)


def test_ink_weak_line_and_strong_speckles():
    gray = np.full((50, 80), 240, np.uint8)
    gray[10, 5:70] = 222
    gray[30, 7] = 0
    assert ink_map(gray).sum() == 65
    assert not ink_map(np.full_like(gray, 240)).any()


def test_structural_opening_removes_thin_leader_and_small_block():
    ink = np.zeros((90, 120), np.uint8)
    ink[20:28, 10:90] = 1
    ink[23, 90:110] = 1
    ink[50:58, 10:18] = 1
    original = ink.copy()
    walls = structural_walls(ink, Scale(30))
    assert walls[24, 60]
    assert not walls[:, 95:].any()
    assert not walls[50:].any()
    assert not np.any(walls & ~ink)
    assert np.array_equal(ink, original)


def test_two_rooms_with_door_gap():
    scale = Scale(20)
    ink = np.zeros((125, 165), np.uint8)
    cv2.rectangle(ink, (15, 15), (150, 110), 1, 5)
    bands = np.zeros_like(ink)
    bands[15:50, 80:84] = 1
    bands[73:111, 80:84] = 1
    before = bands.copy()
    walls = wall_mask(ink, bands, scale, ())
    rooms = find_rooms(walls, scale, bands)
    assert walls[60, 81]
    assert rooms.count == 2
    assert rooms.labels[60, 50] == 1
    assert rooms.labels[60, 100] == 2
    assert rooms.exterior[0, 0]
    assert not rooms.exterior[60, 81]
    assert rooms.areas_px == tuple(np.bincount(rooms.labels.ravel())[1:])
    assert rooms.labels.dtype == np.int32
    assert np.array_equal(bands, before)


def test_diagonal_l_closes_along_wall():
    scale = Scale(30)
    bands = np.zeros((150, 175), np.uint8)
    cv2.line(bands, (20, 60), (52, 84), 1, 5)
    cv2.line(bands, (76, 102), (100, 120), 1, 5)
    cv2.line(bands, (100, 120), (145, 60), 1, 5)
    ink = np.zeros_like(bands)
    axis_only = wall_mask(ink, bands, scale, ())
    diagonal = wall_mask(ink, bands, scale, (math.atan2(3, 4),))
    assert not axis_only[93, 64]
    assert diagonal[93, 64]
    assert diagonal[120, 100]
    assert not diagonal[113, 100]


def test_rooms_drop_small_components_and_use_four_connectivity():
    walls = np.ones((13, 15), np.uint8)
    walls[:4, :4] = 0
    walls[4:8, 4:8] = 0
    walls[9, 10] = 0
    rooms = find_rooms(walls, Scale(4))
    assert rooms.count == 1
    assert rooms.areas_px == (16,)
    assert rooms.exterior[3, 3]
    assert rooms.labels[4, 4] == 1
    assert rooms.labels[9, 10] == 0
    assert not rooms.exterior[9, 10]


def test_enclosed_component_above_maximum_share_is_exterior():
    walls = np.ones((100, 100), np.uint8)
    walls[1:-1, 1:-1] = 0
    rooms = find_rooms(walls, Scale(10))
    assert rooms.count == 0
    assert rooms.exterior[50, 50]
    assert not rooms.exterior[0, 0]


def test_opening_maximum_at_odd_pixel_span():
    scale = Scale(30)
    bands = np.zeros((100, 150), np.uint8)
    bands[20, 10:50] = bands[20, 89:135] = 1
    bands[75, 10:50] = bands[75, 90:135] = 1
    walls = wall_mask(np.zeros_like(bands), bands, scale, ())
    assert walls[20, 50:89].all()
    assert not walls[75, 50:90].any()
