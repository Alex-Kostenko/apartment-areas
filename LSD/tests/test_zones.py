"""Local wall-orientation zones: directional closings act only along the walls that run that way."""
from __future__ import annotations

import math

import cv2
import numpy as np

from lsd_plan.adjacency import adjacency
from lsd_plan.rooms import find_rooms
from lsd_plan.types import RoomMap, Scale
from lsd_plan.walls import wall_mask
from lsd_plan.zones import angle_families, family_of, zone_map

SCALE = Scale(40)
WING = math.radians(41)


def _square(img, center, half, angle, thickness):
    """Outline of a square room rotated by `angle` (radians), drawn as a thick wall."""
    c, s = math.cos(angle), math.sin(angle)
    corners = [(center[0] + c * x - s * y, center[1] + s * x + c * y)
               for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))]
    cv2.polylines(img, [np.round(corners).astype(np.int32)], True, 1, thickness)
    return corners


def _plan():
    """An axis room on the left and a 41-degree wing room on the right."""
    walls = np.zeros((260, 560), np.uint8)
    _square(walls, (130, 130), 90, 0.0, 9)
    _square(walls, (420, 130), 90, WING, 13)
    return walls


def test_angle_families_fold_and_merge_near_parallel_angles():
    families = angle_families([math.radians(-0.14), math.radians(41.2), math.radians(-48.9)])
    assert len(families) == 2
    assert family_of(math.radians(90), families) == 0
    assert family_of(math.radians(131.2), families) == 1
    assert angle_families([], cardinal=False) == ()


def test_zone_map_assigns_each_room_its_own_wall_family():
    walls = _plan()
    zones = zone_map(walls, SCALE, angle_families([WING]))
    assert zones.shape == (2,) + walls.shape
    assert zones[0][130, 130] and not zones[1][130, 130]
    assert zones[1][130, 420] and not zones[0][130, 420]
    assert zone_map(walls, SCALE, (0.0,)).all()


def test_wing_angle_does_not_cut_axis_room_corners():
    walls = _plan()
    closed = wall_mask(np.zeros_like(walls), walls, SCALE, (WING,))
    # Inner corner of the axis room: a diagonal bridge would fill it.
    assert not closed[46:52, 46:52].any()
    rooms = find_rooms(walls, SCALE, angles=(WING,))
    assert rooms.labels[46, 46] > 0


def test_axis_closing_does_not_step_the_wing_room_corners():
    walls = _plan()
    closed = wall_mask(np.zeros_like(walls), walls, SCALE, (WING,))
    corners = _square(np.zeros_like(walls), (420, 130), 83, WING, 1)
    for x, y in corners:
        inward_x, inward_y = 420 + 0.94 * (x - 420), 130 + 0.94 * (y - 130)
        assert not closed[int(round(inward_y)), int(round(inward_x))]


def test_door_in_axis_room_still_closes_next_to_a_wing():
    walls = _plan()
    walls[40:50, 110:150] = 0  # 1 m door in the top wall of the axis room
    closed = wall_mask(np.zeros_like(walls), walls, SCALE, (WING,))
    assert closed[44, 130]


def test_speck_closed_inside_a_porous_wall_does_not_join_rooms():
    labels = np.zeros((40, 60), np.int32)
    labels[:, :25] = 1
    labels[:, 35:] = 2
    walls = (labels == 0).astype(np.uint8)
    # Pores of a stippled wall seep in from both rooms and meet at a closed speck.
    labels[20, 25:29] = 1
    labels[20, 31:35] = 2
    walls[20, 25:29] = walls[20, 31:35] = 0
    openings = np.zeros_like(walls)
    openings[20, 29:31] = 1
    rooms = RoomMap(labels, np.zeros(labels.shape, bool), 2, (0, 0))
    assert adjacency(rooms, walls, SCALE, openings) == {1: set(), 2: set()}
    door = np.zeros_like(walls)
    door[5:15, 25:35] = 1
    assert adjacency(rooms, walls & (door == 0), SCALE, door) == {1: {2}, 2: {1}}
