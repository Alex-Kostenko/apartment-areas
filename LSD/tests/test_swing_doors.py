from __future__ import annotations

import cv2
import numpy as np
import pytest

from lsd_plan.adjacency import adjacency, internal_passage_mask
from lsd_plan.apartments import group_apartments
from lsd_plan.rooms import find_rooms, restore_swing_split_rooms
from lsd_plan.types import Apartment, RoomMap, Scale
from lsd_plan.walls import swing_openings


def test_swing_arc_supplies_a_shared_opening():
    scale = Scale(70)
    walls = np.zeros((200, 230), dtype=np.uint8)
    cv2.line(walls, (0, 100), (80, 100), 1, 5)
    cv2.line(walls, (143, 100), (229, 100), 1, 5)
    ink = walls.copy()
    cv2.ellipse(ink, (80, 100), (63, 63), 0, 0, 90, 1, 2)
    cv2.line(ink, (80, 100), (80, 163), 1, 2)
    snapshot = ink.copy()

    bridges = swing_openings(ink, walls, scale, (0.0,), require_leaf=True)
    assert bridges[100, 112]
    assert not swing_openings(walls, walls, scale, (0.0,)).any()
    sealed = walls | bridges
    _, labels = cv2.connectedComponents(1 - sealed, connectivity=4)
    rooms = RoomMap(labels, np.zeros_like(walls, dtype=bool), 2)
    assert adjacency(rooms, sealed, scale, bridges) == {1: {2}, 2: {1}}
    assert np.array_equal(ink, snapshot)


def test_arc_in_front_of_an_unbroken_wall_has_no_opening():
    scale = Scale(70)
    walls = np.zeros((200, 230), dtype=np.uint8)
    cv2.line(walls, (0, 100), (229, 100), 1, 5)
    ink = walls.copy()
    cv2.ellipse(ink, (80, 100), (63, 63), 0, 0, 90, 1, 2)

    assert not swing_openings(ink, walls, scale, (0.0,)).any()


@pytest.mark.parametrize("open_door", [True, False])
def test_swing_split_closet_requires_a_clear_doorway(open_door):
    scale = Scale(20)
    sealed = np.ones((40, 90), dtype=np.uint8)
    sealed[5:35, 5:29] = 0  # 1.8 m² closet
    sealed[5:35, 32:85] = 0  # hall
    physical = sealed.copy()
    if open_door:
        physical[12:28, 29:32] = 0  # Clear floor under the virtual seal.
    swing = np.zeros_like(sealed)
    swing[5:35, 16:18] = 1  # Both closet fragments fall below the room minimum.
    walls = sealed | swing
    before = find_rooms(sealed, scale)
    after = find_rooms(walls, scale)
    assert after.labels[20, 10] == after.labels[20, 24] == 0

    rooms, restored = restore_swing_split_rooms(before, after, swing, physical, scale)
    _, owner, _ = group_apartments(
        rooms, [], scale, "en", openings=walls & ~physical, wall_mask=walls, restored=restored,
    )

    assert owner[20, 50] == 0
    assert owner[20, 10] == owner[20, 24] == (0 if open_door else -1)
    assert owner[8, 30] == -1
    assert after.labels[20, 10] == 0


@pytest.mark.parametrize("rotate", [False, True])
def test_internal_passage_mask_keeps_each_bridge_separate(rotate):
    walls = np.zeros((110, 180), dtype=np.uint8)
    walls[51:56] = 1
    bridges = np.zeros_like(walls)
    for x in (20, 75, 130):
        bridges[51:56, x:x + 25] = 1
    if rotate:
        walls, bridges = walls.T.copy(), bridges.T.copy()
    _, labels = cv2.connectedComponents(1 - walls, connectivity=4)
    exterior = np.zeros_like(walls, dtype=bool)
    rooms = RoomMap(labels, exterior, 2)
    stairs = np.zeros_like(walls)
    flat = Apartment("A1", (1, 2), 50, "high", (0, 0, 0))
    assert np.array_equal(internal_passage_mask(rooms, bridges, walls, stairs, Scale(40), [flat]), bridges)

    other = Apartment("A2", (2,), 25, "high", (0, 0, 0))
    flat = Apartment("A1", (1,), 25, "high", (0, 0, 0))
    assert not internal_passage_mask(rooms, bridges, walls, stairs, Scale(40), [flat, other]).any()
    exterior[labels == 2] = True
    assert not internal_passage_mask(rooms, bridges, walls, stairs, Scale(40), [flat]).any()


def _passage_case(perpendicular_end: bool, rotate: bool):
    """Bridge x 150..199 in a wall at 70 px/m; right end is a collinear wall or a perpendicular one."""
    walls = np.zeros((200, 420), dtype=np.uint8)
    walls[100:105, 0:420 if not perpendicular_end else 215] = 1
    if perpendicular_end:
        walls[:, 200:215] = 1  # T-junction: collinear support covers only part of the span
    bridges = np.zeros_like(walls)
    bridges[100:105, 150:200] = 1
    if rotate:
        walls, bridges = walls.T.copy(), bridges.T.copy()
    _, labels = cv2.connectedComponents(1 - walls, connectivity=4)
    rooms = RoomMap(labels, np.zeros_like(walls, dtype=bool), int(labels.max()))
    flat = Apartment("A1", tuple(range(1, int(labels.max()) + 1)), 50, "high", (0, 0, 0))
    return rooms, bridges, walls, np.zeros_like(walls), flat


@pytest.mark.parametrize("rotate", [False, True])
def test_true_passage_keeps_collinear_jambs_on_both_ends(rotate):
    rooms, bridges, walls, stairs, flat = _passage_case(False, rotate)
    result = internal_passage_mask(rooms, bridges, walls, stairs, Scale(70), [flat])
    assert np.array_equal(result, bridges)


@pytest.mark.parametrize("rotate", [False, True])
def test_offset_collinear_wall_faces_keep_passage(rotate):
    """Wall beyond the bridge sits 3 px off the bridge axis: still one parallel line."""
    walls = np.zeros((200, 420), dtype=np.uint8)
    walls[100:105, 0:150] = 1
    walls[103:108, 200:420] = 1
    bridges = np.zeros_like(walls)
    bridges[100:105, 150:200] = 1
    if rotate:
        walls, bridges = walls.T.copy(), bridges.T.copy()
    walls = walls | bridges
    _, labels = cv2.connectedComponents(1 - walls, connectivity=4)
    rooms = RoomMap(labels, np.zeros_like(walls, dtype=bool), int(labels.max()))
    flat = Apartment("A1", tuple(range(1, int(labels.max()) + 1)), 50, "high", (0, 0, 0))
    result = internal_passage_mask(rooms, bridges, walls, np.zeros_like(walls), Scale(70), [flat])
    assert np.array_equal(result, bridges)


@pytest.mark.parametrize("rotate", [False, True])
def test_perpendicular_wall_crossing_is_not_a_jamb(rotate):
    rooms, bridges, walls, stairs, flat = _passage_case(True, rotate)
    assert not internal_passage_mask(rooms, bridges, walls, stairs, Scale(70), [flat]).any()
