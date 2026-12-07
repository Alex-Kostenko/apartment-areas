from __future__ import annotations

import cv2
import numpy as np

from lsd_plan.adjacency import adjacency
from lsd_plan.types import RoomMap, Scale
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
