from __future__ import annotations

import numpy as np

from lsd_plan.fill import core_walls, finalize, fill_holes
from lsd_plan.types import RoomMap, Scale

SCALE = Scale(40.0, "manual")


def _rooms(labels):
    return RoomMap(labels=labels.astype(np.int32), exterior=np.zeros(labels.shape, bool), count=int(labels.max()),
                   areas_px=(int((labels == 1).sum()),))


def test_thin_furniture_attached_to_wall_is_reclaimed():
    labels = np.zeros((200, 200), np.int32)
    labels[40:160, 40:160] = 1
    wall = np.ones((200, 200), np.uint8)
    wall[40:160, 40:160] = 0
    wall[60:62, 40:90] = 1                    # тонкий контур шафи, що торкається стіни
    labels[wall > 0] = 0
    band = np.zeros_like(wall)
    out = finalize(_rooms(labels), wall, band, SCALE)
    assert out.labels[60, 60] == 1
    assert out.labels[10, 10] == 0            # стіна лишається стіною


def test_band_stays_unfilled():
    labels = np.zeros((200, 200), np.int32)
    labels[40:160, 40:160] = 1
    band = np.zeros((200, 200), np.uint8)
    band[40:160, 98:104] = 1
    labels[band > 0] = 0
    wall = np.zeros_like(band)
    out = finalize(_rooms(labels), wall, band, SCALE)
    assert out.labels[100, 100] == 0


def test_enclosed_hole_filled_but_outside_not():
    labels = np.zeros((120, 120), np.int32)
    labels[10:110, 10:110] = 1
    labels[50:60, 50:60] = 0
    out = fill_holes(_rooms(labels), SCALE)
    assert out.labels[55, 55] == 1
    assert out.labels[5, 5] == 0


def test_core_walls_drops_thin_lines():
    wall = np.zeros((100, 100), np.uint8)
    wall[:, 40:50] = 1
    wall[20:22, 50:80] = 1
    core = core_walls(wall, np.zeros_like(wall), SCALE)
    assert core[50, 45] == 1 and core[20, 60] == 0
