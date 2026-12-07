from __future__ import annotations

import numpy as np

from lsd_plan.fill import clean_fill_edges, core_walls, finalize, fill_holes, fill_pockets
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


def test_enclosed_wall_sliver_stays_white():
    labels = np.ones((120, 120), np.int32)
    labels[55:60, 20:100] = 0
    out = fill_holes(_rooms(labels), SCALE)
    assert np.all(out.labels[55:60, 20:100] == 0)


def test_core_walls_drops_thin_lines():
    wall = np.zeros((100, 100), np.uint8)
    wall[:, 40:50] = 1
    wall[20:22, 50:80] = 1
    core = core_walls(wall, np.zeros_like(wall), SCALE)
    assert core[50, 45] == 1 and core[20, 60] == 0


def test_edge_cleanup_protects_partition_and_removes_narrow_protrusion():
    owner = np.full((80, 80), -1, np.int16)
    owner[15:65, 15:65] = 0
    owner[30:32, 65:72] = 0
    gray = np.full(owner.shape, 255, np.uint8)
    gray[15, 20:30] = 50
    gray[30, 20:30] = 50
    bands = np.zeros_like(gray)
    bands[15:65, 38:43] = 1
    original = owner.copy()
    cleaned = clean_fill_edges(owner, gray, bands, SCALE)
    assert np.all(cleaned[15:65, 38:43] == -1)
    assert cleaned[30, 69] == -1
    assert cleaned[15, 25] == -1
    assert cleaned[30, 25] == 0
    assert np.array_equal(owner, original)


def test_pocket_uses_surrounding_apartment_and_respects_exterior():
    labels = np.ones((60, 80), np.int32)
    labels[20:36, 20:36] = 0
    labels[20:36, 50:66] = 0
    owner = (labels - 1).astype(np.int16)
    outside = np.zeros_like(labels, bool)
    outside[20:36, 50:66] = True
    walls = np.zeros_like(labels, np.uint8)
    walls[19:37, 19:37] = 1
    walls[20:36, 20:36] = 0
    owner[walls != 0] = -1
    rooms = RoomMap(labels, outside, 1)
    out = fill_pockets(owner, rooms, walls, SCALE)
    assert np.all(out[20:36, 20:36] == 0)
    assert np.all(out[20:36, 50:66] == -1)
    assert np.all(out[walls != 0] == -1)
    assert owner[25, 25] == -1


def test_facade_inset_only_applies_near_exterior():
    owner = np.full((50, 60), -1, np.int16)
    owner[10:40, 10:50] = 0
    gray = np.full(owner.shape, 255, np.uint8)
    exterior = np.zeros_like(owner, bool)
    exterior[:, :8] = True

    cleaned = clean_fill_edges(owner, gray, np.zeros_like(gray), SCALE, exterior)
    assert cleaned[25, 10] == -1
    assert cleaned[25, 14] == 0
    assert cleaned[25, 49] == 0
