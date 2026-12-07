from __future__ import annotations

import numpy as np
import pytest

from lsd_plan.apartments import group_apartments
from lsd_plan.rooms import find_rooms
from lsd_plan.stairs import detect_stairs
from lsd_plan.types import RoomMap, Scale


def _comb(angle, count=10, pitch=0.3, width=1.2):
    c, s = np.cos(angle), np.sin(angle)
    axes = np.array([[c, s], [-s, c]])
    offsets = np.arange(count) * pitch
    left = np.column_stack((np.full(count, -width / 2), offsets))
    right = left + [width, 0]
    points = np.column_stack((left @ axes + [4, 2], right @ axes + [4, 2]))
    return np.column_stack((points * 40, np.ones(count))), axes


@pytest.mark.parametrize("degrees", [0, 40, 90])
def test_detect_stairs_and_landings(degrees):
    segments, axes = _comb(np.deg2rad(degrees))
    original = segments.copy()
    mask, count = detect_stairs(segments, Scale(40), [0], shape=(320, 320))
    assert count == 1
    assert mask.dtype == np.uint8 and mask.shape == (320, 320)
    for point in [[0, -0.55], [0.5, 1.5], [0, 3.25]]:
        x, y = np.rint((point @ axes + [4, 2]) * 40).astype(int)
        assert mask[y, x] == 1
    x, y = np.rint((np.array([1.1, 1.5]) @ axes + [4, 2]) * 40).astype(int)
    assert mask[y, x] == 0
    np.testing.assert_array_equal(segments, original)


@pytest.mark.parametrize("count,pitch,width", [(4, 0.07, 1.2), (8, 0.30, 0.6), (5, 0.31, 1.2)])
def test_window_and_cupboard_are_not_stairs(count, pitch, width):
    segments, _ = _comb(0, count, pitch, width)
    mask, warnings = detect_stairs(segments, Scale(40), [0])
    assert warnings == 0
    assert not mask.any()


def test_stair_barrier_splits_rooms():
    segments, _ = _comb(0)
    walls = np.zeros((260, 320), dtype=np.uint8)
    walls[[35, 245], 35:285] = 1
    walls[35:246, [35, 284]] = 1
    scale = Scale(40)
    mask, _ = detect_stairs(segments, scale, [0], shape=walls.shape)
    assert find_rooms(walls, scale).count == 1
    assert find_rooms(walls | mask, scale).count == 2


def test_grouping_excludes_stair_rooms_and_keeps_partially_covered_apartment():
    labels = np.tile(np.repeat([1, 2, 3], 25), (25, 1)).astype(np.int32)
    rooms = RoomMap(labels, np.zeros_like(labels, dtype=bool), 3)
    mask = np.zeros_like(labels, dtype=np.uint8)
    mask[:, 20:45] = 1
    groups, owner, _ = group_apartments(rooms, [], Scale(10), "en", stair_mask=mask)
    assert [group.room_ids for group in groups] == [(1,), (3,)]
    assert (owner[:, 20:50] == -1).all()
    assert groups[0].area_m2 == 5.0
    assert (rooms.labels[:, 25:50] == 2).all()


def test_fragmented_flight_needs_parallel_neighbor():
    complete, _ = _comb(0)
    fragmented = complete[2:7] + [54, 0, 54, 0, 0]
    assert detect_stairs(fragmented, Scale(40), [0])[1] == 0
    mask, count = detect_stairs(np.vstack((complete, fragmented)), Scale(40), [0])
    assert count == 2
    assert mask[125, 214] == 1


def test_comb_crossed_by_wall_is_not_a_flight():
    segments, _ = _comb(0)
    walls = np.zeros((320, 320), dtype=np.uint8)
    walls[:, 158:166] = 1  # a wall runs lengthwise through the middle of the treads
    mask, count = detect_stairs(segments, Scale(40), [0], shape=walls.shape, walls=walls)
    assert count == 0 and not mask.any()


def test_landing_allowance_stops_at_walls():
    segments, _ = _comb(0)
    walls = np.zeros((320, 320), dtype=np.uint8)
    walls[:, 128:136] = 1  # wall beside the flight (tread ends at x=136)
    walls[200:208, 136:] = 1  # wall across the landing below the flight
    mask, count = detect_stairs(segments, Scale(40), [0], shape=walls.shape, walls=walls)
    assert count == 1
    assert mask[150, 160] == 1  # on the flight
    assert mask[195, 160] == 1  # landing in front of the last tread
    assert mask[150, 126] == 0  # beyond the side wall, inside the side allowance
    assert mask[215, 160] == 0  # beyond the landing wall
