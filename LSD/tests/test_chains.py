"""Fixture lines beside partitions are not walls; small rooms cut off by a fixture line join their room."""
from __future__ import annotations

import numpy as np

from lsd_plan.chains import drop_fixture_bands, narrow_chain
from lsd_plan.adjacency import attach_line_split
from lsd_plan.grouping import Boundary, split_oversized
from lsd_plan.types import Scale, WallBand

SCALE = Scale(70)


def test_lopsided_chain_keeps_only_the_thin_wall():
    # lines 0 (v=0), 1 (v=7) form a 0.1 m partition; line 2 (v=30) is a bathtub edge
    comp = [(0, 1, 0.0, 180.0, 0.0, 7.0), (1, 2, 120.0, 180.0, 7.0, 30.0)]
    assert narrow_chain(comp, SCALE) == [comp[0]]


def test_chain_with_shorter_thin_pair_stays_whole():
    # a stair stringer (short) beside a real hollow wall (long) is not a fixture
    comp = [(0, 1, 0.0, 130.0, 0.0, 12.0), (1, 2, 30.0, 90.0, 12.0, 17.0)]
    assert narrow_chain(comp, SCALE) == comp


def _band(x0, x1, y0, y1, kind):
    polygon = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return WallBand(polygon, angle=np.pi / 2, length_px=float(y1 - y0), thickness_px=float(x1 - x0), kind=kind)


def test_wide_band_against_longer_partition_is_dropped():
    wall = _band(10, 18, 0, 200, "partition")
    fixture = _band(0, 12, 40, 160, "structural")
    hollow = _band(40, 60, 0, 200, "structural")
    assert drop_fixture_bands([wall, fixture, hollow]) == [wall, hollow]


def test_wide_band_longer_than_partition_is_kept():
    stringer = _band(10, 18, 40, 120, "partition")
    wall = _band(0, 12, 0, 200, "structural")
    assert drop_fixture_bands([stringer, wall]) == [stringer, wall]


def test_room_cut_off_by_single_line_joins_its_group():
    labels = np.zeros((60, 60), dtype=np.int32)
    labels[5:25, 5:55] = 1   # cut-off piece, no door
    labels[28:55, 5:55] = 2  # room with a door, grouped; 3 px line (0.04 m) between
    groups = attach_line_split([((2,), False)], {1, 2}, labels, SCALE)
    assert groups == [((1, 2), False)]
    thick = labels.copy()
    thick[25:35] = 0
    thick[35:55, 5:55] = 2
    assert attach_line_split([((2,), False)], {1, 2}, thick, SCALE) == [((2,), False)]


def test_split_uses_wall_contact_for_door_less_parts():
    areas = {1: 70.0, 2: 70.0, 3: 5.0}
    bounds = {(1, 2): Boundary(1.0, 0.25), (2, 3): Boundary(2.0, 0.1)}
    graph = {1: {2}, 2: {1}, 3: set()}   # room 3 was attached by wall contact only
    parts = split_oversized([((1, 2, 3), False)], areas, bounds, graph)
    assert sorted(p[0] for p in parts) == [(1,), (2, 3)]


def test_small_closed_band_ring_is_a_bathtub_rim():
    from lsd_plan.chains import drop_fixture_rings
    tub = [_band(0, 7, 0, 56, "partition"), _band(126, 133, 0, 56, "partition"),
           _band(0, 133, 0, 7, "partition"), _band(0, 133, 49, 56, "partition")]
    long_wall = _band(200, 208, 0, 300, "partition")
    assert drop_fixture_rings(tub + [long_wall], (320, 320), SCALE) == [long_wall]
    big = [_band(0, 7, 0, 300, "partition"), _band(293, 300, 0, 300, "partition"),
           _band(0, 300, 0, 7, "partition"), _band(0, 300, 293, 300, "partition")]
    assert drop_fixture_rings(big, (320, 320), SCALE) == big
