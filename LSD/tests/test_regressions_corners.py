"""T25 on samples/example2_input.pdf: room corners are filled, the fill stays inside the wall lines.

Uses the shared example2 runs (OCR off and on) from conftest.
"""
from __future__ import annotations

import pytest

from tests.example2_corner_probes import (CUT_CORNERS, OUTSIDE, WALL_CROSSINGS, assert_corner_filled,
                                          assert_outside_unpainted, assert_wall_unpainted)


@pytest.mark.parametrize("name", list(CUT_CORNERS))
def test_room_corners_filled(service_run, name):
    assert_corner_filled(*service_run, name)


@pytest.mark.parametrize("name", list(WALL_CROSSINGS))
def test_wall_paper_between_lines_unpainted(service_run, name):
    assert_wall_unpainted(*service_run, name)


@pytest.mark.parametrize("name", list(OUTSIDE))
def test_fill_stays_inside_the_facade(service_run, name):
    assert_outside_unpainted(*service_run, name)


@pytest.mark.parametrize(("wall", "floor"), [
    ((269, 1131), (257, 1111)),
    ((4935, 2148), (4955, 2160)),
    ((4937, 2245), (4955, 2160)),
    ((7368, 1368), (7370, 1410)),
    ((7386, 1354), (7400, 1360)),
    ((6036, 2242), (6050, 2170)),
])
def test_facade_joint_paper_stays_unpainted(service_run, wall, floor):
    plan, result = service_run
    wx, wy = wall
    fx, fy = floor
    assert plan.gray[wy, wx] > 200 and plan.gray[fy, fx] > 200
    assert result.owner[wy, wx] == -1
    assert result.owner[fy, fx] >= 0
