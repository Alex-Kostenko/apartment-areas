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
