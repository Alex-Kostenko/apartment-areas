"""Synthetic checks for seal release and the banded glass strip fit (T23)."""
from __future__ import annotations

import math

import numpy as np

from lsd_plan.glazing_strip import fit_strip
from lsd_plan.seal_barriers import release_enclosed_seals
from lsd_plan.types import Scale

SCALE = Scale(70)


def _room_with_seal() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labels = np.zeros((60, 60), np.int32)
    labels[10:50, 10:50] = 1
    seals = np.zeros_like(labels, dtype=bool)
    seals[10:25, 10:30] = True            # a sealed corner of room 1
    labels[seals] = 0
    ink = np.zeros_like(labels, np.uint8)
    ink[10:25, 20:22] = 1                 # a line boxes the left part of the seal in
    ink[24:26, 10:22] = 1
    return labels, seals.copy(), seals, ink


def test_enclosed_seal_floor_rejoins_its_room_and_boxed_cells_leave_the_exterior():
    labels, exterior, seals, ink = _room_with_seal()
    new_labels, new_exterior = release_enclosed_seals(labels, exterior, seals, ink, SCALE)
    assert not new_exterior.any()
    assert (new_labels[12:20, 24:29] == 1).all(), "floor beside the line joins the room"
    assert (new_labels[12:20, 11:18] == 0).all(), "the boxed-in cell stays unassigned"
    assert (labels[12:20, 24:29] == 0).all(), "inputs are left untouched"


def test_seal_touching_the_remaining_exterior_stays_outside():
    labels, exterior, seals, ink = _room_with_seal()
    exterior[0:10, 10:30] = True          # open sky above the seal
    new_labels, new_exterior = release_enclosed_seals(labels, exterior, seals, ink, SCALE)
    assert (new_exterior == exterior).all()
    assert (new_labels == labels).all()


def _l_strip(foot: int) -> np.ndarray:
    ys, xs = np.mgrid[0:12, 0:90]
    band = np.column_stack((xs.ravel(), ys.ravel()))
    fy, fx = np.mgrid[12:12 + foot, 60:90]
    return np.vstack((band, np.column_stack((fx.ravel(), fy.ravel())))) + 100


def test_l_shaped_glass_strip_fits_its_main_band():
    points = _l_strip(14)
    strip = fit_strip(points, len(points), SCALE, (0.0, math.pi / 2))
    assert strip is not None
    assert 2 * strip.half_depth <= 13, "depth follows the band, not the foot"
    assert abs(strip.center[1] - 105.5) <= 1.5


def test_strip_with_a_foot_wider_than_the_band_is_rejected():
    points = _l_strip(40)
    assert fit_strip(points, len(points), SCALE, (0.0, math.pi / 2)) is None
