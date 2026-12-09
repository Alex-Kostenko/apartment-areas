"""The second run of a two-run stair is confirmed from the ink when its tread segments are lost (T19)."""
from __future__ import annotations

import numpy as np
import pytest

from lsd_plan.stair_partners import padded_box, partner_flights, tread_profile
from lsd_plan.stairs import detect_stairs
from lsd_plan.types import Scale

SCALE = Scale(40)
SHAPE = (320, 320)
ROWS = 80 + 12 * np.arange(10)  # tread lines of both runs, pitch 0.3 m from y = 2 m
FOUND = (136, 184)              # the run whose segments are detected, x in px (1.2 m wide)
PARTNER = (192, 240)            # the second run beside it, 0.2 m stringer between


def _segments() -> np.ndarray:
    count = len(ROWS)
    return np.column_stack((np.full(count, FOUND[0]), ROWS, np.full(count, FOUND[1]), ROWS,
                            np.ones(count))).astype(np.float64)


def _ink(partner_rows=ROWS, solid: bool = False) -> np.ndarray:
    ink = np.zeros(SHAPE, dtype=np.uint8)
    for row in ROWS:
        ink[row:row + 2, FOUND[0]:FOUND[1]] = 1
    for row in partner_rows:
        ink[row:row + 2, PARTNER[0]:PARTNER[1]] = 1
    ink[70:200, 214:216] = 1  # a dimension line drawn along the second run
    if solid:
        ink[ROWS[0]:ROWS[-1], PARTNER[0]:PARTNER[1]] = 1
    return ink


def test_two_run_stair_takes_the_second_run_and_its_landing_from_the_ink():
    mask, count = detect_stairs(_segments(), SCALE, [0], shape=SHAPE)
    assert count == 1 and mask[130, 216] == 0
    mask, count = detect_stairs(_segments(), SCALE, [0], shape=SHAPE, ink=_ink())
    assert count == 2
    assert mask[130, 220] == 1  # on the second run
    assert mask[220, 220] == 1  # its landing below the last tread


@pytest.mark.parametrize("ink", [np.zeros(SHAPE, dtype=np.uint8), _ink(solid=True), _ink(ROWS[::2])],
                         ids=["blank", "wall", "every other line"])
def test_no_second_run_without_repeated_tread_lines(ink):
    ink = ink | _ink(partner_rows=())
    mask, count = detect_stairs(_segments(), SCALE, [0], shape=SHAPE, ink=ink)
    assert count == 1 and mask[130, 220] == 0


def test_partner_rejected_by_the_placement_check():
    core = np.array([[3.4, 2.0], [4.6, 2.0], [4.6, 4.7], [3.4, 4.7]], dtype=np.float32)
    assert len(partner_flights([core], _ink(), SCALE)) == 1
    assert partner_flights([core], _ink(), SCALE, accept=lambda other: False) == []


def test_profile_and_box_do_not_change_their_inputs():
    core = np.array([[3.4, 2.0], [4.6, 2.0], [4.6, 4.7], [3.4, 4.7]], dtype=np.float32)
    ink = _ink()
    before = core.copy(), ink.copy()
    profile = tread_profile(core, ink, SCALE)
    box = padded_box(core)
    assert (profile >= 0.5).sum() >= 10
    np.testing.assert_allclose(box[0], [3.1, 0.5], atol=1e-6)
    np.testing.assert_allclose(box[2], [4.9, 6.2], atol=1e-6)
    np.testing.assert_array_equal(core, before[0])
    np.testing.assert_array_equal(ink, before[1])
