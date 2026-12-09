"""Example2 (70 px/m render): inferred thresholds behind perpendicular wall crossings must not stay white."""
from __future__ import annotations

import numpy as np
import pytest

from tests.example2_window_probes import PAPER_MIN_GRAY, render_rgb

# Centres of three false white lines: the floor there belongs to its flat and must be tinted.
FALSE_WHITE_LINES = {
    "A2 hall (523, 817)": (523, 817),
    "A4 (2291, 2049)": (2291, 2049),
    "A12 (6448, 1749)": (6448, 1749),
}
HALF = 3  # 7x7 patch


@pytest.mark.parametrize("name", list(FALSE_WHITE_LINES))
def test_false_white_threshold_is_painted(run, ocr_result, name):
    plan, _ = run
    x, y = FALSE_WHITE_LINES[name]
    box = np.s_[y - HALF:y + HALF + 1, x - HALF:x + HALF + 1]
    bright = plan.gray[box] > PAPER_MIN_GRAY
    assert bright.any(), f"{name}: probe has no bright source pixel"
    painted = (render_rgb(ocr_result)[box] != plan.rgb[box]).any(axis=2)
    unpainted = bright & ~painted
    assert not unpainted.any(), f"{name}: {int(unpainted.sum())} bright pixels left white"
