"""Pixel probes for the jambs of "Fenster" frames and the A1 floor beside its window (T23).

Coordinates are pixels of the 70 px/m render of example2. A jamb is a closed box inside an
outer outline with thin paper cells between the two; everything inside the outline is wall.
"""

import numpy as np

from lsd_plan.types import AnalysisResult, PlanImage
from tests.example2_window_probes import (FENSTER_WINDOWS, FENSTER_WING_POINTS, MAX_CHANGED_SHARE, PAPER_MIN_GRAY,
                                          assert_window_paper_unchanged, render_rgb)

# name: rectangles (x0, y0, x1, y1) inside the outer outline of each jamb, both ends.
JAMB_CELLS = {
    "A4 Zimmer 1 left": ((1751, 1773, 1782, 1800),),
    "A4 Zimmer 1 right": ((1868, 1773, 1906, 1801),),
    "A4 Zimmer 2 left": ((2327, 1801, 2365, 1829),),
    "A4 Zimmer 2 right": ((2452, 1801, 2490, 1829),),
    "A6 Zimmer 2 left": ((2881, 1770, 2911, 1798),),
    "A6 Zimmer 2 right": ((2998, 1771, 3035, 1798),),
    "A7 Zimmer 2 left": ((3437, 1799, 3466, 1826),),
    "A7 Zimmer 2 right": ((3556, 1798, 3592, 1826), (3593, 1798, 3601, 1804)),
    "A8 Zimmer 2 left": ((3998, 1766, 4030, 1793),),
    "A8 Zimmer 2 right": ((4118, 1766, 4154, 1792), (4155, 1766, 4162, 1771)),
    "A9 Zimmer 2 left": ((4554, 1794, 4584, 1819),),
    "A9 Zimmer 2 right": ((4670, 1794, 4709, 1817),),
    "A10 Zimmer 2 left": ((5111, 1764, 5142, 1793),),
    "A10 Zimmer 2 right": ((5231, 1763, 5266, 1793),),
    "A11 Zimmer 2 left": ((5666, 1791, 5696, 1816),),
    "A11 Zimmer 2 right": ((5781, 1790, 5819, 1819), (5820, 1790, 5827, 1795)),
}
# Diagonal frames in the left wing: thin jamb cells and the jamb boxes of the A1 window.
WING_JAMB_POINTS = {
    "A2 jamb cells (left wing)": ((1087, 1368), (1199, 1430), (1183, 1448), (1208, 1452)),
    "A1 jamb boxes (left wing)": ((752, 1077), (849, 1153)),
}
# A1 (apartment index 0) floor next to its diagonal "Fenster" window and along Zimmer 2 walls.
A1_FLOOR = {
    "A1 floor between the wall corner and the window": (722, 1059),
    "A1 floor under the window frame": (762, 1116),
    "A1 Zimmer 2 floor along the Zimmer 1 wall": (653, 1398),
}
A1_INDEX = 0
PATCH = 2
FENSTER_PAPER = [*FENSTER_WINDOWS, *FENSTER_WING_POINTS, *JAMB_CELLS, *WING_JAMB_POINTS]


def _assert_unchanged(plan: PlanImage, rgb: np.ndarray, name: str, box: tuple) -> None:
    paper = plan.gray[box] > PAPER_MIN_GRAY
    assert paper.any(), f"{name}: probe {box} has no paper"
    changed = (rgb[box] != plan.rgb[box]).any(axis=2)[paper]
    assert changed.mean() <= MAX_CHANGED_SHARE, \
        f"{name}: {changed.mean():.0%} of the jamb paper at {box} is painted"


def assert_fenster_paper_unchanged(plan: PlanImage, result: AnalysisResult, name: str) -> None:
    """Glazing of a frame (T21) or the cells of a jamb (T23) keep the original paper."""
    if name not in JAMB_CELLS and name not in WING_JAMB_POINTS:
        assert_window_paper_unchanged(plan, result, name)
        return
    rgb = render_rgb(result)
    if name in WING_JAMB_POINTS:
        boxes = [np.s_[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1] for x, y in WING_JAMB_POINTS[name]]
    else:
        boxes = [np.s_[y0:y1 + 1, x0:x1 + 1] for x0, y0, x1, y1 in JAMB_CELLS[name]]
    for box in boxes:
        _assert_unchanged(plan, rgb, name, box)


def assert_a1_floor_painted(plan: PlanImage, result: AnalysisResult, name: str) -> None:
    x, y = A1_FLOOR[name]
    patch = np.s_[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1]
    assert (plan.gray[patch] > 128).all(), f"{name}: probe touches ink"
    assert (result.owner[patch] == A1_INDEX).all(), f"{name}: floor at {(x, y)} is not painted A1"
