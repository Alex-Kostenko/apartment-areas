"""Example 2 room corners and wall crossings at 70 px/m (T25).

Corners: 5x5 floor patches where a door chord or an exterior seal cut a wedge off the room.
Walls: segments from the floor across a wall; paper between its first and last line is wall.
Outside: 5x5 patches beyond a facade wall line.
"""
from __future__ import annotations

import numpy as np

from lsd_plan.types import AnalysisResult, PlanImage

PAPER_MIN_GRAY = 128
WALL_PAPER_MIN_GRAY = 200

CUT_CORNERS = {
    "A2 kitchen corner at the wing facade": ("A2", (1540, 1212)),
    "A2 room apex at the A2/A3 joint": ("A2", (1775, 1400)),
    "A10 Zimmer 1 corner beside the bay": ("A10", (5362, 2110)),
    "A10 bay corner": ("A10", (5638, 2214)),
    "A10 Zimmer 2 corner": ("A10", (5116, 2102)),
}
# name: (segment start, segment end), the start on the floor
WALL_CROSSINGS = {
    "A2/A3 joint wall": ((1694, 1494), (1721, 1521)),
    "A2/A3 joint wall lower": ((1594, 1614), (1621, 1641)),
    "A1 hatched facade (left wing)": ((831, 624), (855, 594)),
    "A1 hatched facade south-west (left wing)": ((391, 937), (363, 915)),
    "A1 Zimmer 1 facade return": ((257, 1111), (240, 1131)),
    "A1 Zimmer 1 facade return lower": ((268, 1117), (249, 1140)),

    "A13 bay facade cavity": ((7600, 2112), (7600, 2143)),
    "A11 bay facade cavity": ((5990, 2114), (5990, 2153)),
}
OUTSIDE = {
    "A13 bay outer corner": (7585, 2170),
    "A11 strip below the bay facade": (5990, 2157),
}


def _flat_index(flat: str) -> int:
    return int(flat[1:]) - 1  # Geometric west-to-east order in this drawing.


def assert_corner_filled(plan: PlanImage, result: AnalysisResult, name: str) -> None:
    flat, (x, y) = CUT_CORNERS[name]
    patch = np.s_[y - 2:y + 3, x - 2:x + 3]
    assert (plan.gray[patch] > PAPER_MIN_GRAY).all(), f"{name}: probe touches ink"
    assert (result.owner[patch] == _flat_index(flat)).all(), f"{name}: room corner not filled"


def _segment(start: tuple[int, int], end: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    steps = int(np.ceil(np.hypot(end[0] - start[0], end[1] - start[1]))) + 1
    xs = np.rint(np.linspace(start[0], end[0], steps)).astype(int)
    ys = np.rint(np.linspace(start[1], end[1], steps)).astype(int)
    return xs, ys


def assert_wall_unpainted(plan: PlanImage, result: AnalysisResult, name: str) -> None:
    xs, ys = _segment(*WALL_CROSSINGS[name])
    gray, owner = plan.gray[ys, xs], result.owner[ys, xs]
    assert owner[0] >= 0, f"{name}: floor before the wall not filled"
    ink = np.flatnonzero(gray < PAPER_MIN_GRAY)
    assert ink.size >= 2, f"{name}: segment does not cross a wall"
    inside = np.s_[ink[0]:ink[-1] + 1]
    paper = gray[inside] > WALL_PAPER_MIN_GRAY
    assert paper.any(), f"{name}: no paper between the wall lines"
    painted = int((owner[inside][paper] >= 0).sum())
    assert painted == 0, f"{name}: {painted} paper px inside the wall painted"


def assert_outside_unpainted(plan: PlanImage, result: AnalysisResult, name: str) -> None:
    x, y = OUTSIDE[name]
    patch = np.s_[y - 2:y + 3, x - 2:x + 3]
    assert (plan.gray[patch] > PAPER_MIN_GRAY).any(), f"{name}: probe is only ink"
    assert (result.owner[patch] < 0).all(), f"{name}: outside the wall line painted"
