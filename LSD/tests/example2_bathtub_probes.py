"""Pixel probes for bathtubs in example2 at 70 px/m (T24).

A bathtub is drawn as an outer rim and an inner basin line, often set against the
bathroom wall. The paper between the rim lines belongs to the flat like the basin;
the core of the room wall beside the tub stays white.
"""

import cv2
import numpy as np

from lsd_plan.types import AnalysisResult, PlanImage

# Paper between the rim lines (3x3 patch centers), white up to 1387847.
BATHTUB_RIMS = {
    "A1 rim (left wing)": (1014, 994),
    "A2 rim upper (left wing)": (1262, 1205),
    "A2 rim lower (left wing)": (1288, 1239),
    "A4 rim": (2259, 1987),
    "A5 rim": (2354, 1603),
    "A7 rim": (3454, 1587),
    "A8 rim": (4235, 1586),
    "A10 rim": (5346, 1574),
    "A14 rim upper (right wing)": (7693, 1301),
    "A14 rim end (right wing)": (7642, 1278),
}
# Wall cores beside the tubs (3x3 patch centers).
BATHTUB_WALLS = {
    "A1 wing wall (left wing)": (974, 961),
    "A1 end wall (left wing)": (949, 1028),
    "A2 wing wall (left wing)": (1307, 1239),
    "A3 end wall": (2027, 1654),
    "A4 side wall": (2209, 1959),
    "A5 kitchen wall": (2403, 1590),
    "A6 side wall": (3070, 1526),
    "A7 side wall": (3507, 1585),
    "A8 side wall": (4183, 1586),
    "A9 side wall": (4625, 1604),
    "A10 side wall": (5293, 1574),
    "A10 end wall": (5329, 1643),
    "A11 side wall": (5743, 1577),
    "A12 side wall": (6651, 1577),
    "A13 side wall": (7078, 1577),
    "A14 side wall (right wing)": (7661, 1340),
    "A15 side wall (right wing)": (7954, 1019),
}
PAPER_MIN_GRAY = 200
INK_MAX_GRAY = 128
INK_REACH = 6  # rim lines around a rim probe


def _patch(xy: tuple[int, int], radius: int = 1) -> tuple[slice, slice]:
    x, y = xy
    return np.s_[y - radius:y + radius + 1, x - radius:x + radius + 1]


def _render(result: AnalysisResult) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(result.colored_png, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _flat_index(name: str) -> int:
    return int(name.split()[0][1:]) - 1  # Geometric west-to-east order in this drawing.


def assert_rim_painted(plan: PlanImage, result: AnalysisResult, name: str) -> None:
    """Rim paper is owned by the flat and tinted; the rim ink around it stays dark."""
    patch = _patch(BATHTUB_RIMS[name])
    assert (plan.gray[patch] > PAPER_MIN_GRAY).all(), f"{name}: probe touches ink"
    assert (result.owner[patch] == _flat_index(name)).all(), f"{name}: rim paper not filled"
    rgb = _render(result)
    assert (rgb[patch] != plan.rgb[patch]).any(axis=2).all(), f"{name}: rim paper rendered white"
    near = _patch(BATHTUB_RIMS[name], INK_REACH)
    ink = plan.gray[near] < INK_MAX_GRAY
    assert ink.any(), f"{name}: no rim line near the probe"
    assert (rgb[near][ink] <= plan.rgb[near][ink]).all(), f"{name}: rim ink lightened"
    assert (cv2.cvtColor(rgb[near], cv2.COLOR_RGB2GRAY)[ink] < INK_MAX_GRAY).all(), f"{name}: rim ink faded"


def assert_wall_core_unpainted(plan: PlanImage, result: AnalysisResult, name: str) -> None:
    patch = _patch(BATHTUB_WALLS[name])
    assert (plan.gray[patch] > PAPER_MIN_GRAY).all(), f"{name}: probe touches ink"
    assert (result.owner[patch] < 0).all(), f"{name}: wall core painted"
    assert (_render(result)[patch] == plan.rgb[patch]).all(), f"{name}: wall core tinted"
