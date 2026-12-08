"""Pixel probes for glazed window frames labelled "Fenster" in example2 at 70 px/m (T21).

Each frame is drawn as a stack of parallel lines across the wall between two jamb boxes.
Rectangles cover the glazing from the outermost frame line to the opposite one.
"""

import cv2
import numpy as np

from lsd_plan.types import AnalysisResult, PlanImage

# name: (glazing x0, y0, x1, y1), jamb box centers
FENSTER_WINDOWS = {
    "A4 Zimmer 1": ((1783, 1763, 1867, 1805), ((1764, 1787), (1885, 1787))),
    "A4 Zimmer 2": ((2366, 1793, 2451, 1833), ((2348, 1815), (2469, 1816))),
    "A6 Zimmer 2": ((2912, 1762, 2997, 1802), ((2894, 1784), (3014, 1785))),
    "A7 Zimmer 2": ((3467, 1789, 3554, 1829), ((3450, 1813), (3572, 1808))),
    "A9 Zimmer 2": ((4585, 1786, 4669, 1824), ((4567, 1809), (4684, 1805))),
    "A11 Zimmer 2": ((5697, 1782, 5780, 1822), ((5679, 1806), (5798, 1806))),
}
PAPER_MIN_GRAY = 200
MAX_CHANGED_SHARE = 0.01
FLOOR_BAND = (2, 7)  # rows beyond the frame edge that belong to the room floor
MIN_FLOOR_SHARE = 0.9


def _render(result: AnalysisResult) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(result.colored_png, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def assert_window_paper_unchanged(plan: PlanImage, result: AnalysisResult, name: str) -> None:
    (x0, y0, x1, y1), jambs = FENSTER_WINDOWS[name]
    rgb = _render(result)
    boxes = [np.s_[y0:y1 + 1, x0:x1 + 1]] + [np.s_[y - 2:y + 3, x - 2:x + 3] for x, y in jambs]
    for box in boxes:
        paper = plan.gray[box] > PAPER_MIN_GRAY
        assert paper.any(), f"{name}: probe {box} has no paper"
        changed = (rgb[box] != plan.rgb[box]).any(axis=2)[paper]
        assert changed.mean() <= MAX_CHANGED_SHARE, \
            f"{name}: {changed.mean():.0%} of the window paper at {box} is painted"


def assert_floor_beside_window_painted(plan: PlanImage, result: AnalysisResult, name: str) -> None:
    (x0, y0, x1, y1), _ = FENSTER_WINDOWS[name]
    near, far = FLOOR_BAND
    for rows in (np.s_[y0 - far:y0 - near], np.s_[y1 + near + 1:y1 + far + 1]):
        box = (rows, np.s_[x0:x1 + 1])
        paper = plan.gray[box] > PAPER_MIN_GRAY
        share = float((result.owner[box][paper] >= 0).mean())
        assert share >= MIN_FLOOR_SHARE, f"{name}: only {share:.0%} of the floor at rows {rows} is painted"
