"""Pixel probes for drain boards in example2 at 70 px/m."""

import cv2
import numpy as np

from lsd_plan.types import AnalysisResult, PlanImage

HATCHED_CELLS = {
    "A1 (left wing)": (1000, 889),
    "A2 (left wing)": (1373, 1205),
    "A3": (1955, 1510),
    "A4": (2178, 2030),
    "A5": (2426, 1512),
    "A6": (3040, 1510),
    "A7": (3538, 1507),
    "A8": (4154, 1505),
    "A9": (4650, 1504),
    "A10": (5265, 1499),
    "A11": (5761, 1499),
    "A12": (6610, 1502),
    "A13": (7106, 1498),
    "A14 (right wing)": (7584, 1312),
    "A15 (right wing)": (7918, 949),
    "A15 (right wing, upper end)": (7918, 937),
}



def assert_drain_render(plan: PlanImage, result: AnalysisResult) -> None:
    image = cv2.imdecode(np.frombuffer(result.colored_png, np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    for name, (x, y) in HATCHED_CELLS.items():
        if name.endswith("upper end)"):
            continue  # The original probe straddles the end of the hatch.
        window = np.s_[y - 6:y + 7, x - 6:x + 7]
        gray = plan.gray[window]
        changed = (rgb[window] != plan.rgb[window]).any(axis=2)
        assert (gray < 128).sum() >= 5, f"{name}: probe misses ink"
        assert not changed[gray < 128].any(), f"{name}: hatch strokes changed"
        assert changed[gray > 200].mean() >= 0.9, f"{name}: paper stayed white"
