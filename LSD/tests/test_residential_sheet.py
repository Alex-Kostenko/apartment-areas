"""Full-sheet OCR and spatial regression for the Oetlisbergstrasse drawing."""
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest

from lsd_plan.options import AnalyzeOptions
from lsd_plan.pipeline import analyze_path

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "example1_input.pdf"


@pytest.mark.skipif(not SAMPLE.exists() or not shutil.which("tesseract"), reason="sample or OCR unavailable")
def test_full_sheet_keeps_four_apartments_per_residential_floor():
    result = analyze_path(str(SAMPLE), AnalyzeOptions(ocr=True))
    assert [a.id for a in result.apartments] == [
        f"{floor}-A{i}" for floor in ("EG", "OG", "DG") for i in range(1, 5)
    ]
    assert all(panel["words"] > 0 and panel["living"] >= 4 and panel["kitchen"] >= 2
               for panel in result.extra["residential_panels"])
    height, width = result.owner.shape
    def owner(x, y):
        return result.owner[int(y * height), int(x * width)]
    for i, (x, y) in enumerate([(370, 532), (570, 440), (930, 447), (1180, 363)], 8):
        assert owner(0.42 + 0.408 * x / 1460, 0.514 + 0.457 * y / 780) == i
    for x, y in [(200, 150), (291, 300), (459, 369), (620, 552)]:
        assert owner(0.42 + 0.408 * x / 1460, 0.514 + 0.457 * y / 780) == -1
    assert owner(0.19, 0.20) == -1  # Basement rooms are outside the residential panels.
    for x, y in ((128, 950), (140, 1000), (170, 970), (220, 1010)):
        assert result.owner[2165 + y, 310 + x] == 0
    assert result.owner[2165 + 913, 310 + 180] == -1  # Wall above the bathroom.
    assert any(4.5 <= room.area_m2 <= 5 for room in result.apartments[0].room_areas)
    assert result.owner[911, 6920] == 7  # OG-A4 bathtub basin.
    assert result.owner[950, 6930] == 7
    assert result.owner[910, 6949] == -1  # Adjacent facade.
    assert result.owner[945, 6775] == 7  # Small fixture beside the tub.
    assert result.owner[945, 6762] == -1  # Hatched partition beside the fixture.
    for index, x, y, wall_x, outside_y in (
        (5, 5200, 1480, 5218, 1540),
        (7, 6650, 1275, 6674, 1330),
        (1, 1556, 3410, 1577, 3470),
        (3, 3010, 3200, 3031, 3255),
        (10, 6190, 3035, None, 3049),
    ):
        assert result.owner[y, x] == index
        if wall_x is not None:
            assert result.owner[y, wall_x] == -1
        if outside_y is not None:
            assert result.owner[outside_y, x] == -1
    for x, y in ((5478, 2900), (5480, 3138), (5482, 3320)):
        assert result.owner[y, x] == 9  # DG-A2 along the boundary.
        assert result.owner[y, 5508] == -1  # Party wall or terrace edge.
    assert result.owner[2900, 5530] == 10  # Adjacent DG-A3.
    # Each apartment has a checked interior strip or doorway on this sheet.
    for index, (x, y) in enumerate((
        (1095, 3181), (1580, 3056), (2543, 2963), (3029, 2838),
        (4333, 1215), (5048, 1058), (6193, 1040), (6674, 875),
        (4358, 3160), (5100, 2957), (5810, 2942), (6368, 3132),
    )):
        assert result.owner[y, x] == index, (index, x, y)
    assert result.owner[3064, 1224] == 0  # EG-A1 upper bathroom square.
    assert result.owner[3111, 1224] == 0  # EG-A1 lower bathroom square.
    assert result.owner[3111, 1240] == -1  # Hatched partition beside both squares.
    assert result.owner[2901, 5099] == 9
    assert result.owner[2806, 5927] == 10
    assert result.owner[2713, 6550] == 11
    assert result.owner[3133, 6722] == 11
    assert result.owner[2900, 5090] == -1  # Bathroom partition.
    assert result.owner[3153, 6715] == -1  # Terrace side of the threshold.
    overlay = cv2.imdecode(np.frombuffer(result.colored_png, dtype=np.uint8), cv2.IMREAD_COLOR)
    for x, y in ((1095, 3181), (1580, 3056), (3029, 2838), (5793, 988), (4521, 1157)):
        assert overlay[y, x].min() >= 235, (x, y)
    assert overlay[3165, 1095].min() < 220  # Apartment fill beside the opening.
    for x, y in ((964, 3039), (1323, 2933), (2420, 2826), (2778, 2721),
                 (4606, 1107), (4965, 1002), (6059, 899), (6420, 794)):
        assert overlay[y, x].min() >= 235, (x, y)
    assert overlay[3012, 5178].min() >= 235  # DG-A2 opening inside the frame.
    for x, y in ((5144, 3020), (5221, 3055), (1047, 3095)):
        assert overlay[y, x].min() < 220, (x, y)  # No white extension into the hall.
