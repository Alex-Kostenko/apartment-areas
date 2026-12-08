"""Full-sheet OCR and spatial regression for the Oetlisbergstrasse drawing."""
from pathlib import Path
import shutil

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
