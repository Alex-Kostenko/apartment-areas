"""Regressions on the modern drawing samples/example1_input.pdf (coordinates are pixels of the region render).
Slow: two pipeline runs."""
from __future__ import annotations

from pathlib import Path

import pytest

from lsd_plan.options import AnalyzeOptions, parse_region
from lsd_plan.pipeline import analyze_path

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "example1_input.pdf"
pytestmark = pytest.mark.skipif(not SAMPLE.exists(), reason="sample PDF missing")
REGIONS = {1: "0.45,0.055,0.40,0.415", 2: "0.452,0.527,0.40,0.41"}
_cache = {}


def _owner(plan: int):
    if plan not in _cache:
        res = analyze_path(str(SAMPLE), AnalyzeOptions(ocr=False, region=parse_region(REGIONS[plan])))
        _cache[plan] = res.owner
    return _cache[plan]


def _filled(owner, x, y, r=2):
    return bool((owner[y - r:y + r + 1, x - r:x + r + 1] >= 0).all())


COUNTERS = {"A1 counter top": (672, 740), "A1 counter mid": (672, 800), "A1 counter low": (672, 840),
            "A2 counter top": (912, 625), "A2 counter mid": (912, 700), "A2 counter low": (912, 740)}
HALL = {"strip by door": (600, 875), "strip by stairs": (650, 885), "door swing": (545, 930)}
NICHES = {"kitchen niche": (635, 830), "wc gard": (684, 1012)}
# Plan 2, kitchen A2 by the stairs: worktop with stove along the left wall (T12).
KITCHEN2 = {
    "A2 counter above stove": (918, 652), "A2 stove": (908, 684),
    "A2 counter below stove": (918, 722), "A2 counter beside stove": (935, 722),
    "right counter above stove": (2370, 447), "right stove": (2370, 467),
    "right counter below stove": (2370, 505), "right counter lower cell": (2370, 595),
    "middle kitchen stove": (2086, 490),
}
# Plan 2, terrace above kitchen A2 (beyond the exterior wall): not painted (T13).
TERRACES2 = {
    "terrace above A2 kitchen": (1020, 570),
    "upper left terrace": (200, 665),
    "upper middle terrace": (1700, 450),
    "upper right terrace": (2550, 350),
    "lower left terrace": (180, 1340),
    "lower middle-left terrace": (1100, 1260),
    "lower middle-right terrace": (1700, 1120),
    "lower right terrace": (2510, 1070),
    "outside left terrace return": (540, 1400),
}
# Treppenhaus/Geschosspodest below the flight in both plans: shared, never painted (T19).
LANDINGS = {(1, "plan 1 left"): (750, 847), (1, "plan 1 right"): (2233, 633),
            (2, "plan 2 left"): (783, 783), (2, "plan 2 right"): (2233, 570)}
# Plan 1, paper between the bathtub rim lines in BAD/WC: filled (T24).
BATHTUB_RIMS1 = {"left Bad/WC tub rim": ((1567, 748), 2), "right Bad/WC tub rim": ((2912, 738), 1)}


@pytest.mark.parametrize("name", list(COUNTERS))
def test_example1_counters_filled(name):
    assert _filled(_owner(1), *COUNTERS[name]), f"plan 1 {name}: not filled"


@pytest.mark.parametrize("name", list(HALL))
def test_example1_hall_filled(name):
    assert _filled(_owner(1), *HALL[name]), f"plan 1 hall {name}: not filled"


@pytest.mark.parametrize("xy", [(400, 790), (440, 840), (360, 870)])
def test_example1_bathroom_filled(xy):
    assert _filled(_owner(2), *xy), f"plan 2 Bad/WC at {xy}: not filled"


@pytest.mark.parametrize("name", list(NICHES))
def test_example1_niches_filled(name):
    assert _filled(_owner(2), *NICHES[name]), f"plan 2 {name}: not filled"


@pytest.mark.parametrize("name", list(KITCHEN2))
def test_example1_plan2_kitchen_counter_filled(name):
    assert _filled(_owner(2), *KITCHEN2[name]), f"plan 2 {name}: not filled"


@pytest.mark.parametrize("xy", [(895, 652), (2343, 505), (1080, 727)])
def test_example1_plan2_kitchen_walls_unpainted(xy):
    x, y = xy
    assert (_owner(2)[y - 2:y + 3, x - 2:x + 3] < 0).all()


@pytest.mark.parametrize("name", list(TERRACES2))
def test_example1_plan2_terrace_unpainted(name):
    x, y = TERRACES2[name]
    assert not (_owner(2)[y - 2:y + 3, x - 2:x + 3] >= 0).any(), f"plan 2 {name}: painted"


@pytest.mark.parametrize("key", list(LANDINGS))
def test_example1_landings_unpainted(key):
    x, y = LANDINGS[key]
    assert not (_owner(key[0])[y - 2:y + 3, x - 2:x + 3] >= 0).any(), f"{key[1]} landing: painted"


@pytest.mark.parametrize("name", list(BATHTUB_RIMS1))
def test_example1_bathtub_rims_filled(name):
    (x, y), radius = BATHTUB_RIMS1[name]
    assert _filled(_owner(1), x, y, radius), f"plan 1 {name}: not filled"


def test_wide_red_roof_plan_has_four_apartments_and_clear_shared_areas():
    result = analyze_path(str(SAMPLE), AnalyzeOptions(
        ocr=True, region=parse_region("0.420,0.514,0.408,0.457"),
    ))
    assert len(result.apartments) == 4
    private = [
        [(446, 879), (917, 1299), (816, 789)],
        [(1611, 769), (1413, 1075), (1217, 782)],
        [(1884, 647), (2305, 1092), (2280, 562)],
        [(3098, 584), (2925, 887), (2702, 550)],
    ]
    for index, points in enumerate(private):
        for x, y in points:
            assert result.owner[y, x] == index
    shared_and_outside = [
        (496, 366), (496, 730), (721, 733), (739, 733), (1413, 618),
        (1884, 537), (2826, 415), (496, 1439), (1537, 1348), (2008, 1219),
        (2900, 1133), (1078, 855), (2516, 635), (1041, 894), (1138, 901),
        (2479, 696), (1787, 855),
    ]
    for x, y in shared_and_outside:
        assert result.owner[y, x] == -1, f"unexpected fill at ({x}, {y})"
