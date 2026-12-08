"""Регресії на реальному скані samples/example2_input.pdf (координати — пікселі рендера 70 px/м, 8860x2461).
Повільний: один прогін пайплайна (~20 с) на модуль."""
from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from lsd_plan.messages import msg
from lsd_plan.options import AnalyzeOptions
from lsd_plan.pipeline import analyze_path
from lsd_plan.plan_io import load_plan

from tests.example2_drain_probes import HATCHED_CELLS, assert_drain_render
from tests.example2_geometry import PAD, edge_alignment
from tests.example2_landing_probes import LANDINGS
from tests.example2_service_probes import (
    BATHROOM_FLOORS, SERVICE_FLOORS, SERVICE_GAPS, STAIRWALL_STRIPS, STAIRWELL_CLEAR, WINDOW_NICHES,
)
from tests.example2_jamb_probes import A1_FLOOR, FENSTER_PAPER, assert_a1_floor_painted, assert_fenster_paper_unchanged
from tests.example2_window_probes import FENSTER_WINDOWS, assert_floor_beside_window_painted

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "example2_input.pdf"
pytestmark = pytest.mark.skipif(not SAMPLE.exists(), reason="sample PDF missing")

# Області для перевірки «краї заливки йдуть уздовж стін»: (x0, y0, x1, y1)
ROIS = {
    "main A3": ((1850, 1350, 2300, 1750), "main"),
    "left wing": ((600, 700, 1700, 1700), "wing"),
    "right wing": ((7400, 500, 8800, 1800), "wing"),
}
# Кухонні столи вздовж стіни (A3), центри комірок
COUNTER_CELLS = [(1940, 1435), (1940, 1555), (1940, 1595), (1940, 1635)]
# Комірки кухонного ряду (мийка, стільниця) в інших секціях і крилах (T14), центри комірок
KITCHEN_CELLS = {
    "A2 sink (left wing)": (1395, 1168),
    "A6 plain counter cell": (3038, 1569),
    "A8 counter top": (4148, 1440),
    "A8 sink": (4153, 1478),
    "A10 sink": (5263, 1448),
    "A11 counter top": (5761, 1455),
    "A11 counter low": (5758, 1572),
    "A13 sink": (7109, 1455),
}
# Перетини подвійних перегородок: центр, напрямок поперек, напівдовжина
PARTITION_CROSSINGS = {
    "A3 counter|bath": ((1966, 1550), (1.0, 0.0), 14),
    "A5 kitchen|bath": ((2403, 1445), (1.0, 0.0), 17),
    "A12 kitchen|bath": ((6648, 1440), (1.0, 0.0), 16),
    "A13 kitchen|bath": ((7078, 1440), (1.0, 0.0), 16),
    "A14 kitchen|bath": ((7562, 1253), (1 / math.sqrt(2), -1 / math.sqrt(2)), 16),
    "A14 diagonal": ((7962, 1542), (1 / math.sqrt(2), -1 / math.sqrt(2)), 14),
}


@pytest.fixture(scope="module")
def run():
    plan = load_plan(str(SAMPLE))
    res = analyze_path(str(SAMPLE), AnalyzeOptions(ocr=False))
    return plan, res


@pytest.mark.parametrize("name", list(ROIS))
def test_fill_edges_follow_wall_angles(run, name):
    plan, res = run
    (x0, y0, x1, y1), kind = ROIS[name]
    wings = [a for a in res.extra.get("angles_deg", []) if 10 <= abs(a) % 90 <= 80]
    angles = [0.0] if kind == "main" else wings
    assert angles, "no wing angle detected"
    share = edge_alignment(res.owner[y0 - PAD:y1 + PAD, x0 - PAD:x1 + PAD] >= 0, angles)
    assert share >= 0.9, f"{name}: only {share:.0%} of fill edges follow walls (rounded/stepped corners)"


@pytest.mark.parametrize("xy", COUNTER_CELLS)
def test_example2_counter_cells_filled(run, xy):
    _, res = run
    x, y = xy
    assert (res.owner[y - 1:y + 2, x - 1:x + 2] >= 0).all(), f"counter cell at {xy} not filled"


@pytest.mark.parametrize("name", list(PARTITION_CROSSINGS))
def test_example2_partitions_white(run, name):
    plan, res = run
    (cx, cy), (dx, dy), half = PARTITION_CROSSINGS[name]
    run_len = best = 0
    for t in range(-half, half + 1):
        x, y = int(round(cx + dx * t)), int(round(cy + dy * t))
        white = res.owner[y, x] < 0 and plan.gray[y, x] > 128
        run_len = run_len + 1 if white else 0
        best = max(best, run_len)
    assert best >= 2, f"{name}: partition interior is painted"


@pytest.mark.parametrize("name", list(KITCHEN_CELLS))
def test_kitchen_cells_filled(run, name):
    _, res = run
    x, y = KITCHEN_CELLS[name]
    assert (res.owner[y - 2:y + 3, x - 2:x + 3] >= 0).all(), f"{name}: kitchen cell not filled"


@pytest.fixture(scope="module")
def ocr_result():
    if shutil.which("tesseract") is None:
        pytest.skip("tesseract missing")
    return analyze_path(str(SAMPLE), AnalyzeOptions(ocr=True))


def test_full_resolution_ocr_keeps_the_old_scan_out_of_caption_mode(ocr_result):
    """Readable B.F. captions on a few rooms must not switch the old scan to caption-driven grouping."""
    res = ocr_result
    areas = sorted(a.area_m2 for a in res.apartments)
    assert len(areas) == 15, areas
    assert areas[0] >= 40, f"a room was split off as a flat: {areas}"
    no_kitchen = msg("en", "note_no_kitchen")
    assert sum(no_kitchen in a.notes for a in res.apartments) <= 12, \
        "German OCR should recognise kitchens in the main block"


# Section 7, flat A4: top-left corner of Zimmer 1 under the window (T15); white up to d9fda9b.
A4_CORNER = [(1758, 1812), (1762, 1830)]


@pytest.mark.parametrize("xy", A4_CORNER)
def test_a4_room_corner_under_window_filled(run, xy):
    _, res = run
    x, y = xy
    assert (res.owner[y - 2:y + 3, x - 2:x + 3] >= 0).all(), f"A4 corner at {xy} not filled"


@pytest.mark.parametrize("name", list(WINDOW_NICHES))
def test_window_niches_unpainted(run, name):
    plan, res = run
    x, y = WINDOW_NICHES[name]
    patch = np.s_[y - 2:y + 3, x - 2:x + 3]
    assert (plan.gray[patch] > 128).all(), f"{name}: probe touches ink"
    assert (res.owner[patch] < 0).all(), f"{name}: window niche painted"


@pytest.mark.parametrize("name", list(BATHROOM_FLOORS))
def test_bathroom_rooms_filled(run, name):
    _, res = run
    x, y = BATHROOM_FLOORS[name]
    assert (res.owner[y - 2:y + 3, x - 2:x + 3] >= 0).all(), f"{name}: bathroom floor not filled"


@pytest.fixture(scope="module", params=(False, True), ids=("no-ocr", "ocr"))
def service_run(request, run):
    plan, no_ocr = run
    return plan, request.getfixturevalue("ocr_result") if request.param else no_ocr


@pytest.mark.parametrize("flat", tuple(SERVICE_FLOORS))
def test_service_rooms_belong_to_the_same_flat(service_run, flat):
    plan, res = service_run
    expected = int(flat[1:]) - 1  # Geometric west-to-east order in this drawing.
    for x, y in SERVICE_FLOORS[flat]:
        patch = np.s_[y - 2:y + 3, x - 2:x + 3]
        assert (plan.gray[patch] > 128).all(), f"floor probe at {(x, y)} touches ink"
        assert (res.owner[patch] == expected).all(), f"{flat} floor at {(x, y)} has the wrong owner"


@pytest.mark.parametrize("name", tuple(SERVICE_GAPS))
def test_service_room_gaps_filled(service_run, name):
    plan, res = service_run
    flat, (x, y) = SERVICE_GAPS[name]
    expected = int(flat[1:]) - 1
    patch = np.s_[y - 2:y + 3, x - 2:x + 3]
    assert (plan.gray[patch] > 128).all(), f"{name}: probe touches ink"
    assert (res.owner[patch] == expected).all(), f"{name}: floor gap"


@pytest.mark.parametrize("flat", ("A5", "A12", "A13", "A14"))
def test_fixed_bathrooms_keep_the_whole_partition_unpainted(service_run, flat):
    plan, res = service_run
    (cx, cy), (dx, dy), half = PARTITION_CROSSINGS[f"{flat} kitchen|bath"]
    x, y = np.rint([(cx + dx * t, cy + dy * t) for t in range(-half, half + 1)]).astype(int).T
    owners = res.owner[y, x]
    expected = int(flat[1:]) - 1
    assert owners[0] == owners[-1] == expected
    # The ink on either side of the clear wall core bounds the non-painted run.
    ink = plan.gray[y, x] < 128
    near = np.flatnonzero(ink[:half])
    far = np.flatnonzero(ink[half + 1:]) + half + 1
    assert near.size and far.size and far[0] - near[-1] >= 3
    assert (owners[near[-1]:far[0] + 1] < 0).all()


@pytest.mark.parametrize("name", list(HATCHED_CELLS))
def test_hatched_drain_boards_filled(service_run, name):
    plan, res = service_run
    x, y = HATCHED_CELLS[name]
    window = np.s_[y - 6:y + 7, x - 6:x + 7]
    paper = plan.gray[window] > 200
    assert paper.sum() >= 20, f"{name}: probe is not inside a hatched cell"
    expected = int(name.split()[0][1:]) - 1
    share = float((res.owner[window][paper] == expected).mean())
    assert share >= 0.9, f"{name}: only {share:.0%} of the hatched cell is painted"


def test_hatched_drain_boards_keep_original_ink(service_run):
    assert_drain_render(*service_run)


@pytest.mark.parametrize("name", list(STAIRWALL_STRIPS))
def test_bathroom_strip_along_stairwell_wall_filled(service_run, name: str) -> None:
    plan, res = service_run
    (x, y), radius = STAIRWALL_STRIPS[name]
    patch = np.s_[y - radius:y + radius + 1, x - radius:x + radius + 1]
    expected = int(name.split()[0][1:]) - 1
    assert (plan.gray[patch] > 128).all(), f"{name}: floor probe touches ink"
    assert (res.owner[patch] == expected).all(), f"{name}: strip along the wall not filled"


@pytest.mark.parametrize("name", list(STAIRWELL_CLEAR))
def test_stairwall_strip_recovery_keeps_walls_and_stairwells_unpainted(service_run, name: str) -> None:
    plan, res = service_run
    x, y = STAIRWELL_CLEAR[name]
    patch = np.s_[y - 2:y + 3, x - 2:x + 3]
    assert (plan.gray[patch] > 200).any(), f"{name}: probe contains only ink"
    assert (res.owner[patch] < 0).all(), f"{name}: stairwell or wall painted"


@pytest.mark.parametrize("name", list(LANDINGS))
def test_stairwell_landings_unpainted(service_run, name):
    """Shared landings (Geschosspodest) in every section and wing belong to no flat (T19)."""
    plan, res = service_run
    x, y = LANDINGS[name]
    patch = np.s_[y - 2:y + 3, x - 2:x + 3]
    assert (plan.gray[patch] > 128).all(), f"{name}: probe touches ink"
    assert (res.owner[patch] < 0).all(), f"{name}: landing painted"


# Glazed "Fenster" frames in the walls of Zimmer 1/2 (T21) and every cell of their jambs (T23) stay original.
@pytest.mark.parametrize("name", FENSTER_PAPER)
def test_fenster_windows_unpainted(service_run, name):
    assert_fenster_paper_unchanged(*service_run, name)


@pytest.mark.parametrize("name", list(FENSTER_WINDOWS))
def test_floor_beside_fenster_windows_painted(service_run, name):
    assert_floor_beside_window_painted(*service_run, name)


@pytest.mark.parametrize("name", list(A1_FLOOR))
def test_a1_floor_beside_its_window_painted(service_run, name):
    """Floor that the exterior seal cut off between the wall corner and the window (T23)."""
    assert_a1_floor_painted(*service_run, name)
