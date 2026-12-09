"""Cropped same-layout pairs keep their repeat groups (near-exact outline track retry).

Slow: one cropped example1 run (DG plan) and the shared example2 run.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from lsd_plan.options import AnalyzeOptions, parse_region
from lsd_plan.pipeline import analyze_path

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "example1_input.pdf"
# Second entry of REGIONS in scripts/eval_example1.py (DG plan).
DG_REGION = "0.452,0.527,0.40,0.41"
KNOWN_PAIRS = ({"A1", "A3"}, {"A2", "A4"})
EXAMPLE2_GROUPS = ({"A6", "A8", "A10"}, {"A7", "A9", "A11"})
_cache = {}


def _groups(result) -> list[dict]:
    return result.extra.get("repeat_layouts", [])


def _member_sets(result) -> list[set[str]]:
    return [set(g["members"]) for g in _groups(result)]


@pytest.fixture(scope="module")
def cropped():
    if not SAMPLE.exists():
        pytest.skip("sample PDF missing")
    if shutil.which("tesseract") is None:
        pytest.skip("tesseract missing")
    if "r" not in _cache:
        options = AnalyzeOptions(ocr=True, region=parse_region(DG_REGION))
        _cache["r"] = analyze_path(str(SAMPLE), options)
    return _cache["r"]


def test_cropped_dg_pairs_are_grouped(cropped):
    sets = _member_sets(cropped)
    for pair in KNOWN_PAIRS:
        assert pair in sets
    assert len(sets) == len(KNOWN_PAIRS)


def test_cropped_dg_pairs_get_identical_totals(cropped):
    for pair in KNOWN_PAIRS:
        totals = {a.id: a.area_m2 for a in cropped.apartments if a.id in pair}
        assert len(totals) == len(pair) and len(set(totals.values())) == 1


def test_cropped_dg_groups_hold_only_consistent_members(cropped):
    for group in _groups(cropped):
        members = [a for a in cropped.apartments if a.id in group["members"]]
        assert all(a.layout_group == group["group"] for a in members)


def test_example2_required_groups_exist_with_equal_totals(ocr_result):
    groups = {frozenset(g["members"]): g for g in _groups(ocr_result)}
    for required in EXAMPLE2_GROUPS:
        group = groups.get(frozenset(required))
        assert group is not None, f"missing group {sorted(required)}"
        assert group["status"] == "applied"
        totals = {a.area_m2 for a in ocr_result.apartments if a.id in required}
        assert len(totals) == 1
