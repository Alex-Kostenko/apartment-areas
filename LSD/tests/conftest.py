"""Shared example2 pipeline runs (OCR off and on), computed once per test session."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from lsd_plan.options import AnalyzeOptions
from lsd_plan.pipeline import analyze_path
from lsd_plan.plan_io import load_plan

EXAMPLE2 = Path(__file__).resolve().parents[2] / "samples" / "example2_input.pdf"


@pytest.fixture(scope="session")
def run():
    if not EXAMPLE2.exists():
        pytest.skip("sample PDF missing")
    plan = load_plan(str(EXAMPLE2))
    res = analyze_path(str(EXAMPLE2), AnalyzeOptions(ocr=False))
    return plan, res


@pytest.fixture(scope="session")
def ocr_result():
    if not EXAMPLE2.exists():
        pytest.skip("sample PDF missing")
    if shutil.which("tesseract") is None:
        pytest.skip("tesseract missing")
    return analyze_path(str(EXAMPLE2), AnalyzeOptions(ocr=True))


@pytest.fixture(scope="session", params=(False, True), ids=("no-ocr", "ocr"))
def service_run(request, run):
    plan, no_ocr = run
    return plan, request.getfixturevalue("ocr_result") if request.param else no_ocr
