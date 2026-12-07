from __future__ import annotations

from fastapi.testclient import TestClient

from lsd_plan.options import build_options, parse_region
from lsd_plan.service import app


def test_parse_region_valid_and_invalid():
    assert parse_region("0.1,0.2,0.5,0.5") == (0.1, 0.2, 0.5, 0.5)
    assert parse_region("0.9,0.9,0.5,0.5") == (0.9, 0.9, 0.09999999999999998, 0.09999999999999998)
    assert parse_region("a,b") is None and parse_region("2,0,1,1") is None and parse_region("") is None


def test_build_options_clamps_and_defaults():
    o = build_options({"paper_scale": "999999", "dpi": "x", "locale": "fr", "ocr": "off", "max_opening_m": "1.5"})
    assert o.paper_scale == 100.0 and o.dpi is None and o.locale == "en" and o.ocr is False and o.max_opening_m == 1.5
    assert build_options({"locale": "he"}).locale == "he"


def test_health_and_input_validation():
    c = TestClient(app)
    assert c.get("/health").json() == {"ok": True}
    assert c.post("/analyze", files={"file": ("a.txt", b"x")}).status_code == 415
    assert c.post("/analyze", files={"file": ("a.pdf", b"")}).status_code == 400
