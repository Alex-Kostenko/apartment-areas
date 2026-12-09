from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from lsd_plan.service import app


def _plan_png() -> bytes:
    img = np.full((600, 900, 3), 255, np.uint8)
    cv2.rectangle(img, (50, 50), (850, 550), (0, 0, 0), 6)
    cv2.line(img, (450, 50), (450, 550), (0, 0, 0), 6)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_analyze_png_returns_json_and_image():
    c = TestClient(app)
    r = c.post("/analyze", files={"file": ("plan.png", _plan_png())},
               data={"locale": "he", "ocr": "off", "dpi": "100", "paper_scale": "100"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] and body["scale"]["source"] == "dpi"
    assert base64.b64decode(body["colored_png"])[:4] == b"\x89PNG"


def test_garbage_image_is_client_error():
    c = TestClient(app)
    r = c.post("/analyze", files={"file": ("x.png", b"not an image")}, data={"ocr": "off"})
    assert r.status_code in (400, 422)
    assert "Traceback" not in r.text


def test_sample_pdf_region_runs():
    sample = Path(__file__).resolve().parents[2] / "samples" / "example2_input.pdf"
    c = TestClient(app)
    r = c.post("/analyze", files={"file": ("example2_input.pdf", sample.read_bytes())},
               data={"ocr": "off", "region": "0.45,0.3,0.12,0.4"})
    assert r.status_code == 200, r.text
