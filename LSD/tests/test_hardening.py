from __future__ import annotations

import asyncio
from types import SimpleNamespace

import cv2
import fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient

from lsd_plan import config, ocr, pipeline, service
from lsd_plan.evaluate import align_ecc
from lsd_plan.fill import fill_holes
from lsd_plan.ink import ink_map
from lsd_plan.options import AnalyzeOptions, build_options
from lsd_plan.plan_io import InputError, load_plan
from lsd_plan.segments import _merge_group
from lsd_plan.types import RoomMap, Scale, Word
from scripts import eval_example2


def test_pdf_pixel_limit_precedes_render(tmp_path, monkeypatch):
    pdf = tmp_path / "plan.pdf"
    with fitz.open() as doc:
        doc.new_page(width=500, height=500)
        doc.save(str(pdf))
    monkeypatch.setattr(config, "MAX_PIXELS", 100)

    def unexpected_render(*args, **kwargs):
        pytest.fail("oversized PDF reached get_pixmap")

    monkeypatch.setattr(fitz.Page, "get_pixmap", unexpected_render)
    with pytest.raises(InputError, match="pixel limit"):
        load_plan(pdf, region=(0, 0, 0.1, 0.1))


def test_pdf_form_scale_clamps_to_config_bounds():
    options = build_options({"px_per_m": "1e20", "paper_scale": "1"}, pdf=True)
    assert options.px_per_m == config.PX_PER_M_RANGE[1]
    assert options.paper_scale == config.PAPER_SCALE_RANGE[0]


def test_png_with_embedded_pdf_marker_uses_raster_decoder(tmp_path):
    _, buf = cv2.imencode(".png", np.zeros((10, 10), np.uint8))
    path = tmp_path / "plan.png"
    path.write_bytes(buf.tobytes() + b"%PDF-")
    assert load_plan(path).gray.shape == (10, 10)


def test_oversized_raster_is_client_error(monkeypatch):
    _, buf = cv2.imencode(".png", np.zeros((11, 10), np.uint8))
    monkeypatch.setattr(config, "MAX_PIXELS", 100)
    response = TestClient(service.app).post("/analyze", files={"file": ("a.png", buf.tobytes())})
    assert response.status_code == 400
    assert "pixel limit" in response.json()["detail"]


@pytest.mark.parametrize("signature, name", [
    (b"%PDF-1.7", "a.pdf"),
    (b"\x89PNG\r\n\x1a\n", "a.png"),
    (b"\xff\xd8\xff", "a.jpeg"),
    (b"II*\x00", "a.tiff"),
    (b"MM\x00*", "a.tif"),
    (b"BM", "a.bmp"),
    (b"RIFF\x01\x02\x03\x04WEBP", "a.webp"),
])
def test_mismatched_magic_rejected_before_analysis(monkeypatch, signature, name):
    def entered(*args):
        raise InputError("passed signature validation")

    monkeypatch.setattr(pipeline, "analyze_bytes", entered)
    with TestClient(service.app) as client:
        assert client.post("/analyze", files={"file": (name, signature)}).json() == {
            "detail": "passed signature validation",
        }
        wrong_name = "a.pdf" if not name.endswith(".pdf") else "a.png"
        assert client.post("/analyze", files={"file": (wrong_name, signature)}).status_code == 415


@pytest.mark.parametrize("error, status, detail", [
    (InputError("bad plan"), 400, "bad plan"),
    (ValueError("/private/internal-path"), 500, "analysis failed"),
    (RuntimeError("/private/internal-path"), 500, "analysis failed"),
])
def test_api_exposes_only_input_errors(monkeypatch, error, status, detail):
    def fail(*args):
        raise error

    monkeypatch.setattr(pipeline, "analyze_bytes", fail)
    response = TestClient(service.app).post("/analyze", files={"file": ("a.pdf", b"%PDF-1.7")})
    assert response.status_code == status
    assert response.json() == {"detail": detail}


def test_busy_service_returns_503(monkeypatch):
    monkeypatch.setattr(service, "_ANALYSIS_SLOTS", asyncio.Semaphore(0))
    response = TestClient(service.app).post("/analyze", files={"file": ("a.pdf", b"%PDF-1.7")})
    assert response.status_code == 503


def test_tesseract_override_thread_limit_and_coordinate_scaling(monkeypatch):
    monkeypatch.setenv("TESSERACT_CMD", "/fake/custom-tesseract")
    monkeypatch.setenv("OMP_THREAD_LIMIT", "8")
    monkeypatch.setenv("LSD_TESSDATA_DIR", "/nonexistent")
    # A sheet above the OCR size cap is shrunk; one tile keeps the scaling check simple.
    monkeypatch.setattr(ocr.C, "OCR_MAX_SIDE_PX", 4000)
    monkeypatch.setattr(ocr.C, "OCR_TILE_PX", 5000)
    ocr._languages.cache_clear()

    def run(args, **kwargs):
        assert args[0] == "/fake/custom-tesseract"
        assert kwargs["env"]["OMP_THREAD_LIMIT"] == "1"
        if args[-1] == "--list-langs":
            return SimpleNamespace(stdout="eng\n")
        assert cv2.imread(args[1]).shape == (50, 4000, 3)
        return SimpleNamespace(stdout="left\ttop\twidth\theight\tconf\ttext\n2\t3\t4\t5\t90\tKitchen\n")

    monkeypatch.setattr(ocr.subprocess, "run", run)
    image = np.zeros((101, 8000, 3), np.uint8)
    assert ocr.run_ocr(image) == [Word("Kitchen", 4, 3 * 2.02, 12, 8 * 2.02, 90)]


def test_tempfile_removed_when_write_fails(tmp_path, monkeypatch):
    factory = pipeline.tempfile.NamedTemporaryFile

    def fail_write(data):
        raise OSError("simulated write failure")

    def broken_file(**kwargs):
        handle = factory(dir=tmp_path, **kwargs)
        handle.write = fail_write
        return handle

    monkeypatch.setattr(pipeline.tempfile, "NamedTemporaryFile", broken_file)
    with pytest.raises(OSError, match="simulated write failure"):
        pipeline.analyze_bytes(b"payload", "a.png", AnalyzeOptions())
    assert list(tmp_path.iterdir()) == []


def test_holes_fill_only_with_one_room_owner():
    labels = np.ones((10, 12), np.int32)
    labels[:, 7:] = 2
    labels[2:4, 2:4] = 0
    labels[5:7, 6:8] = 0
    original = labels.copy()
    filled = fill_holes(RoomMap(labels, np.zeros_like(labels, bool), 2), Scale(1))
    assert np.all(filled.labels[2:4, 2:4] == 1)
    assert np.all(filled.labels[5:7, 6:8] == 0)
    assert filled.areas_px == (68, 48)
    assert np.array_equal(labels, original)


def test_zero_length_merge_keeps_strongest_point():
    group = np.array([[1, 2, 1, 2, 1], [3, 4, 3, 4, 2]], np.float32)
    assert np.array_equal(_merge_group(group), group[1])


def test_ecc_handles_resize_failure():
    image = np.zeros((1, 1), np.float32)
    assert align_ecc(image, image) is None


def test_ink_uses_input_error_for_invalid_image():
    with pytest.raises(InputError, match="nonempty"):
        ink_map(np.empty((0, 0), np.uint8))


def test_reference_render_closes_document(monkeypatch):
    original_open = fitz.open
    documents = []

    def track(*args, **kwargs):
        document = original_open(*args, **kwargs)
        documents.append(document)
        return document

    monkeypatch.setattr(fitz, "open", track)
    assert eval_example2.render_reference(100, 50).shape == (50, 100, 3)
    assert len(documents) == 1 and documents[0].is_closed


def test_eval_creates_reports_directory(tmp_path, monkeypatch):
    image = np.zeros((8, 8, 3), np.uint8)
    _, png = cv2.imencode(".png", image)
    monkeypatch.setattr(eval_example2, "ROOT", tmp_path)
    monkeypatch.setattr(eval_example2, "load_plan", lambda *args: SimpleNamespace(gray=image[:, :, 0]))
    monkeypatch.setattr(eval_example2, "analyze_path", lambda *args: SimpleNamespace(
        apartments=[], colored_png=png.tobytes(), owner=np.full(image.shape[:2], -1, np.int16), seconds=0,
    ))
    monkeypatch.setattr(eval_example2, "render_reference", lambda *args: image)
    assert eval_example2.main() == 0
    assert (tmp_path / "reports" / "example2.json").is_file()
