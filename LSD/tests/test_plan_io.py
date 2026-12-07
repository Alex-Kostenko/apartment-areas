from __future__ import annotations

import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from lsd_plan.config import ASSUMED_RASTER_DPI, RENDER_PX_PER_M
from lsd_plan.plan_io import load_plan


def test_pdf_physical_scale_and_crop():
    path = Path(__file__).resolve().parents[2] / "samples" / "example2_input.pdf"
    plan = load_plan(path, region=(0.25, 0.25, 0.5, 0.5))
    assert plan.scale.source == "pdf"
    assert plan.scale.px_per_m == RENDER_PX_PER_M
    assert plan.page_mm == pytest.approx((1266, 351), abs=1)
    expected = tuple(mm * 0.1 * RENDER_PX_PER_M / 2 for mm in reversed(plan.page_mm))
    assert plan.gray.shape == pytest.approx(expected, abs=2)
    assert plan.rgb.shape == (*plan.gray.shape, 3)
    assert plan.rgb.dtype == plan.gray.dtype == np.uint8


def test_pdf_manual_scale():
    path = Path(__file__).resolve().parents[2] / "samples" / "example1_input.pdf"
    plan = load_plan(path, paper_scale=50, px_per_m=12)
    assert plan.scale.source == "manual"
    expected = tuple(mm * 0.05 * 12 for mm in reversed(plan.page_mm))
    assert plan.gray.shape == pytest.approx(expected, abs=1)


def test_raster_density_and_rgb(tmp_path):
    pixels = np.zeros((40, 60, 3), dtype=np.uint8)
    pixels[:] = (12, 40, 80)
    path = tmp_path / "raster.png"
    cv2.imwrite(str(path), pixels)
    plain = path.read_bytes()
    assumed = load_plan(path)
    assert assumed.scale.source == "assumed"
    assert assumed.scale.px_per_m == pytest.approx(ASSUMED_RASTER_DPI / 2.54)
    assert assumed.page_mm is None

    chunk = b"pHYs" + struct.pack(">IIB", 8000, 8000, 1)
    path.write_bytes(plain[:33] + struct.pack(">I", 9) + chunk
                     + struct.pack(">I", zlib.crc32(chunk)) + plain[33:])
    embedded = load_plan(path, region=(0.25, 0.25, 0.5, 0.5))
    assert embedded.scale.source == "dpi"
    assert embedded.scale.px_per_m == pytest.approx(80)
    assert embedded.rgb.shape == (20, 30, 3)
    assert tuple(embedded.rgb[0, 0]) == (80, 40, 12)
    assert load_plan(path, dpi=254).scale.px_per_m == pytest.approx(100)
    assert load_plan(path, dpi=254, px_per_m=50).scale.source == "manual"


@pytest.mark.parametrize("options, message", [
    ({"page": -1}, "page"),
    ({"page": 1}, "page"),
    ({"dpi": float("nan")}, "dpi"),
    ({"px_per_m": 0}, "px_per_m"),
    ({"paper_scale": -100}, "paper_scale"),
    ({"region": (0.9, 0, 0.2, 1)}, "region"),
    ({"region": (0, 0)}, "region"),
])
def test_invalid_options(tmp_path, options, message):
    path = tmp_path / "raster.png"
    cv2.imwrite(str(path), np.zeros((4, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match=message):
        load_plan(path, **options)


@pytest.mark.parametrize("name, message", [("bad.pdf", "PDF"), ("bad.png", "raster")])
def test_invalid_plan(tmp_path, name, message):
    path = tmp_path / name
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match=message):
        load_plan(path)


def test_tiff_dpi_in_centimetres(tmp_path):
    path = tmp_path / "raster.tiff"
    cv2.imwrite(str(path), np.zeros((12, 14), np.uint8), [
        cv2.IMWRITE_TIFF_RESUNIT, 3,
        cv2.IMWRITE_TIFF_XDPI, 80,
        cv2.IMWRITE_TIFF_YDPI, 100,
    ])
    plan = load_plan(path)
    assert plan.scale.source == "dpi"
    assert plan.scale.px_per_m == pytest.approx(90)


def test_jpeg_jfif_density(tmp_path):
    path = tmp_path / "raster.jpg"
    _, encoded = cv2.imencode(".jpg", np.zeros((12, 14), np.uint8))
    data = bytearray(encoded.tobytes())
    assert data[6:11] == b"JFIF\x00"
    struct.pack_into(">BHH", data, 13, 1, 254, 254)
    path.write_bytes(data)
    assert load_plan(path).scale.px_per_m == pytest.approx(100)


def test_transparent_raster_pixels_are_composited_on_white(tmp_path):
    path = tmp_path / "raster.png"
    bgra = np.array([[[0, 0, 0, 0], [0, 0, 255, 128], [0, 0, 0, 255]]], np.uint8)
    cv2.imwrite(str(path), bgra)
    assert load_plan(path).rgb.tolist() == [[[255, 255, 255], [255, 127, 127], [0, 0, 0]]]
