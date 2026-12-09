"""Load a PDF page or raster drawing at a known physical scale."""
from __future__ import annotations

import math
import struct
from numbers import Integral
from pathlib import Path

import cv2
import fitz
import numpy as np

from . import config as C
from .types import PlanImage, Scale

_MM_PER_INCH = 25.4
_MM_PER_M = 1000
_POINTS_PER_INCH = 72


class InputError(ValueError):
    """Invalid or unsupported plan input safe to describe to the client."""


def _check_pixels(width, height):
    if width <= 0 or height <= 0:
        raise InputError("plan has invalid image dimensions")
    if width * height > C.MAX_PIXELS:
        raise InputError(f"plan exceeds the {C.MAX_PIXELS:,}-pixel limit")


def _positive(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise InputError(f"{name} must be a finite positive number") from None
    if not math.isfinite(value) or value <= 0:
        raise InputError(f"{name} must be a finite positive number")
    return value


def _region(region):
    if region is None:
        return None
    try:
        x, y, w, h = map(float, region)
    except (TypeError, ValueError, OverflowError):
        raise InputError("region must contain four fractions (x, y, w, h)") from None
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1
            and x + w <= 1 and y + h <= 1):
        raise InputError("region must have positive size and lie within the page")
    return x, y, w, h


def _pdf(data, page, paper_scale, px_per_m):
    paper_scale = min(max(paper_scale, C.PAPER_SCALE_RANGE[0]), C.PAPER_SCALE_RANGE[1])
    if px_per_m is not None:
        px_per_m = min(max(px_per_m, C.PX_PER_M_RANGE[0]), C.PX_PER_M_RANGE[1])
    scale = Scale(px_per_m or C.RENDER_PX_PER_M, "manual" if px_per_m else "pdf")
    zoom = scale.px_per_m * paper_scale * _MM_PER_INCH / (_MM_PER_M * _POINTS_PER_INCH)
    try:
        with fitz.open(stream=data, filetype="pdf") as document:
            if document.needs_pass:
                raise InputError("PDF is password-protected")
            if page >= len(document):
                raise InputError("page index is outside the PDF")
            pdf_page = document[page]
            rect = pdf_page.rect
            page_mm = (rect.width * _MM_PER_INCH / _POINTS_PER_INCH,
                       rect.height * _MM_PER_INCH / _POINTS_PER_INCH)
            matrix = fitz.Matrix(zoom, zoom)
            _check_pixels(math.ceil(rect.width * zoom), math.ceil(rect.height * zoom))
            bounds = (rect * matrix).irect
            _check_pixels(bounds.width, bounds.height)
            pixmap = pdf_page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB)
            rgb = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.width, 3)
    except (RuntimeError, OverflowError):
        raise InputError("could not render PDF page") from None
    return rgb, scale, page_mm


def _png_dpi(data):
    offset = 8
    while offset + 12 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        if kind in (b"IDAT", b"IEND"):
            break
        if kind == b"pHYs" and size == 9:
            x, y, unit = struct.unpack_from(">IIB", data, offset + 8)
            if unit == 1 and x and y:
                return (x + y) / 2 * _MM_PER_INCH / _MM_PER_M
        offset += size + 12
    return None


def _tiff_dpi(data):
    order = {b"II": "<", b"MM": ">"}.get(data[:2])
    if order is None:
        return None
    magic, offset = struct.unpack_from(order + "HI", data, 2)
    if magic != 42:
        return None
    count, = struct.unpack_from(order + "H", data, offset)
    tags = {}
    for index in range(count):
        entry = offset + 2 + 12 * index
        tag, kind, length = struct.unpack_from(order + "HHI", data, entry)
        if length != 1:
            continue
        if tag in (282, 283) and kind == 5:
            pointer, = struct.unpack_from(order + "I", data, entry + 8)
            value, divisor = struct.unpack_from(order + "II", data, pointer)
            if value and divisor:
                tags[tag] = value / divisor
        elif tag == 296 and kind == 3:
            tags[tag], = struct.unpack_from(order + "H", data, entry + 8)
    resolutions = [tags[tag] for tag in (282, 283) if tag in tags]
    unit = tags.get(296, 2)
    if resolutions and unit in (2, 3):
        return sum(resolutions) / len(resolutions) * (1 if unit == 2 else 2.54)
    return None


def _jpeg_dpi(data):
    offset = 2
    jfif_dpi = None
    while offset + 4 <= len(data) and data[offset] == 255:
        marker = data[offset + 1]
        if marker in (0xDA, 0xD9):
            break
        if marker == 255:
            offset += 1
            continue
        length, = struct.unpack_from(">H", data, offset + 2)
        if length < 2 or offset + 2 + length > len(data):
            break
        payload = data[offset + 4:offset + 2 + length]
        if marker == 0xE0 and payload.startswith(b"JFIF\x00") and len(payload) >= 12:
            unit, x, y = struct.unpack_from(">BHH", payload, 7)
            if unit in (1, 2) and x and y:
                jfif_dpi = (x + y) / 2 * (1 if unit == 1 else 2.54)
        elif marker == 0xE1 and payload.startswith(b"Exif\x00\x00"):
            try:
                exif_dpi = _tiff_dpi(payload[6:])
            except struct.error:
                exif_dpi = None
            if exif_dpi:
                return exif_dpi
        offset += 2 + length
    return jfif_dpi


def _embedded_dpi(data):
    try:
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            return _png_dpi(data)
        if data.startswith(b"\xff\xd8"):
            return _jpeg_dpi(data)
        if data.startswith((b"II", b"MM")):
            return _tiff_dpi(data)
        if data.startswith(b"BM") and struct.unpack_from("<I", data, 14)[0] >= 40:
            x, y = struct.unpack_from("<ii", data, 38)
            if x > 0 and y > 0:
                return (x + y) / 2 * _MM_PER_INCH / _MM_PER_M
    except struct.error:
        pass
    return None


def _raster(data, dpi, paper_scale, px_per_m):
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error:
        image = None
    if image is None:
        raise InputError("could not decode raster image")
    _check_pixels(image.shape[1], image.shape[0])
    if image.dtype not in (np.uint8, np.uint16):
        raise InputError("raster image must have 8-bit or 16-bit integer pixels")
    if image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.uint16)
        rgb = (255 - ((255 - image[:, :, 2::-1]) * alpha + 127) // 255).astype(np.uint8)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if px_per_m is not None:
        return rgb, Scale(px_per_m, "manual"), None
    dpi = dpi or _embedded_dpi(data)
    density = (dpi or C.ASSUMED_RASTER_DPI) * _MM_PER_M / (_MM_PER_INCH * paper_scale)
    return rgb, Scale(density, "dpi" if dpi else "assumed"), None


def _crop(rgb, region):
    if region is None:
        return rgb
    x, y, w, h = region
    height, width = rgb.shape[:2]
    return rgb[math.floor(y * height):math.ceil((y + h) * height),
               math.floor(x * width):math.ceil((x + w) * width)].copy()


def load_plan(path, page=0, region=None, dpi=None, paper_scale=C.DEFAULT_PAPER_SCALE,
              px_per_m=None) -> PlanImage:
    """Read a drawing. A manual pixel scale overrides PDF scale and raster DPI."""
    if isinstance(page, bool) or not isinstance(page, Integral) or page < 0:
        raise InputError("page must be a nonnegative integer")
    paper_scale = _positive(paper_scale, "paper_scale")
    dpi = None if dpi is None else _positive(dpi, "dpi")
    px_per_m = None if px_per_m is None else _positive(px_per_m, "px_per_m")
    region = _region(region)
    try:
        path = Path(path)
        data = path.read_bytes()
    except (OSError, TypeError, ValueError):
        raise InputError("could not read plan file") from None

    if path.suffix.lower() == ".pdf":
        rgb, scale, page_mm = _pdf(data, page, paper_scale, px_per_m)
    else:
        if page != 0:
            raise InputError("page must be 0 for a raster image")
        rgb, scale, page_mm = _raster(data, dpi, paper_scale, px_per_m)
    if not math.isfinite(scale.px_per_m) or scale.px_per_m <= 0:
        raise InputError("resulting pixel scale must be finite and positive")
    rgb = _crop(rgb, region)
    if not rgb.size:
        raise InputError("plan region contains no pixels")
    return PlanImage(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), rgb, scale, page_mm)
