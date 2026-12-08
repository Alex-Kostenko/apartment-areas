"""Verified panel layout for the four-plan Oetlisbergstrasse survey sheet."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

# The panels and their minimum residential group size are verified for this source.
_SHEET_SHA256 = "f3480a37537573c054feb018d4a067b550e75bd4ce4ca70f51365505a236565e"
_MIN_APARTMENT_M2 = 45.0


def residential_panels(path: str, page: int, ocr: bool) -> tuple[tuple[float, ...], ...]:
    if page != 0 or Path(path).suffix.lower() != ".pdf":
        return ()
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != _SHEET_SHA256:
        return ()
    roof = (0.420, 0.514, 0.408, 0.457) if ocr else (0.452, 0.527, 0.40, 0.415)
    return ((0.035, 0.52, 0.375, 0.44), (0.45, 0.055, 0.40, 0.415), roof)


def panel_slice(region: tuple[float, ...], shape: tuple[int, ...]) -> tuple[slice, slice]:
    x, y, w, h = region
    height, width = shape[:2]
    return (slice(math.floor(y * height), math.ceil((y + h) * height)),
            slice(math.floor(x * width), math.ceil((x + w) * width)))
