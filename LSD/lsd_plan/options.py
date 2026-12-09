"""Analysis options and their safe parsing from external input (request form, CLI)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

from . import config as C

LOCALES = ("en", "he", "uk")
DEFAULT_LOCALE = "en"


@dataclass(frozen=True)
class AnalyzeOptions:
    page: int = 0
    region: Optional[tuple] = None        # (x, y, w, h) sheet fractions
    dpi: Optional[float] = None
    paper_scale: float = C.DEFAULT_PAPER_SCALE
    px_per_m: Optional[float] = None
    max_opening_m: float = C.OPENING_MAX_M
    ocr: bool = True
    locale: str = DEFAULT_LOCALE
    repeats: bool = True                  # consensus of totals inside proven repeat groups


def _num(value, default, lo, hi, *, clamp=False):
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if clamp and math.isfinite(v):
        return min(max(v, lo), hi)
    return v if lo <= v <= hi else default


def parse_region(raw) -> Optional[tuple]:
    """'x,y,w,h' as fractions 0..1; an invalid value → None (whole sheet)."""
    if raw in (None, ""):
        return None
    try:
        x, y, w, h = (float(p) for p in str(raw).split(","))
    except ValueError:
        return None
    if not (0 <= x < 1 and 0 <= y < 1 and 0.01 < w <= 1 and 0.01 < h <= 1):
        return None
    return (x, y, min(w, 1 - x), min(h, 1 - y))


def build_options(form: dict, *, pdf: bool = False) -> AnalyzeOptions:
    locale = form.get("locale")
    dpi = form.get("dpi")
    return AnalyzeOptions(
        page=int(_num(form.get("page"), 0, 0, 500)),
        region=parse_region(form.get("region")),
        dpi=_num(dpi, None, 30, 1200) if dpi not in (None, "") else None,
        paper_scale=_num(form.get("paper_scale"), C.DEFAULT_PAPER_SCALE, *C.PAPER_SCALE_RANGE, clamp=pdf),
        px_per_m=_num(form.get("px_per_m"), None, *C.PX_PER_M_RANGE, clamp=pdf),
        max_opening_m=_num(form.get("max_opening_m"), C.OPENING_MAX_M, 0.6, 3.0),
        ocr=str(form.get("ocr", "on")).lower() not in ("off", "false", "0"),
        locale=locale if locale in LOCALES else DEFAULT_LOCALE,
        repeats=str(form.get("repeats", "on")).lower() not in ("off", "false", "0"),
    )
