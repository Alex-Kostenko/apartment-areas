"""Параметри аналізу й їх безпечний розбір із зовнішнього вводу (форма запиту, CLI)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from . import config as C

LOCALES = ("en", "he", "uk")
DEFAULT_LOCALE = "en"


@dataclass(frozen=True)
class AnalyzeOptions:
    page: int = 0
    region: Optional[tuple] = None        # (x, y, w, h) частки аркуша
    dpi: Optional[float] = None
    paper_scale: float = C.DEFAULT_PAPER_SCALE
    px_per_m: Optional[float] = None
    max_opening_m: float = C.OPENING_MAX_M
    ocr: bool = True
    locale: str = DEFAULT_LOCALE


def _num(value, default, lo, hi):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if lo <= v <= hi else default


def parse_region(raw) -> Optional[tuple]:
    """'x,y,w,h' у частках 0..1; некоректне значення → None (весь аркуш)."""
    if raw in (None, ""):
        return None
    try:
        x, y, w, h = (float(p) for p in str(raw).split(","))
    except ValueError:
        return None
    if not (0 <= x < 1 and 0 <= y < 1 and 0.01 < w <= 1 and 0.01 < h <= 1):
        return None
    return (x, y, min(w, 1 - x), min(h, 1 - y))


def build_options(form: dict) -> AnalyzeOptions:
    locale = form.get("locale")
    dpi = form.get("dpi")
    return AnalyzeOptions(
        page=int(_num(form.get("page"), 0, 0, 500)),
        region=parse_region(form.get("region")),
        dpi=_num(dpi, None, 30, 1200) if dpi not in (None, "") else None,
        paper_scale=_num(form.get("paper_scale"), C.DEFAULT_PAPER_SCALE, 10, 5000),
        px_per_m=_num(form.get("px_per_m"), None, 5, 400) if form.get("px_per_m") not in (None, "") else None,
        max_opening_m=_num(form.get("max_opening_m"), C.OPENING_MAX_M, 0.6, 3.0),
        ocr=str(form.get("ocr", "on")).lower() not in ("off", "false", "0"),
        locale=locale if locale in LOCALES else DEFAULT_LOCALE,
    )
