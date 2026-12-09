"""Спільні контракти між модулями. Усі структури незмінні; масиви не мутуємо."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Scale:
    """Піксельний масштаб кадру."""
    px_per_m: float
    source: str = "unknown"          # "pdf" | "dpi" | "manual" | "assumed"

    def px(self, metres: float) -> int:
        return max(1, int(round(metres * self.px_per_m)))

    def m(self, pixels: float) -> float:
        return pixels / self.px_per_m


@dataclass(frozen=True)
class PlanImage:
    gray: np.ndarray                  # uint8 HxW
    rgb: np.ndarray                   # uint8 HxWx3
    scale: Scale
    page_mm: Optional[tuple] = None   # (w, h) мм для PDF


@dataclass(frozen=True)
class WallBand:
    """Смуга стіни між двома паралельними лініями: орієнтований прямокутник."""
    polygon: np.ndarray               # float32 4x2, обхід по колу
    angle: float                      # рад, напрямок смуги, mod pi
    length_px: float
    thickness_px: float
    kind: str = "partition"           # "partition" | "structural"


@dataclass(frozen=True)
class RoomMap:
    labels: np.ndarray                # int32 HxW, 0 = стіна/не кімната, 1..n = кімната
    exterior: np.ndarray              # bool HxW, зовнішній простір
    count: int
    areas_px: tuple = ()


@dataclass(frozen=True)
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float


@dataclass(frozen=True)
class RoomArea:
    id: int
    area_m2: float
    labels: tuple[str, ...] = ()
    printed_area_m2: float | None = None
    type: str = "other"
    source: str = "measured"          # "measured" | "printed" | "layout" (T27 repeat consensus)
    measured_m2: float | None = None
    weight: float = 1.0
    # Render-only: (x0, y0, x1, y1), end-exclusive, absolute analysis-image pixels, inside the room.
    label_box: tuple[int, int, int, int] | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Apartment:
    id: str
    room_ids: tuple
    area_m2: float
    confidence: str                   # high | medium | low
    color: tuple
    notes: tuple = ()
    room_areas: tuple[RoomArea, ...] = ()
    unassigned_area_m2: float = 0.0
    layout_group: str | None = None       # T27 repeat-group id when the total is a consensus
    layout_members: tuple[str, ...] = ()  # apartment ids of that group, sorted


@dataclass(frozen=True)
class AnalysisResult:
    apartments: tuple
    warnings: tuple
    owner: np.ndarray                 # int16 HxW, індекс квартири або -1
    scale: Scale
    colored_png: bytes = b""
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)
