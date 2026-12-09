"""Shared contracts between modules. All structures are immutable; arrays are never mutated."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Scale:
    """Pixel scale of the frame."""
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
    page_mm: Optional[tuple] = None   # (w, h) mm for PDF


@dataclass(frozen=True)
class WallBand:
    """Wall band between two parallel lines: an oriented rectangle."""
    polygon: np.ndarray               # float32 4x2, in winding order
    angle: float                      # rad, band direction, mod pi
    length_px: float
    thickness_px: float
    kind: str = "partition"           # "partition" | "structural"


@dataclass(frozen=True)
class RoomMap:
    labels: np.ndarray                # int32 HxW, 0 = wall/not a room, 1..n = room
    exterior: np.ndarray              # bool HxW, exterior space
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
    owner: np.ndarray                 # int16 HxW, apartment index or -1
    scale: Scale
    colored_png: bytes = b""
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)
