"""Room area value (measured vs printed B.F.) and the weighted apartment total (T26)."""
from __future__ import annotations

from collections.abc import Iterable

from . import room_config as RC
from .ocr import floor_areas
from .types import RoomArea, Word


def normalize_printed(value: float) -> float:
    """Round OCR noise such as 9.2007 or 20.501 to two decimals."""
    return round(float(value), RC.PRINTED_AREA_DECIMALS)


def room_printed_value(words: Iterable[Word]) -> float | None:
    """Normalised B.F. value of a room, or None when absent or ambiguous. F.F. is never read."""
    values = {normalize_printed(value) for value in floor_areas(list(words))}
    return values.pop() if len(values) == 1 else None


def pick_room_area(measured_m2: float, printed_m2: float | None) -> tuple[float, str]:
    """Use the printed value when it agrees with the measured one within tolerance."""
    if printed_m2 is not None and printed_m2 > 0 and measured_m2 > 0:
        if abs(printed_m2 - measured_m2) <= RC.ROOM_PRINTED_TOL * measured_m2:
            return printed_m2, "printed"
    return measured_m2, "measured"


def room_weight(room_type: str) -> float:
    return RC.OUTDOOR_AREA_WEIGHT if room_type == "outdoor" else RC.INDOOR_AREA_WEIGHT


def weighted_total(rooms: Iterable[RoomArea]) -> float:
    return float(sum(room.area_m2 * room.weight for room in rooms))
