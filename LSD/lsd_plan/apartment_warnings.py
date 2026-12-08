"""Localized warnings from apartment grouping."""
from __future__ import annotations

from .messages import msg
from .types import Apartment, Scale, Word


def group_warnings(apartments: list[Apartment], eligible: set[int], words: list[Word],
                   words_by_room: dict[int, list[Word]], scale: Scale, locale: str) -> list[str]:
    warnings = []
    if not words:
        warnings.append("warn_no_ocr")
    elif eligible and len(eligible & words_by_room.keys()) < len(eligible - words_by_room.keys()):
        warnings.append("warn_few_labels")
    if not apartments:
        warnings.append("warn_no_apartments")
    if scale.source == "assumed":
        warnings.append("warn_scale_assumed")
    return [msg(locale, key) for key in warnings]
