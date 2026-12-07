"""Meaning of the words read from a plan: kitchens, shared rooms and printed floor areas ("B.F. 16.50 m2")."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import numpy as np

from ocr import Word

KITCHEN = ("kuche", "kueche", "kitchen")
COMMON = ("treppenhaus", "treppe", "podest")
MIN_WORD_RATIO = 0.74
AREA_NUMBER = re.compile(r"^(\d{1,3})[.,:](\d{1,2})(.*)$")
AREA_UNIT = re.compile(r"^(?:[mrn](?:[²2?*%}])?|rn[²2?*%}]|[8B]2)[.,;]*$", re.I)
FLOOR = {"bf", "b0f", "bp"}
WINDOW = {"ff", "fp", "pf", "ef", "fb"}
UNIT_GAP_HEIGHTS = 4.0
MIN_PRINTED_M2 = 1.5
MAX_PRINTED_M2 = 120.0
PRINTED_RATIO = (0.6, 1.7)
LOOK_AROUND = 1.2


def _plain(text: str) -> str:
    folded = unicodedata.normalize("NFD", text.lower())
    return re.sub(r"[^a-z]", "", "".join(c for c in folded if not unicodedata.combining(c)))


def _like(text: str, words: tuple[str, ...]) -> bool:
    plain = _plain(text)
    return len(plain) >= 4 and any(SequenceMatcher(None, plain, word).ratio() >= MIN_WORD_RATIO for word in words)


@dataclass
class RoomText:
    kitchen: bool = False
    common: bool = False
    printed: list[float] = field(default_factory=list)


def _area_kind(prefix: str) -> str:
    compact = re.sub(r"[^a-z0-9]", "", prefix.lower()).replace("8", "b")
    if compact in FLOOR:
        return "floor"
    if compact in WINDOW:
        return "window"
    return ""


def _area_candidates(words: list[Word]) -> list[tuple[Word, float, bool]]:
    """Read floor-area values, retaining whether the B.F. prefix was recognized."""
    candidates = []
    for word in words:
        before = word.line[:word.line_index]
        after = word.line[word.line_index + 1:] if word.line else ()
        token = word.text.lstrip("('")
        inline = re.match(r"^([BFP8E][. :]*[FPB][. :]*)", token, re.I)
        if inline:
            before = (*before, inline[0])
            token = token[inline.end():]
        found = AREA_NUMBER.match(token)
        if not found:
            continue
        neighbors = [] if word.line else [other for other in words if other is not word
                     and abs(other.y - word.y) <= word.height * 0.6
                     and abs(other.x - word.x) <= UNIT_GAP_HEIGHTS * word.height]
        if neighbors:
            nearest_left = max((w for w in neighbors if w.x < word.x), key=lambda w: w.x, default=None)
            nearest_right = min((w for w in neighbors if w.x > word.x), key=lambda w: w.x, default=None)
            before = (nearest_left.text,) if nearest_left else ()
            after = (nearest_right.text,) if nearest_right else ()
        prefix = _area_kind(before[-1]) if before else ""
        if not prefix and len(before) > 1:
            prefix = _area_kind("".join(before[-2:]))
        if prefix == "window":
            continue
        tail = found[3].strip(" .,:;")
        unit = bool(AREA_UNIT.fullmatch(tail) or (not tail and after and AREA_UNIT.fullmatch(after[0])))
        if prefix == "floor" or unit:
            candidates.append((word, float(f"{found[1]}.{found[2]}"), prefix == "floor"))
    return candidates


def _printed_values(words: list[Word]) -> list[tuple[Word, float]]:
    return sorted(((word, value) for word, value, _ in _area_candidates(words)),
                  key=lambda item: (round(item[0].y / 6), item[0].x))


def reading_score(words: list[Word]) -> int:
    """Plan-specific evidence used to choose the upright orientation of a diagonal wing."""
    labeled = {"zimmer", "wohnzimmer", "esszimmer", "studio", "bad", "diele", "vorplatz", "entree"}
    captions = {(round(word.x / 15), round(word.y / 15)) for word in words
                if _plain(word.text) in labeled or _like(word.text, KITCHEN + COMMON)}
    floors = {(round(word.x / 15), round(word.y / 15)) for word, _, explicit in _area_candidates(words) if explicit}
    return len(captions) + 2 * len(floors)


def room_texts(words: list[Word], labels: np.ndarray, scale: tuple[float, float],
               area_m2: dict[int, float]) -> dict[int, RoomText]:
    """Texts per room. `scale` maps word coordinates to `labels` coordinates; printed areas far from the measured
    room area are read errors or window areas ("F.F.") and are dropped."""
    texts: dict[int, RoomText] = {}
    known = np.zeros(int(labels.max()) + 1, bool)
    known[list(area_m2)] = True

    def room_of(word: Word) -> int:
        """Room under the word; kitchen hatching makes the pixels at the word wall-like, so look around it."""
        x, y = int(word.x * scale[0]), int(word.y * scale[1])
        reach = max(2, round(word.height * scale[1] * LOOK_AROUND))
        window = labels[max(0, y - reach):y + reach + 1, max(0, x - reach):x + reach + 1]
        found = window[known[window]] if window.size else window
        return int(np.bincount(found).argmax()) if found.size else 0

    for word in words:
        room = room_of(word)
        if room not in area_m2:
            continue
        entry = texts.setdefault(room, RoomText())
        entry.kitchen |= _like(word.text, KITCHEN)
        entry.common |= _like(word.text, COMMON)
    readings: dict[int, list[tuple[Word, float, bool]]] = {}
    for word, value, explicit in _area_candidates(words):
        room = room_of(word)
        measured = area_m2.get(room)
        if measured and MIN_PRINTED_M2 <= value <= MAX_PRINTED_M2 \
                and PRINTED_RATIO[0] <= value / measured <= PRINTED_RATIO[1]:
            readings.setdefault(room, []).append((word, value, explicit))
    for room, candidates in readings.items():
        _, value, _ = min(candidates, key=lambda item: (
            not item[2], abs(item[1] / area_m2[room] - 1) + (100 - item[0].confidence) * 0.002,
        ))
        texts.setdefault(room, RoomText()).printed.append(value)
    return texts


def printed_area(entry: RoomText) -> float | None:
    """The floor area of a room: the largest accepted printed value (window areas are smaller)."""
    return max(entry.printed) if entry.printed else None
