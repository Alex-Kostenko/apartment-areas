"""Room typing: fuzzy OCR caption first, then fixtures, then geometry (T26)."""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from . import room_config as RC

_WC_DOTTED = re.compile(r"\bw\s*\.\s*c\b", re.IGNORECASE)
_TOKEN = re.compile(r"[^\W\d_]+")


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def _allowed_edits(label: str) -> int:
    if len(label) <= RC.LABEL_EXACT_MAX_LEN:
        return 0
    return 1 if len(label) <= RC.LABEL_ONE_EDIT_MAX_LEN else RC.LABEL_MAX_EDITS


def _tokens(text: str) -> list[str]:
    text = _WC_DOTTED.sub("wc", text)
    folded = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return _TOKEN.findall(folded)


def _token_matches(token: str, label: str) -> bool:
    if token == label:
        return True
    if len(token) < RC.LABEL_MIN_TOKEN_LEN:
        return False
    return _edit_distance(token, label) <= _allowed_edits(label)


def label_type(text: str) -> str | None:
    """Room type named by one OCR text, tolerant to garbling; None for noise and area captions."""
    for token in _tokens(text):
        for room_type, labels in RC.ROOM_LABELS.items():
            if any(_token_matches(token, label) for label in labels):
                return room_type
    return None


def fixture_type(fixtures: Iterable[str]) -> str | None:
    kinds = set(fixtures)
    for required, room_type in RC.FIXTURE_RULES:
        if required <= kinds:
            return room_type
    return None


def room_type(captions: Iterable[str], fixtures: Iterable[str] = (),
              touching_rooms: int = 0, narrow: bool = False) -> str:
    """Caption beats fixtures, fixtures beat geometry; anything else stays 'other'."""
    for text in captions:
        found = label_type(text)
        if found is not None:
            return found
    by_fixture = fixture_type(fixtures)
    if by_fixture is not None:
        return by_fixture
    if narrow and touching_rooms >= RC.HALL_MIN_TOUCHING_ROOMS:
        return "hall"
    return "other"
