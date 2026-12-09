"""Fixture recognition and room classification without OCR."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from lsd_plan.fixtures import classify_room, detect_fixtures
from lsd_plan.types import Scale

SCALE = Scale(100)
CENTER = (150, 150)


def _draw_fixture(kind: str, angle: float) -> np.ndarray:
    ink = np.zeros((300, 300), dtype=np.uint8)
    x, y = CENTER
    if kind == "bathtub":
        cv2.rectangle(ink, (x - 37, y - 84), (x + 37, y + 84), 1, 2)
        cv2.rectangle(ink, (x - 31, y - 78), (x + 31, y + 78), 1, 2)
    elif kind == "wc":
        cv2.ellipse(ink, CENTER, (29, 19), 0, 0, 360, 1, 2)
    elif kind == "basin":
        cv2.rectangle(ink, (x - 24, y - 16), (x + 24, y + 16), 1, 2)
    elif kind == "counter":
        cv2.rectangle(ink, (x - 43, y - 28), (x + 43, y + 28), 1, 2)
    elif kind == "stove":
        cv2.rectangle(ink, (x - 29, y - 29), (x + 29, y + 29), 1, 2)
        cv2.line(ink, (x - 27, y - 27), (x + 27, y + 27), 1, 2)
        cv2.line(ink, (x - 27, y + 27), (x + 27, y - 27), 1, 2)
    elif kind == "room":
        cv2.rectangle(ink, (20, 20), (280, 280), 1, 3)
    transform = cv2.getRotationMatrix2D(CENTER, angle, 1)
    return cv2.warpAffine(ink, transform, ink.shape, flags=cv2.INTER_NEAREST)


@pytest.mark.parametrize("angle", (0, 41, -45))
@pytest.mark.parametrize(("symbol", "room"), (
    ("bathtub", "bathroom"), ("wc", "unknown"), ("basin", "unknown"),
    ("stove", "kitchen"), ("counter", "unknown"), ("room", "unknown"),
))
def test_fixture_and_room_kind(symbol: str, room: str, angle: float) -> None:
    ink = _draw_fixture(symbol, angle)
    fixtures = detect_fixtures(ink, SCALE)
    assert {item.kind for item in fixtures} == ({symbol} if symbol != "room" else set())
    assert classify_room(fixtures) == room


@pytest.mark.parametrize("angle", (0, 41, -45))
def test_classification_from_fixture_combinations(angle: float) -> None:
    bath = np.hstack((_draw_fixture("wc", angle), _draw_fixture("basin", angle)))
    kitchen = np.hstack((_draw_fixture("counter", angle), _draw_fixture("basin", angle)))
    assert classify_room(detect_fixtures(bath, SCALE)) == "bathroom"
    assert classify_room(detect_fixtures(kitchen, SCALE)) == "kitchen"


@pytest.mark.parametrize("label", ("Bad", "W.C.", "WC", "Dusche", "Bath", "W. C./Bad"))
def test_bathroom_caption(label: str) -> None:
    assert classify_room((), (label,)) == "bathroom"


def test_kitchen_caption() -> None:
    assert classify_room((), ("Küche",)) == "kitchen"
