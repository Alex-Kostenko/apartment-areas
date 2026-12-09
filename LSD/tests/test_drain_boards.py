"""Synthetic kitchen fixtures beside a double partition, and a stair flight."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from lsd_plan.drain_boards import detect_drain_boards, fill_drain_boards
from lsd_plan.segments import detect_segments
from lsd_plan.stairs import detect_stairs
from lsd_plan.types import Scale


def _counter(angle: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ink = np.zeros((220, 220), np.uint8)
    cv2.rectangle(ink, (85, 60), (125, 166), 1, 1)
    for y in (95, 131):
        cv2.line(ink, (85, y), (125, y), 1, 1)
    for x in range(90, 125, 5):
        cv2.line(ink, (x, 95), (x, 131), 1, 1)
    partition = np.zeros_like(ink)
    partition[40:180, 125:135] = 1
    ink[partition != 0] = 1
    ink[41:179, 126:134] = 0
    transform = cv2.getRotationMatrix2D((110, 110), -np.degrees(angle), 1)
    def warp(mask: np.ndarray) -> np.ndarray:
        return cv2.warpAffine(mask, transform, (220, 220), flags=cv2.INTER_NEAREST)

    owned = np.ones_like(ink)
    owned[95:132, 85:126] = 0
    owned[partition != 0] = 0
    return warp(ink), warp(partition).astype(bool), warp(owned).astype(np.int32) - 1


@pytest.mark.parametrize("degrees", (0, 41, -45))
def test_hatched_counter_cell_recovers_paper_beside_white_partition(degrees: int) -> None:
    angle = float(np.deg2rad(degrees))
    scale = Scale(70)
    ink, partition, owner = _counter(angle)
    original = owner.copy()
    gray = 255 - 150 * ink
    stairs, count = detect_stairs(detect_segments(gray, scale), scale, (angle,), shape=ink.shape)
    assert count == 0
    assert len(detect_drain_boards(ink, scale, (angle,))) == 1
    result, preserve = fill_drain_boards(owner, gray, ink, partition, stairs != 0, scale, (angle,))
    core = np.s_[105:115, 103:113]
    paper = ink[core] == 0
    assert np.all(result[core][paper] == 0)
    assert np.all(preserve[core][~paper])
    assert np.all(result[partition] == -1)
    np.testing.assert_array_equal(owner, original)


def test_real_stair_flight_does_not_become_a_drain_board() -> None:
    scale = Scale(70)
    ink = np.zeros((380, 320), np.uint8)
    cv2.rectangle(ink, (100, 90), (184, 279), 1, 1)
    for y in range(90, 280, 21):
        cv2.line(ink, (100, y), (184, y), 1, 1)
    gray = 255 - 150 * ink
    stairs, count = detect_stairs(detect_segments(gray, scale), scale, (0.0,), shape=ink.shape)
    assert count == 1
    assert not detect_drain_boards(ink, scale, (0.0,))
    owner = np.where(stairs != 0, -1, 0)
    result, preserve = fill_drain_boards(owner, gray, ink, np.zeros_like(ink, bool),
                                         stairs != 0, scale, (0.0,))
    assert (result[stairs != 0] == -1).all()
    assert not preserve.any()
