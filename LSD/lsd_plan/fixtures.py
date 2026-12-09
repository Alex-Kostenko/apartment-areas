"""Scale-aware fixture outlines and private room classification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import cv2
import numpy as np

from . import config as C
from .ocr import is_bathroom, is_kitchen
from .types import Scale, Word

FixtureKind = Literal["bathtub", "wc", "basin", "stove", "counter"]
RoomKind = Literal["bathroom", "kitchen", "unknown"]


@dataclass(frozen=True)
class Fixture:
    kind: FixtureKind
    center: tuple[float, float]
    outline: tuple[tuple[float, float], ...]


def _within(size: tuple[float, float], limits: tuple) -> bool:
    return all(lo <= value <= hi for value, (lo, hi) in zip(size, limits))


def _line_share(mask: np.ndarray, start: np.ndarray, end: np.ndarray,
                interval: tuple[float, float]) -> float:
    steps = np.linspace(*interval, C.STOVE_DIAGONAL_SAMPLES)[:, None]
    points = start + steps * (end - start)
    x, y = np.rint(points).astype(int).T
    return float(mask[y.clip(0, mask.shape[0] - 1), x.clip(0, mask.shape[1] - 1)].mean())


def _stove_mark(near_ink: np.ndarray, corners: np.ndarray) -> bool:
    if not all(_line_share(near_ink, corners[i], corners[i + 2], arm) >= C.STOVE_DIAGONAL_MIN_SHARE
               for i in range(2) for arm in C.STOVE_DIAGONAL_ARMS):
        return False
    return all(_line_share(near_ink, corners[i], corners[(i + 1) % 4], (0, 1))
               >= C.STOVE_OUTLINE_MIN_SHARE for i in range(4))


def _outline_kind(size: tuple[float, float], fill: float,
                  near_ink: np.ndarray, corners: np.ndarray) -> FixtureKind | None:
    if _within(size, C.BATHTUB_SIZE_M) and fill >= C.FIXTURE_OVAL_FILL[0]:
        return "bathtub"
    if _within(size, C.TOILET_SIZE_M) and C.FIXTURE_OVAL_FILL[0] <= fill < C.FIXTURE_OVAL_FILL[1]:
        return "wc"
    if (_within(size, C.STOVE_SIZE_M) and size[1] <= C.STOVE_MAX_ASPECT * size[0]
            and _stove_mark(near_ink, corners)):
        return "stove"
    if fill >= C.FIXTURE_RECT_MIN_FILL and _within(size, C.COUNTER_SIZE_M):
        return "counter"
    if _within(size, C.BASIN_SIZE_M) and fill >= C.FIXTURE_OVAL_FILL[0]:
        return "basin"
    return None


def detect_fixtures(ink: np.ndarray, scale: Scale) -> tuple[Fixture, ...]:
    """Find closed ink outlines. Minimum-area boxes work in any orientation."""
    reach = scale.px(C.STOVE_DIAGONAL_REACH_M)
    near_ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2))
    size = scale.px(C.FIXTURE_CONTOUR_JOIN_M)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    bath_join = scale.px(C.BATHTUB_CONTOUR_JOIN_M)
    bath_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((bath_join, bath_join), np.uint8))
    contours = ((contour, bath_only) for image, bath_only in ((ink, False), (closed, False), (bath_closed, True))
                for contour in cv2.findContours(image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0])
    found = []
    for contour, bath_only in contours:
        rect = cv2.minAreaRect(contour)
        width, length = sorted(rect[1])
        if width == 0 or length == 0:
            continue
        corners = cv2.boxPoints(rect)
        kind = _outline_kind((scale.m(width), scale.m(length)),
                             cv2.contourArea(contour) / (width * length), near_ink, corners)
        if kind is not None and (not bath_only or kind == "bathtub"):
            found.append(Fixture(kind, rect[0], tuple(map(tuple, corners))))
    priority = ("bathtub", "stove", "wc", "counter", "basin")
    distinct = []
    for fixture in sorted(found, key=lambda item: priority.index(item.kind)):
        if not any(np.linalg.norm(np.subtract(fixture.center, other.center))
                   <= scale.px(C.FIXTURE_DUPLICATE_M) for other in distinct):
            distinct.append(fixture)
    return tuple(distinct)


def classify_room(fixtures: Iterable[Fixture], words: Iterable[Word | str] = ()) -> RoomKind:
    """Prefer explicit room captions. Require corroboration for ambiguous basins."""
    captions = tuple(words)
    kinds = {item.kind for item in fixtures}
    if any(map(is_bathroom, captions)):
        return "bathroom"
    if any(map(is_kitchen, captions)):
        return "kitchen"
    if {"bathtub", "wc"} <= kinds:
        return "bathroom"
    if "stove" in kinds:
        return "kitchen"
    if "bathtub" in kinds or {"wc", "basin"} <= kinds:
        return "bathroom"
    if {"counter", "basin"} <= kinds:
        return "kitchen"
    return "unknown"


def _fixture_axis(bath: Fixture) -> np.ndarray:
    corners = np.asarray(bath.outline)
    axis = max(np.roll(corners, 1, axis=0) - corners, key=np.linalg.norm)
    return axis / np.linalg.norm(axis)


def _sanitary_neighbors(bath: Fixture, fixtures: tuple[Fixture, ...], scale: Scale
                        ) -> Iterable[tuple[Fixture, np.ndarray, float]]:
    axis = _fixture_axis(bath)
    cross = np.array((-axis[1], axis[0]))
    for item in fixtures:
        if item.kind not in ("wc", "basin"):
            continue
        shift = np.subtract(item.center, bath.center)
        limits = C.SANITARY_ROW_SPACING_M if item.kind == "wc" else C.SANITARY_BASIN_SPACING_M
        low, high = limits
        if low <= scale.m(abs(shift @ axis)) <= high and abs(shift @ cross) <= scale.px(C.SANITARY_ROW_OFFSET_M):
            yield item, axis if shift @ axis > 0 else -axis, (
                C.SANITARY_BASIN_FORWARD_M if item.kind == "basin" else 0.0)


def sanitary_bridge_zone(fixtures: tuple[Fixture, ...], shape: tuple[int, int],
                         scale: Scale) -> np.ndarray:
    """Where stacked sanitary outlines can provide false jambs for inferred swings."""
    zone = np.zeros(shape, dtype=np.uint8)
    for bath in (item for item in fixtures if item.kind == "bathtub"):
        neighbors = tuple(_sanitary_neighbors(bath, fixtures, scale))
        for item, axis, forward in neighbors:
            if item.kind == "basin" and any(other.kind == "wc" for other, _, _ in neighbors):
                continue
            cross = np.array((-axis[1], axis[0]))
            center = np.asarray(bath.center)
            ends = np.concatenate((bath.outline, item.outline)) - center
            along, across = ends @ axis, ends @ cross
            margin = scale.px(C.SANITARY_BRIDGE_MARGIN_M)
            end = scale.px(C.SANITARY_BRIDGE_END_MARGIN_M)
            a0, a1 = along.min() - end, along.max() + end + forward * scale.px_per_m
            b0, b1 = across.min() - margin, across.max() + margin
            polygon = [center + a * axis + b * cross for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
            cv2.fillConvexPoly(zone, np.rint(polygon).astype(np.int32), 1)
    return zone


def fixture_cores(fixtures: tuple[Fixture, ...], shape: tuple[int, int], scale: Scale) -> np.ndarray:
    """A door chord cannot run through the interior of a fixture."""
    mask = np.zeros(shape, dtype=np.uint8)
    for fixture in fixtures:
        cv2.fillConvexPoly(mask, np.rint(fixture.outline).astype(np.int32), 1)
    inset = scale.px(C.SWING_FIXTURE_CORE_INSET_M)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inset + 1,) * 2)
    return cv2.erode(mask, kernel)
