"""Регресії з ревʼю користувача (example2): кути 90°, білі перегородки, кухонні столи, ванна/санвузол, ніша шафи.
Кожен сценарій — у нормальній, дзеркальній і повернутій (41°, як діагональні крила) орієнтації."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from lsd_plan.options import AnalyzeOptions
from lsd_plan.pipeline import analyze_path
from tests.plan_fixture import OUTER_WALL_M, PX_PER_M, SIZE_M, build

T = OUTER_WALL_M
W, H = SIZE_M
ORIENTATIONS = [(0.0, False), (0.0, True), (41.0, False), (-45.0, True)]
_cache = {}


def _owner(tmp_path_factory, angle, mirror):
    key = (angle, mirror)
    if key not in _cache:
        fx = build(angle, mirror)
        path = tmp_path_factory.mktemp("plan") / "plan.png"
        cv2.imwrite(str(path), fx.image)
        res = analyze_path(str(path), AnalyzeOptions(ocr=False, px_per_m=PX_PER_M))
        _cache[key] = (fx, res.owner)
    return _cache[key]


def _filled(owner, fx, x, y, r=1):
    px, py = fx.to_px(x, y)
    patch = owner[py - r:py + r + 1, px - r:px + r + 1]
    return bool((patch >= 0).all())


def _white(owner, fx, x, y):
    px, py = fx.to_px(x, y)
    return bool(owner[py, px] < 0)


# 0.08 м від стін: проба не торкається антиаліасованих країв ліній (чорнило не фарбується), але
# заокруглений/зрізаний кут (≥0.2 м) усе одно провалить тест.
C = 0.08
CORNERS = {
    "living bottom-left": (T + C, H - T - C),
    "living bottom-right": (5.0 - C, H - T - C),
    "living top-right": (5.0 - C, T + C),
    "kitchen top-left": (5.12 + C, T + C),
    "kitchen bottom-left": (5.12 + C, 3.5 - C),
    "bath bottom-left": (5.12 + C, H - T - C),
    "bath top-right": (W - T - C, 3.62 + C),
}
FIXTURES = {
    "counter cell": (W - T - 0.3, 0.8),
    "counter cell 2": (W - T - 0.3, 1.4),
    "hatched counter cell": (W - T - 0.3, 2.0),
    "counter cell at wall": (W - T - 0.04, 2.6),
    "bathtub inside": (7.6, 7.35),
    "bathtub rim": (6.85, 7.35),
    "wc bowl": (5.7, 4.1),
    "wardrobe niche left": (T + 0.3, T + 0.3),
    "wardrobe niche right": (T + 0.9, T + 0.3),
}
PARTITIONS = {
    "living|kitchen partition": (5.06, 2.0),
    "living|bath partition": (5.06, 7.3),
    "kitchen|bath partition": (7.0, 3.56),
}


@pytest.mark.parametrize("angle,mirror", ORIENTATIONS)
@pytest.mark.parametrize("name", list(CORNERS))
def test_room_corners_are_square(tmp_path_factory, angle, mirror, name):
    fx, owner = _owner(tmp_path_factory, angle, mirror)
    assert _filled(owner, fx, *CORNERS[name]), f"{name}: corner not filled (rounded/cut corner)"


@pytest.mark.parametrize("angle,mirror", ORIENTATIONS)
@pytest.mark.parametrize("name", list(FIXTURES))
def test_furniture_and_sanitary_are_filled(tmp_path_factory, angle, mirror, name):
    fx, owner = _owner(tmp_path_factory, angle, mirror)
    assert _filled(owner, fx, *FIXTURES[name]), f"{name}: not filled"


@pytest.mark.parametrize("angle,mirror", ORIENTATIONS)
@pytest.mark.parametrize("name", list(PARTITIONS))
def test_partitions_stay_white(tmp_path_factory, angle, mirror, name):
    fx, owner = _owner(tmp_path_factory, angle, mirror)
    assert _white(owner, fx, *PARTITIONS[name]), f"{name}: partition interior is painted"


@pytest.mark.parametrize("angle,mirror", ORIENTATIONS)
def test_whole_flat_is_one_apartment_with_plausible_area(tmp_path_factory, angle, mirror):
    fx, owner = _owner(tmp_path_factory, angle, mirror)
    ids = set(np.unique(owner[owner >= 0]).tolist())
    area = (owner >= 0).sum() / PX_PER_M ** 2
    expected = (W - 2 * T) * (H - 2 * T)
    assert len(ids) == 1, f"flat split into {len(ids)} apartments"
    assert 0.9 * expected <= area <= 1.02 * expected, f"area {area:.1f} vs {expected:.1f}"
