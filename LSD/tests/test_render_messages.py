from __future__ import annotations

from string import Formatter

import cv2
import numpy as np

from lsd_plan.messages import CATALOGS, msg
from lsd_plan.render import render_overlay
from lsd_plan.types import Apartment


def test_catalog_keys_and_placeholders():
    def fields(message):
        return sorted(field for _, field, _, _ in Formatter().parse(message) if field is not None)

    english = CATALOGS["en"]
    assert set(CATALOGS) == {"en", "he", "uk"}
    for locale, catalog in CATALOGS.items():
        assert set(catalog) == set(english)
        for key, message in catalog.items():
            assert fields(message) == fields(english[key])
        assert "70" in msg(locale, "scale_line", px_per_m=70.0, source="PDF")
    assert msg("unknown", "warn_no_ocr") == english["warn_no_ocr"]


def test_overlay_preserves_ink_wall_bands_and_inputs():
    plan = np.full((120, 210, 3), 255, dtype=np.uint8)
    owner = np.full(plan.shape[:2], -1, dtype=np.int16)
    owner[5:115, 5:200] = 0
    plan[30, 20] = 0
    protected = np.zeros(owner.shape, dtype=bool)
    protected[:, 180:183] = True
    original = plan.copy()
    original_owner = owner.copy()
    original_protected = protected.copy()
    png = render_overlay(plan, owner, [Apartment("A1", (1,), 22.0, "high", (255, 40, 30))], protected)
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert rgb[10, 10, 0] == 255 and rgb[10, 10, 2] < 255
    assert np.array_equal(rgb[protected], original[protected])
    assert np.array_equal(rgb[owner == -1], original[owner == -1])
    assert np.all(rgb[30, 20] == 0)
    assert np.any(rgb[40:80, 40:150, 0] < 255)
    assert np.array_equal(plan, original)
    assert np.array_equal(owner, original_owner)
    assert np.array_equal(protected, original_protected)


def test_empty_overlay_encodes_an_unchanged_plan():
    plan = np.full((6, 4, 3), (12, 54, 255), dtype=np.uint8)
    png = render_overlay(plan, np.full((6, 4), -1, dtype=np.int16), [])
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert np.array_equal(rgb, plan)
