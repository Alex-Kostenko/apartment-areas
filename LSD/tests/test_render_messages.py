from __future__ import annotations

from dataclasses import replace
from string import Formatter

import cv2
import numpy as np

from lsd_plan.messages import CATALOGS, msg
from lsd_plan.render import render_overlay
from lsd_plan.room_label_box import safe_label_box, shift_label_boxes
from lsd_plan.types import Apartment, RoomArea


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


def _decode(png: bytes) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def test_room_labels_and_total_render_independently():
    plan = np.full((140, 300, 3), 255, dtype=np.uint8)
    owner = np.full(plan.shape[:2], -1, dtype=np.int16)
    owner[10:130, 10:290] = 0
    protected = np.zeros(owner.shape, dtype=bool)
    protected[:, 148:152] = True
    rooms = (RoomArea(1, 12.3, label_box=(20, 20, 100, 40)),
             RoomArea(2, 8.4, label_box=(160, 20, 240, 40)))
    apartment = Apartment("A1", (1, 2), 20.7, "high", (255, 40, 30), room_areas=rooms)
    original = plan.copy()
    base = _decode(render_overlay(plan, owner, [replace(apartment, room_areas=())], protected, 70.0))
    full = _decode(render_overlay(plan, owner, [apartment], protected, 70.0))
    changed = np.any(full != base, axis=2)
    for x0, y0, x1, y1 in (r.label_box for r in rooms):
        assert changed[y0:y1, x0:x1].any()            # each room badge renders
        assert np.any(np.all(full[y0:y1, x0:x1] < 80, axis=2))  # dark text ink
    box_mask = np.zeros_like(changed)
    for x0, y0, x1, y1 in (r.label_box for r in rooms):
        box_mask[y0:y1, x0:x1] = True
    total_ink = np.all(full < 80, axis=2) & ~box_mask & (owner == 0) & ~protected
    assert total_ink.any()                            # total text lives outside the room badges
    assert not (changed & box_mask & protected).any()
    assert np.array_equal(full[protected], original[protected])
    assert np.array_equal(full[owner == -1], original[owner == -1])
    assert np.array_equal(plan, original)


def test_label_box_stays_inside_room_and_shifts_with_panel():
    room = np.zeros((60, 200), dtype=bool)
    room[10:50, 20:180] = True
    room[:, 90:100] = False                           # wall splits the room
    box = safe_label_box(room[:, :90], 5, 7, 20)
    assert box is not None
    x0, y0, x1, y1 = box
    assert room[y0 - 7:y1 - 7, x0 - 5:x1 - 5].all()
    assert safe_label_box(np.ones((5, 5), dtype=bool), 0, 0, 20) is None
    moved, = shift_label_boxes([Apartment("A", (1,), 1.0, "high", (0, 0, 0),
                                          room_areas=(RoomArea(1, 1.0, label_box=box),))], 100, 50)
    assert moved.room_areas[0].label_box == (x0 + 100, y0 + 50, x1 + 100, y1 + 50)


def test_narrow_tall_room_gets_rotated_label():
    room = np.zeros((140, 80), dtype=bool)
    room[10:130, 30:46] = True                        # 16 px wide, 120 px tall service room
    assert safe_label_box(room, 0, 0, 20, 11) is not None
    x0, y0, x1, y1 = safe_label_box(room, 0, 0, 20, 11)
    assert y1 - y0 > x1 - x0 >= 11                    # vertical box, short side holds the text
    assert room[y0:y1, x0:x1].all()

    plan = np.full((140, 80, 3), 255, dtype=np.uint8)
    owner = np.where(room, 0, -1).astype(np.int16)
    apartment = Apartment("A1", (1,), 1.9, "high", (255, 40, 30),
                          room_areas=(RoomArea(1, 1.9, label_box=(x0, y0, x1, y1)),))
    out = _decode(render_overlay(plan, owner, [apartment], None, 70.0))
    ink = np.all(out < 80, axis=2)[y0:y1, x0:x1]
    rows, cols = np.nonzero(ink)
    assert ink.any()
    assert rows.max() - rows.min() > cols.max() - cols.min()  # text runs along the tall axis
    assert np.array_equal(out[~room], plan[~room])    # nothing leaks outside the room


def test_empty_overlay_encodes_an_unchanged_plan():
    plan = np.full((6, 4, 3), (12, 54, 255), dtype=np.uint8)
    png = render_overlay(plan, np.full((6, 4), -1, dtype=np.int16), [])
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert np.array_equal(rgb, plan)
