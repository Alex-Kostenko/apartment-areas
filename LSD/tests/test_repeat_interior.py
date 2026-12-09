"""Interior wall evidence for repeated-apartment candidates.

Geometry alone cannot prove that same-footprint apartments are partitioned alike, so
``repeat_layouts(owner, scale, walls)`` also needs matching persistent interior walls.
"""
import numpy as np
import pytest

from lsd_plan import repeat_interior as RI
from lsd_plan.repeat_layouts import _suppress_spurs, repeat_layouts
from lsd_plan.types import Scale

PX = 10
SCALE = Scale(float(PX), "manual")
PAD = 5                       # exterior wall ring thickness in px
THICK = 2                     # interior wall thickness in px


def _m(metres):
    return int(round(metres * PX))


def _rect(w=10, h=8, notch=None):
    """Footprint mask; ``notch`` = (x0, x1, depth) cut out of the top edge, metres."""
    mask = np.ones((_m(h), _m(w)), dtype=bool)
    if notch:
        x0, x1, depth = notch
        mask[: _m(depth), _m(x0): _m(x1)] = False
    return mask


def _apartment(mask, segments):
    """(mask, walls) with exterior ring and interior ``segments`` carved out of the mask.

    segment = ('v', x_m, y0_m, y1_m) or ('h', y_m, x0_m, x1_m); thickness THICK px.
    """
    h, w = mask.shape
    walls = np.ones((h + 2 * PAD, w + 2 * PAD), dtype=bool)
    walls[PAD: PAD + h, PAD: PAD + w] = False
    inner = mask.copy()
    for kind, at, lo, hi in segments:
        if kind == "v":
            inner[_m(lo): _m(hi), _m(at): _m(at) + THICK] = False
        else:
            inner[_m(at): _m(at) + THICK, _m(lo): _m(hi)] = False
    walls[PAD: PAD + h, PAD: PAD + w] |= ~inner & mask
    return inner, walls


LAYOUT_A = [("v", 4, 0, 3), ("v", 4, 4, 8), ("h", 5, 4, 10)]
LAYOUT_B = [("v", 2, 0, 3), ("v", 2, 4, 8), ("h", 2, 2, 10)]   # same exterior, genuinely different (non-D4) interior


def _scene(parts, shape=(400, 400)):
    owner = np.full(shape, -1, dtype=np.int32)
    walls = np.zeros(shape, dtype=bool)
    for slot, (index, (inner, w)) in enumerate(parts):
        top, left = 10 + (slot // 3) * 130, 10 + (slot % 3) * 130
        walls[top: top + w.shape[0], left: left + w.shape[1]] |= w
        owner[top + PAD: top + PAD + inner.shape[0], left + PAD: left + PAD + inner.shape[1]][inner] = index
    return owner, walls


def _flip(part):
    return np.fliplr(part[0]), np.fliplr(part[1])


def test_same_partitioning_translated_is_grouped():
    a = _apartment(_rect(), LAYOUT_A)
    owner, walls = _scene([(0, a), (1, a)])
    assert repeat_layouts(owner, SCALE, walls) == [[0, 1]]


def test_mirrored_partitioning_uses_the_same_transform_for_walls():
    a = _apartment(_rect(), LAYOUT_A)
    owner, walls = _scene([(0, a), (1, _flip(a))])
    assert repeat_layouts(owner, SCALE, walls) == [[0, 1]]


def test_same_exterior_moved_walls_is_rejected_with_walls_but_a_candidate_without():
    a, b = _apartment(_rect(), LAYOUT_A), _apartment(_rect(), LAYOUT_B)
    owner, walls = _scene([(0, a), (1, b)])
    assert repeat_layouts(owner, SCALE) == [[0, 1]]          # geometry-only candidate
    assert repeat_layouts(owner, SCALE, walls) == []         # interiors differ


def test_mirror_does_not_hide_mismatched_walls():
    a, b = _apartment(_rect(), LAYOUT_A), _apartment(_rect(), LAYOUT_B)
    owner, walls = _scene([(0, a), (1, _flip(b))])
    assert repeat_layouts(owner, SCALE, walls) == []


def test_absent_interior_evidence_is_rejected():
    bare = _apartment(_rect(), [])
    owner, walls = _scene([(0, bare), (1, bare)])
    assert repeat_layouts(owner, SCALE) == [[0, 1]]
    assert repeat_layouts(owner, SCALE, walls) == []


def test_evidence_on_one_side_only_is_rejected():
    owner, walls = _scene([(0, _apartment(_rect(), LAYOUT_A)), (1, _apartment(_rect(), []))])
    assert repeat_layouts(owner, SCALE, walls) == []


def test_small_scan_offset_of_walls_is_tolerated():
    shifted = [("v", 4.1, 0, 3), ("v", 4.1, 4, 8), ("h", 5.1, 4, 10)]
    owner, walls = _scene([(0, _apartment(_rect(), LAYOUT_A)), (1, _apartment(_rect(), shifted))])
    assert repeat_layouts(owner, SCALE, walls) == [[0, 1]]


def test_walls_hugging_the_perimeter_are_not_interior_evidence():
    rim = [("v", 0.2, 0, 8), ("v", 9.5, 0, 8), ("h", 0.2, 0, 10), ("h", 7.6, 0, 10)]
    a = _apartment(_rect(), rim)
    owner, walls = _scene([(0, a), (1, a)])
    assert repeat_layouts(owner, SCALE, walls) == []


def test_small_contour_mismatch_is_allowed_only_with_matching_walls():
    a = _apartment(_rect(notch=(1, 3, 2)), LAYOUT_A)      # 5% cut at one place
    b = _apartment(_rect(notch=(4, 6, 2)), LAYOUT_A)      # 5% cut at another (not a mirror/shift of a's)
    owner, walls = _scene([(0, a), (1, b)])
    assert repeat_layouts(owner, SCALE) == []             # strict contour-only
    assert repeat_layouts(owner, SCALE, walls) == [[0, 1]]
    c = _apartment(_rect(notch=(4, 6, 2)), LAYOUT_B)
    owner, walls = _scene([(0, a), (1, c)])
    assert repeat_layouts(owner, SCALE, walls) == []


def test_large_contour_mismatch_is_rejected_despite_matching_walls():
    a = _apartment(_rect(notch=(1, 4, 2)), LAYOUT_A)      # 7.5% cut
    b = _apartment(_rect(notch=(6, 9, 2)), LAYOUT_A)
    owner, walls = _scene([(0, a), (1, b)])
    assert repeat_layouts(owner, SCALE, walls) == []


def test_walls_must_align_with_owner():
    owner, _ = _scene([(0, _apartment(_rect(), LAYOUT_A))])
    with pytest.raises(ValueError):
        repeat_layouts(owner, SCALE, np.zeros((10, 10), dtype=bool))


def test_owner_and_walls_are_untouched():
    owner, walls = _scene([(0, _apartment(_rect(), LAYOUT_A)), (1, _apartment(_rect(), LAYOUT_A))])
    before = owner.copy(), walls.copy()
    repeat_layouts(owner, SCALE, walls)
    assert np.array_equal(owner, before[0]) and np.array_equal(walls, before[1])


def test_rooms_split_by_walls_stay_in_the_shape_and_slivers_go():
    mask = np.zeros((120, 260), dtype=bool)
    mask[10:110, 10:100] = True
    mask[10:110, 102:180] = True                  # 0.2 m wall gap: same apartment
    mask[10:110, 182:250] = True
    mask[50:53, 120:123] = True                   # inside, merges
    mask[0:3, 255:258] = True                     # detached stray
    out = _suppress_spurs(mask, SCALE)
    assert out[60, 50] and out[60, 140] and out[60, 220]
    assert not out[1, 256]
    assert out[60, 101]                            # wall gap bridged in the comparison shape only
    assert not mask[60, 101]


def test_narrow_spur_is_removed_and_wide_gap_does_not_join():
    mask = np.zeros((120, 300), dtype=bool)
    mask[10:110, 10:110] = True
    mask[58:61, 110:140] = True                   # 0.3 m spur
    mask[10:19, 200:290] = True                   # separate 0.8 m2 piece far away (>0.5 m gap)
    out = _suppress_spurs(mask, SCALE)
    assert out[60, 60] and not out[59, 130] and not out[15, 250]


def test_long_strokes_drop_short_runs_and_dots():
    walls = np.zeros((100, 100), dtype=bool)
    walls[50, 10:60] = True
    walls[10, 10:15] = True
    walls[80:83, 80:83] = True
    strokes = RI.long_strokes(walls, SCALE)
    assert strokes[50, 30] and not strokes[10, 12] and not strokes[81, 81]


def test_interior_region_excludes_perimeter_band():
    region = RI.interior_region(np.ones((100, 100), dtype=bool), SCALE)
    assert region[50, 50] and not region[2, 50] and not region[50, 97]


def test_tracks_agree_needs_evidence_on_both_sides():
    cells = np.zeros((40, 40), dtype=bool)
    cells[20, 5:36] = True
    assert RI.tracks_agree(cells, cells, 3, 3, 3)
    assert not RI.tracks_agree(cells, np.zeros_like(cells), 3, 3, 3)
    assert not RI.tracks_agree(np.zeros_like(cells), np.zeros_like(cells), 3, 3, 3)


def _with_spur(mask, length=2.0, width=1.0, top=1.0):
    """Wide owned spur on the right edge (survives spur suppression), enlarging the bbox."""
    out = np.zeros((mask.shape[0], mask.shape[1] + _m(length)), dtype=bool)
    out[:, : mask.shape[1]] = mask
    out[_m(top): _m(top + width), mask.shape[1]:] = True
    return out


def test_stray_owned_spur_enlarging_bbox_is_tolerated_with_walls_only():
    a = _apartment(_rect(), LAYOUT_A)
    b = _apartment(_with_spur(_rect()), LAYOUT_A)              # bbox 20% wider than a
    owner, walls = _scene([(0, a), (1, b)])
    assert repeat_layouts(owner, SCALE) == []                  # strict dims in geometry-only
    assert repeat_layouts(owner, SCALE, walls) == [[0, 1]]


def test_broad_dim_prefilter_still_rejects_large_extent_or_area_difference():
    a = _apartment(_rect(), LAYOUT_A)
    wide = _apartment(_with_spur(_rect(), length=3.5), LAYOUT_A)    # +35% extent
    owner, walls = _scene([(0, a), (1, wide)])
    assert repeat_layouts(owner, SCALE, walls) == []
    tall = _apartment(_rect(10, 11), LAYOUT_A)                      # +37% height
    owner, walls = _scene([(0, a), (1, tall)])
    assert repeat_layouts(owner, SCALE, walls) == []


def _line_tracks(extra):
    cells = np.zeros((40, 140), dtype=bool)
    cells[20, 5:105] = True
    other = cells.copy()
    other[30, 5: 5 + extra] = True
    return cells, other


def test_unilateral_extra_track_needs_near_identical_outline():
    a, b = _line_tracks(30)                                     # coverage 1.0 vs 100/130 = .77
    assert not RI.tracks_agree(a, b, 3, 3, 3)
    assert not RI.tracks_agree(a, b, 3, 3, 3, iou=0.97)
    assert RI.tracks_agree(a, b, 3, 3, 3, iou=0.984)


def test_unilateral_extra_track_too_large_is_rejected_even_with_good_outline():
    a, b = _line_tracks(50)                                     # min coverage .667 < .76
    assert not RI.tracks_agree(a, b, 3, 3, 3, iou=0.99)


def test_cropped_footprint_equals_full_frame_morphology():
    from lsd_plan.repeat_layouts import _downsample, _footprint
    owner = np.full((200, 300), -1, dtype=np.int32)
    owner[10:110, 10:100] = 3
    owner[10:110, 102:150] = 3                                  # wall-width gap, bridged
    owner[58:61, 150:170] = 3                                   # narrow spur
    owner[10:110, 100:102] = 4                                  # neighbour in the gap blocks closing
    owner[150:190, 20:200] = 7                                  # unrelated apartment
    full = _suppress_spurs(owner == 3, SCALE, (owner >= 0) & (owner != 3))
    rows, cols = np.where(full)
    expect = _downsample(full[rows.min(): rows.max() + 1, cols.min(): cols.max() + 1], SCALE) >= 0.5
    assert np.array_equal(_footprint(3, owner, SCALE, None).sil, expect)
