"""RED: repeated apartment layouts on the final ownership mask (not implemented yet).

Proposed API: ``lsd_plan.repeat_layouts.repeat_layouts(owner, scale)``.
  * ``owner``: int ndarray, apartment index per pixel, -1 = unowned (never modified).
  * returns ``list[list[int]]``: complete-link groups of apartment indexes whose
    full masks repeat at the same scale (translation, horizontal mirror, quarter
    rotations). Singletons are omitted, members sorted, groups ordered by first member.
  * narrow scan-strip noise (<= STRIP_OK_M) is tolerated; wider differences are not.
"""
import numpy as np
import pytest

from lsd_plan.types import Scale

PX_PER_M = 10
SCALE = Scale(float(PX_PER_M), "manual")
STRIP_OK_M = 0.3
STRIP_BAD_M = 0.6


def _repeat():
    from lsd_plan import repeat_layouts
    return repeat_layouts.repeat_layouts


def _m(metres):
    return int(round(metres * PX_PER_M))


def _rect(w, h):
    return np.ones((_m(h), _m(w)), dtype=bool)


def _l_shape(w=10, h=8, cut_w=4, cut_h=4):
    """Rectangle with the top-right corner removed."""
    mask = _rect(w, h)
    mask[: _m(cut_h), _m(w - cut_w):] = False
    return mask


def _with_bump(mask, size=2):
    """Add the same small local feature (a bump on the top-left edge)."""
    pad = _m(size)
    out = np.zeros((mask.shape[0] + pad, mask.shape[1]), dtype=bool)
    out[pad:, :] = mask
    out[:pad, :pad] = True
    return out


def _with_strip(mask, metres):
    """Scan noise: a narrow full-length strip glued to the right edge."""
    pad = _m(metres)
    out = np.zeros((mask.shape[0], mask.shape[1] + pad), dtype=bool)
    out[:, : mask.shape[1]] = mask
    out[:, mask.shape[1]:] = mask[:, -1:]
    return out


def _canvas(masks, origins=None, shape=(400, 400)):
    """Paint masks into an owner array; index = position in ``masks`` unless given."""
    owner = np.full(shape, -1, dtype=np.int32)
    indexes = origins if origins is not None else list(range(len(masks)))
    for slot, (index, mask) in enumerate(zip(indexes, masks)):
        top, left = 10 + (slot // 3) * 130, 10 + (slot % 3) * 130
        owner[top: top + mask.shape[0], left: left + mask.shape[1]][mask] = index
    return owner


def test_module_exposes_repeat_layouts():
    assert callable(_repeat())


def test_translated_copy_is_grouped():
    owner = _canvas([_l_shape(), _l_shape()])
    assert _repeat()(owner, SCALE) == [[0, 1]]


def test_horizontal_mirror_is_grouped():
    owner = _canvas([_l_shape(), np.fliplr(_l_shape())])
    assert _repeat()(owner, SCALE) == [[0, 1]]


@pytest.mark.parametrize("quarters", [1, 2, 3])
def test_quarter_rotation_is_grouped(quarters):
    owner = _canvas([_l_shape(), np.rot90(_l_shape(), quarters)])
    assert _repeat()(owner, SCALE) == [[0, 1]]


def test_three_identical_apartments_form_one_group():
    owner = _canvas([_l_shape(), np.fliplr(_l_shape()), _l_shape()])
    assert _repeat()(owner, SCALE) == [[0, 1, 2]]


def test_unrelated_apartments_are_not_grouped():
    owner = _canvas([_l_shape(), _rect(6, 5)])
    assert _repeat()(owner, SCALE) == []


def test_similar_area_different_l_shapes_do_not_match():
    fat = _l_shape(10, 8, 4, 4)       # 64 m2, compact L
    thin = _l_shape(10, 8, 8, 2)      # 64 m2, thin-armed L
    assert fat.sum() == thin.sum()
    owner = _canvas([fat, thin])
    assert _repeat()(owner, SCALE) == []


def test_one_shared_local_feature_is_not_enough():
    wide = _with_bump(_rect(12, 5))
    tall = _with_bump(_rect(6, 9))
    owner = _canvas([wide, tall])
    assert _repeat()(owner, SCALE) == []


def test_same_shape_at_different_size_is_not_a_repeat():
    big = np.kron(_l_shape(), np.ones((2, 2), dtype=bool))
    owner = _canvas([_l_shape(), big])
    assert _repeat()(owner, SCALE) == []


def test_narrow_scan_strip_is_tolerated():
    owner = _canvas([_l_shape(), _with_strip(_l_shape(), STRIP_OK_M)])
    assert _repeat()(owner, SCALE) == [[0, 1]]


def test_wide_strip_is_not_tolerated():
    owner = _canvas([_l_shape(), _with_strip(_l_shape(), STRIP_BAD_M)])
    assert _repeat()(owner, SCALE) == []


def test_transitive_near_chain_with_nonmatching_ends_is_not_merged():
    a = _l_shape()
    b = _with_strip(a, STRIP_OK_M)
    c = _with_strip(a, STRIP_BAD_M)
    assert _repeat()(_canvas([b, c]), SCALE) == [[0, 1]]   # neighbours match
    owner = _canvas([a, b, c])
    groups = _repeat()(owner, SCALE)
    assert all(not {0, 2} <= set(group) for group in groups)
    assert groups == [[0, 1]]            # deterministic greedy complete-link: 2 stays alone


def test_chain_order_decides_deterministically():
    a = _l_shape()
    b = _with_strip(a, STRIP_OK_M)
    c = _with_strip(a, STRIP_BAD_M)
    owner = _canvas([c, b, a])
    assert _repeat()(owner, SCALE) == [[0, 1]]


def test_indexes_come_from_owner_labels_not_positions():
    owner = _canvas([_l_shape(), _rect(6, 5), np.fliplr(_l_shape())], origins=[2, 5, 9])
    assert _repeat()(owner, SCALE) == [[2, 9]]


def test_groups_sorted_and_ordered_by_first_member():
    rect, ell = _rect(7, 4), _l_shape()
    owner = _canvas([rect, ell, np.fliplr(ell), rect, ell, rect], shape=(400, 400))
    assert _repeat()(owner, SCALE) == [[0, 3, 5], [1, 2, 4]]


def test_result_is_deterministic_and_input_untouched():
    owner = _canvas([_l_shape(), np.rot90(_l_shape()), _rect(5, 5)])
    before = owner.copy()
    first = _repeat()(owner, SCALE)
    second = _repeat()(owner, SCALE)
    assert first == second == [[0, 1]]
    assert np.array_equal(owner, before)


def test_empty_or_single_apartment_gives_no_groups():
    assert _repeat()(np.full((50, 50), -1, dtype=np.int32), SCALE) == []
    assert _repeat()(_canvas([_l_shape()]), SCALE) == []
