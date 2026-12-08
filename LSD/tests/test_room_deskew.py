import cv2
import numpy as np
import pytest

from lsd_plan.room_deskew import deskew_trials, local_deskew_angle, needs_deskew
from lsd_plan.types import Word


def _word(text: str, x: float) -> Word:
    return Word(text=text, x0=x, y0=1, x1=x + 1, y1=2, conf=90.0)


def test_needs_deskew_requires_living():
    rooms = np.ones((4, 40), dtype=int)
    words = [_word("Küche", 2), _word("Bad", 6)]
    assert needs_deskew(rooms, words)
    assert not needs_deskew(rooms, words + [_word("Wohnzimmer", 10)])


def test_trials_cover_both_signs_and_complement():
    trials = deskew_trials(np.deg2rad(30.0))
    assert trials[:2] == pytest.approx([30.0, -30.0])
    assert np.allclose(trials[2:], [-60.0, 60.0])


def test_local_axis_used_when_no_projected_angles():
    inside = np.zeros((200, 200), dtype=np.uint8)
    box = np.array([[60, 20], [180, 80], [150, 140], [30, 80]], dtype=np.int32)
    cv2.fillPoly(inside, [box], 1)
    angle = local_deskew_angle(inside.astype(bool), ())
    assert angle is not None and abs(np.rad2deg(angle)) <= 45.0


def test_upright_flat_is_not_deskewed():
    inside = np.zeros((100, 100), dtype=bool)
    inside[10:90, 10:90] = True
    assert local_deskew_angle(inside, ()) is None


def test_merge_known_caption_displaces_confident_noise():
    from lsd_plan.room_deskew import merge_words
    noise = Word(text="xq", x0=1, y0=1, x1=3, y1=2, conf=95.0)
    zimmer = Word(text="Zimmer", x0=1, y0=1, x1=3, y1=2, conf=60.0)
    assert merge_words([noise], [zimmer]) == [zimmer]


def test_merge_keeps_original_typed_word_against_other_type():
    from lsd_plan.room_deskew import merge_words
    kitchen = Word(text="Küche", x0=1, y0=1, x1=3, y1=2, conf=50.0)
    bath = Word(text="Bad", x0=1, y0=1, x1=3, y1=2, conf=99.0)
    assert merge_words([kitchen], [bath]) == [kitchen]


def test_score_prefers_more_captioned_rooms():
    from lsd_plan.room_deskew import _score
    rooms = np.ones((4, 40), dtype=int)
    rooms[:, 20:] = 2
    one = [_word("Küche", 2), _word("Küche", 6)]
    two = [_word("Küche", 2), _word("Zimmer", 25)]
    assert _score(rooms, two) > _score(rooms, one)
