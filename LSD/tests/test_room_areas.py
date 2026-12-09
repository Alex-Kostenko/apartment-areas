import json

import numpy as np
import pytest

from lsd_plan.room_areas import measure_rooms, room_payload
from lsd_plan.types import Apartment, Scale, Word


def test_room_areas_follow_final_floor_without_crossing_a_wall():
    labels = np.array([[1, 1, 0, 2, 2, 0, 0], [1, 0, 0, 2, 2, 0, 0]])
    owner = np.array([[0, 0, -1, 0, 0, -1, 0], [-1, 0, -1, 0, 0, -1, -1]])
    apt = Apartment("A1", (1, 2), 99, "high", (255, 40, 30))
    words = [Word("Zimmer", 0, 0, 1, 1, 90)]
    measured, = measure_rooms([apt], labels, owner, words, Scale(2, "pdf"))
    assert [(r.id, r.area_m2) for r in measured.room_areas] == [(1, 0.75), (2, 1)]
    assert measured.room_areas[0].labels == ("Zimmer",)
    assert measured.unassigned_area_m2 == 0.25
    assert measured.area_m2 == pytest.approx(2)
    assert json.loads(json.dumps(room_payload(measured)))["room_areas"][0]["id"] == 1


def test_a10_has_five_distinct_room_measurements(service_run):
    _, result = service_run
    apartment = next(apt for apt in result.apartments if apt.id == "A10")
    assert len(apartment.room_areas) == 5
    assert sorted(room.area_m2 for room in apartment.room_areas) == pytest.approx(
        [5.8, 7.4, 8.5, 15.4, 22.9], abs=0.5
    )
    assert sum(room.area_m2 for room in apartment.room_areas) == pytest.approx(apartment.area_m2)


@pytest.mark.parametrize("degrees", [0, 41])
def test_doorway_splits_measurement_in_both_orientations(degrees):
    import cv2

    floor = np.zeros((250, 250), dtype=np.uint8)
    floor[75:175, 48:116] = 1
    floor[75:175, 134:202] = 1
    floor[112:138, 116:134] = 1
    rotation = cv2.getRotationMatrix2D((125, 125), -degrees, 1)
    floor = cv2.warpAffine(floor, rotation, floor.shape, flags=cv2.INTER_NEAREST)
    owner = np.where(floor, 0, -1)
    apartment = Apartment("A1", (1,), 0, "high", (255, 40, 30))
    measured, = measure_rooms([apartment], floor, owner, [], Scale(40, "pdf"), (np.deg2rad(degrees),))
    assert len(measured.room_areas) == 2
    assert sum(room.area_m2 for room in measured.room_areas) == pytest.approx(measured.area_m2)


def test_a2_separates_diagonal_bedrooms(ocr_result):
    apartment = next(apt for apt in ocr_result.apartments if apt.id == "A2")
    areas = sorted(room.area_m2 for room in apartment.room_areas)
    assert areas[-3:] == pytest.approx([18, 18.7, 27.9], abs=1.0)
    weighted = sum(room.area_m2 * room.weight for room in apartment.room_areas)
    assert weighted == pytest.approx(apartment.area_m2)
    assert apartment.unassigned_area_m2 <= 0.1  # stray pixels are reported, never room area


def test_a2_balcony_is_excluded_from_indoor_area(service_run):
    plan, result = service_run
    apt_index, apartment = next((i, a) for i, a in enumerate(result.apartments) if a.id == "A2")
    balcony = np.s_[1788:1793, 951:956]
    room = np.s_[1658:1663, 998:1003]
    assert (plan.gray[balcony] > 128).all()
    assert (result.owner[balcony] == -1).all()
    assert (result.owner[room] == apt_index).all()
    assert apartment.area_m2 < 90


@pytest.mark.parametrize(("balcony", "indoor"), (
    ((8259, 1583), (8150, 1450)),  # A14
    ((8458, 1382), (8390, 1320)),  # A15
), ids=("A14", "A15"))
def test_east_balconies_with_railing_cavity_stay_uncolored(service_run, balcony, indoor):
    plan, result = service_run

    def patch(x, y):
        return np.s_[y - 2:y + 3, x - 2:x + 3]

    assert (result.owner[patch(*balcony)] == -1).all()
    assert (result.owner[patch(*indoor)] >= 0).all()
