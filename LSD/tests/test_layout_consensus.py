"""T27: arithmetic-mean consensus of apartment totals inside proven repeat groups (synthetic)."""
import copy
from dataclasses import replace

import pytest

from lsd_plan.layout_consensus import apply_layout_consensus
from lsd_plan.room_sum import weighted_total
from lsd_plan.types import Apartment, RoomArea


def _flat(fid, living=30.0, bedroom=15.0, printed=10.0, balcony=8.0, bath_source="printed"):
    rooms = (
        RoomArea(1, living, type="living", measured_m2=living),
        RoomArea(2, bedroom, type="bedroom", measured_m2=bedroom),
        RoomArea(3, printed, type="bath", source=bath_source, measured_m2=printed - 0.3,
                 printed_area_m2=printed),
        RoomArea(4, balcony, type="outdoor", measured_m2=balcony, weight=0.25),
    )
    return Apartment(fid, (1, 2, 3, 4), weighted_total(rooms), "high", (0, 0, 0), room_areas=rooms)


def _pair(a=None, b=None):
    return [a or _flat("A1", living=30.0), b or _flat("A2", living=31.5)]


def test_repeats_get_identical_total_and_weighted_sum_matches():
    flats, meta = apply_layout_consensus(_pair(), [[0, 1]])
    mean = (_pair()[0].area_m2 + _pair()[1].area_m2) / 2
    assert flats[0].area_m2 == flats[1].area_m2 == mean
    for flat in flats:
        assert weighted_total(flat.room_areas) == pytest.approx(flat.area_m2, abs=1e-9)
    assert meta[0]["status"] == "applied" and meta[0]["members"] == ["A1", "A2"]
    assert meta[0]["target_m2"] == mean and meta[0]["reason"] is None


def test_printed_outdoor_weights_and_measured_m2_preserved():
    before = _pair()
    flats, _ = apply_layout_consensus(before, [[0, 1]])
    for old, new in zip(before, flats):
        for o, n in zip(old.room_areas, new.room_areas):
            assert n.measured_m2 == o.measured_m2 and n.weight == o.weight
            if o.type in ("bath", "outdoor"):
                assert n == o


def test_difference_is_proportional_over_measured_rooms_with_layout_source():
    flats, _ = apply_layout_consensus(_pair(), [[0, 1]])
    living, bedroom = flats[0].room_areas[:2]
    assert living.source == bedroom.source == "layout"
    assert living.area_m2 / 30.0 == pytest.approx(bedroom.area_m2 / 15.0)
    assert flats[0].layout_group == "L1" and flats[0].layout_members == ("A1", "A2")


def test_inputs_are_not_mutated():
    flats = _pair()
    snapshot = copy.deepcopy(flats)
    apply_layout_consensus(flats, [[0, 1]])
    assert flats == snapshot


def test_singleton_and_ungrouped_unchanged():
    flats = _pair()
    out, meta = apply_layout_consensus(flats, [[0]])
    assert out == flats and meta == []


def test_implausible_spread_abstains():
    flats, meta = apply_layout_consensus([_flat("A1"), _flat("A2", living=45.0)], [[0, 1]])
    assert flats[0].area_m2 != flats[1].area_m2 and flats[0].layout_group is None
    assert meta[0]["status"] == "abstained" and "spread" in meta[0]["reason"]


def test_member_without_measured_flexibility_abstains():
    only_printed = replace(_flat("A2"), room_areas=tuple(
        replace(r, source="printed", printed_area_m2=r.area_m2) for r in _flat("A2").room_areas))
    out, meta = apply_layout_consensus([_flat("A1"), only_printed], [[0, 1]])
    assert meta[0]["status"] == "abstained" and out[0] == _flat("A1")


def test_unsupported_source_and_inconsistent_total_abstain():
    odd = _flat("A2")
    odd = replace(odd, room_areas=(replace(odd.room_areas[0], source="guess"), *odd.room_areas[1:]))
    assert apply_layout_consensus([_flat("A1"), odd], [[0, 1]])[1][0]["status"] == "abstained"
    wrong = replace(_flat("A2"), area_m2=60.0)
    assert apply_layout_consensus([_flat("A1"), wrong], [[0, 1]])[1][0]["status"] == "abstained"


def test_conflicting_groups_abstain():
    flats = [_flat("A1"), _flat("A2"), _flat("A3")]
    out, meta = apply_layout_consensus(flats, [[0, 1], [1, 2]])
    assert out == flats and [m["status"] for m in meta] == ["abstained", "abstained"]


def test_invalid_index_abstains():
    flats = _pair()
    out, meta = apply_layout_consensus(flats, [[0, 5]])
    assert out == flats and meta[0]["status"] == "abstained"


def test_already_adjusted_member_abstains():
    once, _ = apply_layout_consensus(_pair(), [[0, 1]])
    twice, meta = apply_layout_consensus(once, [[0, 1]])
    assert twice == once and meta[0]["status"] == "abstained"
