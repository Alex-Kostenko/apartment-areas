"""Example 2 room-sum probes (T26): checks on `Apartment.room_areas` of the OCR run.

Every helper takes the pipeline result and raises AssertionError with the flat id, so a failing
parametrised test names the flat. `ROOM_COUNTS` pins the verified
architectural room count for the flats checked so far (A1, A11, A12, A13).
"""
from __future__ import annotations

from lsd_plan.room_config import INDOOR_AREA_WEIGHT, OUTDOOR_AREA_WEIGHT, ROOM_MIN_M2, ROOM_PRINTED_TOL

FLATS = tuple(f"A{n}" for n in range(1, 16))
MANDATORY_TYPES = ("living", "kitchen", "bath")
SUM_TOL_M2 = 0.01
UNASSIGNED_MAX_M2 = 0.1

# Window area (Fensterfläche, "F.F.") printed inside A8; it is not a floor area.
A8_FENSTER_AREA = 1.45
A8_FENSTER_TOL = 0.005

# flat id -> verified architectural room count.
ROOM_COUNTS: dict[str, int] = {"A1": 7, "A11": 6, "A12": 6, "A13": 7}


def flat_of(result, flat_id):
    found = [a for a in result.apartments if a.id == flat_id]
    assert found, f"{flat_id}: flat not found, got {[a.id for a in result.apartments]}"
    return found[0]


def assert_no_fragment_rooms(result, flat_id):
    small = [(r.id, round(r.area_m2, 2)) for r in flat_of(result, flat_id).room_areas if r.area_m2 < ROOM_MIN_M2]
    assert not small, f"{flat_id}: rooms below {ROOM_MIN_M2} m2: {small}"


def assert_total_is_weighted_sum(result, flat_id):
    flat = flat_of(result, flat_id)
    assert flat.room_areas, f"{flat_id}: no rooms reported"
    total = sum(r.area_m2 * r.weight for r in flat.room_areas)
    assert abs(flat.area_m2 - total) <= SUM_TOL_M2, f"{flat_id}: area {flat.area_m2:.3f} != sum of rooms {total:.3f}"


def assert_weights_follow_type(result, flat_id):
    for room in flat_of(result, flat_id).room_areas:
        allowed = (OUTDOOR_AREA_WEIGHT, 0.0) if room.type == "outdoor" else (INDOOR_AREA_WEIGHT,)
        assert room.weight in allowed, f"{flat_id} room {room.id} ({room.type}): weight {room.weight}"


def assert_nothing_unassigned(result, flat_id):
    left = flat_of(result, flat_id).unassigned_area_m2
    assert left <= UNASSIGNED_MAX_M2, f"{flat_id}: {left:.2f} m2 belongs to no room"


def assert_mandatory_types(result, flat_id):
    types = {r.type for r in flat_of(result, flat_id).room_areas}
    missing = [t for t in MANDATORY_TYPES if t not in types]
    assert not missing, f"{flat_id}: no {missing} room, typed {sorted(types)}"


def assert_sources_consistent(result, flat_id):
    for room in flat_of(result, flat_id).room_areas:
        where = f"{flat_id} room {room.id}"
        assert room.source in ("measured", "printed", "layout"), f"{where}: source {room.source!r}"
        assert room.measured_m2 is not None, f"{where}: measured_m2 missing"
        if room.source == "layout":
            assert flat_of(result, flat_id).layout_group, f"{where}: layout source without group id"
            assert room.weight == INDOOR_AREA_WEIGHT, f"{where}: layout room not indoor"
        elif room.source == "measured":
            assert abs(room.area_m2 - room.measured_m2) <= SUM_TOL_M2, f"{where}: measured source, area differs"
        else:
            assert room.printed_area_m2 is not None, f"{where}: printed source without printed value"
            gap = abs(room.printed_area_m2 / room.measured_m2 - 1)
            assert gap <= ROOM_PRINTED_TOL, f"{where}: printed value used {gap:.0%} away from measured"
            assert room.area_m2 == round(room.printed_area_m2, 2), f"{where}: printed value not normalised"


def assert_window_area_not_a_room(result, flat_id="A8"):
    for room in flat_of(result, flat_id).room_areas:
        for value in (room.area_m2, room.printed_area_m2):
            assert value is None or abs(value - A8_FENSTER_AREA) > A8_FENSTER_TOL, \
                f"{flat_id} room {room.id}: F.F. {A8_FENSTER_AREA} used as a room area"
