"""Fallback room assignment needs a physical partition and an eligible flat."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from lsd_plan.private_rooms import attach_private_rooms, detached_private_rooms, recover_service_doorways
from lsd_plan.types import Scale, WallBand

SCALE = Scale(100)


def _band(left: int, right: int, y0: int, y1: int, kind: str = "partition") -> WallBand:
    polygon = np.array([(left, y0), (right, y0), (right, y1), (left, y1)], dtype=np.float32)
    return WallBand(polygon, np.pi / 2, y1 - y0, right - left, kind)


@pytest.mark.parametrize("angle", (0, 41, -45))
def test_detached_room_joins_longest_thin_partition(angle: float) -> None:
    labels = np.zeros((260, 260), dtype=np.int16)
    labels[65:160, 40:90] = 1
    labels[65:200, 100:155] = 2
    labels[98:195, 165:220] = 3
    bands = (_band(90, 100, 65, 160), _band(155, 165, 98, 195))
    transform = cv2.getRotationMatrix2D((130, 130), angle, 1)
    labels = cv2.warpAffine(labels, transform, labels.shape, flags=cv2.INTER_NEAREST)
    rotated = tuple(WallBand(cv2.transform(b.polygon[None], transform)[0], b.angle,
                             b.length_px, b.thickness_px, b.kind) for b in bands)
    assert attach_private_rooms([((1,), False), ((3,), True)], {2}, labels, rotated, SCALE) == [
        ((1,), False), ((2, 3), True)
    ]


@pytest.mark.parametrize("barrier", ("thick", "structural", "stairs", "exterior", "open gap"))
def test_detached_room_stays_unassigned_across_barriers(barrier: str) -> None:
    labels = np.zeros((200, 200), dtype=np.int16)
    labels[30:170, 10:70] = 1
    width = 28 if barrier == "thick" else 10
    labels[30:170, 70 + width:180] = 2
    if barrier in ("stairs", "exterior"):
        # Negative labels stop rays at stairs or exterior, even with a flat beyond them.
        labels[30:170, 69:72] = -1
    bands = () if barrier == "open gap" else (
        _band(70, 70 + width, 30, 169, "structural" if barrier == "structural" else "partition"),
    )
    groups = [((1,), False)]
    assert attach_private_rooms(groups, {2}, labels, bands, SCALE) == groups


def test_private_room_without_door_is_deferred_to_partition_pass() -> None:
    kinds = {1: "unknown", 2: "bathroom", 3: "kitchen", 4: "bathroom"}
    graph = {1: {3}, 2: {8}, 3: {1}, 4: set(), 8: {2}}
    assert detached_private_rooms(kinds, graph, {1: 60., 2: 4., 3: 8., 4: 50.}) == {2}


def test_counter_depth_does_not_allow_crossing_a_second_structural_wall() -> None:
    labels = np.zeros((190, 190), dtype=np.int16)
    labels[30:145, 15:70] = 1
    labels[30:145, 132:175] = 2
    labels[30:145, 100:115] = -1
    groups = [((2,), False)]
    assert attach_private_rooms(groups, {1}, labels, (_band(70, 80, 30, 144),), SCALE) == groups


@pytest.mark.parametrize("blocked", (False, True))
def test_recover_clear_doorway_respects_physical_walls(blocked: bool) -> None:
    labels = np.zeros((120, 170), dtype=np.int32)
    labels[30:90, :70] = 1
    labels[30:90, 90:] = 2
    walls = np.zeros(labels.shape, dtype=bool)
    walls[30:90, 70:90] = blocked
    graph = {1: set(), 2: set()}
    recovered = recover_service_doorways(graph, {1}, labels, walls, {1, 2}, SCALE)
    assert recovered == (graph if blocked else {1: {2}, 2: {1}})
    assert graph == {1: set(), 2: set()}
