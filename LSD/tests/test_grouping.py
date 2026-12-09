from __future__ import annotations

import numpy as np

from lsd_plan.grouping import attach_fragments, refine_groups, room_boundaries, split_oversized, Boundary
from lsd_plan.types import Scale


def _labels():
    lab = np.zeros((40, 100), dtype=np.int32)
    lab[5:35, 5:40] = 1
    lab[5:35, 44:60] = 2     # thin wall (4 px) next to room 1
    lab[5:35, 67:90] = 3     # thick wall (7 px) next to room 2
    return lab


def test_room_boundaries_length_and_thickness():
    b = room_boundaries(_labels(), Scale(10))
    assert abs(b[(1, 2)].thick_m - 0.4) < 1e-6 and abs(b[(1, 2)].length_m - 3.0) < 1e-6
    assert abs(b[(2, 3)].thick_m - 0.7) < 1e-6
    assert room_boundaries(np.zeros((5, 5), dtype=np.int32), Scale(10)) == {}


def test_attach_fragment_to_longest_boundary():
    areas = {1: 50.0, 2: 50.0, 3: 4.0}
    bounds = {(1, 3): Boundary(1.0, 0.1), (2, 3): Boundary(2.0, 0.1)}
    groups = [((1,), False), ((2,), False), ((3,), False)]
    out = attach_fragments(groups, areas, bounds, {})
    assert sorted(g[0] for g in out) == [(1,), (2, 3)]


def test_fragment_not_attached_across_party_wall_if_not_tiny():
    areas = {1: 60.0, 2: 15.0}
    bounds = {(1, 2): Boundary(3.0, 0.4)}
    out = attach_fragments([((1,), False), ((2,), False)], areas, bounds, {})
    assert len(out) == 2


def test_split_oversized_at_cheapest_connection():
    areas = {1: 70.0, 2: 70.0, 3: 5.0}
    bounds = {(1, 3): Boundary(1.0, 0.1), (2, 3): Boundary(0.8, 0.1)}
    graph = {1: {3}, 3: {1, 2}, 2: {3}}
    out = split_oversized([((1, 2, 3), False)], areas, bounds, graph)
    assert sorted(g[0] for g in out) == [(1, 3), (2,)] and all(g[1] for g in out)


def test_refine_groups_end_to_end_keeps_rooms():
    lab = _labels()
    areas = {1: 105.0, 2: 48.0, 3: 60.0}
    out = refine_groups([((1,), False), ((2,), False), ((3,), False)], areas, lab, {}, Scale(10))
    assert sorted(r for g in out for r in g[0]) == [1, 2, 3]


def test_refine_skipped_when_no_group_is_plausible_apartment():
    areas = {1: 3.0, 2: 3.0}
    groups = [((1,), False), ((2,), False)]
    assert refine_groups(groups, areas, _labels(), {}, Scale(10)) == groups


def test_boundary_fallback_keeps_isolated_rooms_and_prefers_nonstructural_contact():
    from lsd_plan.grouping import group_interior

    labels = np.zeros((100, 100), dtype=np.int32)
    labels[:50, :24] = 1
    labels[:50, 25:65] = 2
    labels[:50, 69:] = 3
    labels[80:, 25:65] = 4
    areas = {1: 55.0, 2: 14.0, 3: 60.0, 4: 3.0}
    groups = group_interior({1, 3}, areas, labels, labels == 0, {}, Scale(10))
    assert sorted(rooms for rooms, _ in groups) == [(1, 2), (3,), (4,)]
