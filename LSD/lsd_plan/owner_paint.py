"""Wall bands and ownership painting, extracted unchanged from the pipeline."""
from __future__ import annotations

import numpy as np

from .bathtub_rims import drop_bathtub_rims
from .chains import drop_fixture_rings
from .cut_corners import fill_cut_corners
from .drain_boards import fill_drain_boards
from .facade_cells import facade_cells
from .fill import clean_fill_edges, fill_fixture_lines, fill_pockets
from .fixtures import Fixture
from .glazing import exclude_glazed_frames
from .pairs import find_wall_bands
from .sanitary_partitions import recover_sanitary_partitions
from .stair_sides import fill_stair_side_strips
from .types import PlanImage, RoomMap, Scale, WallBand
from .wall_cavities import wall_cavities
from .windows import exclude_window_niches


def wall_bands(segments: np.ndarray, ink: np.ndarray, scale: Scale, angles: tuple[float, ...],
                zone: np.ndarray, fixtures: tuple[Fixture, ...]) -> tuple[WallBand, ...]:
    rings_dropped = drop_fixture_rings(find_wall_bands(segments, ink, scale, angles), ink.shape, scale)
    detected = drop_bathtub_rims(rings_dropped, fixtures, scale)
    return detected + recover_sanitary_partitions(ink, zone, fixtures, detected, scale)


def paint_owner(owner: np.ndarray, rooms: RoomMap, physical_walls: np.ndarray,
                 band_mask: np.ndarray, ink: np.ndarray, plan: PlanImage,
                 angles: tuple[float, ...], stairs: np.ndarray,
                 side_spill: np.ndarray, fixtures: tuple[Fixture, ...]) -> tuple[np.ndarray, np.ndarray]:
    scale = plan.scale
    owner = fill_cut_corners(owner, physical_walls, rooms.exterior, stairs, scale)
    # Wall cavities are cleared and stay closed to pocket recovery.
    cavities = wall_cavities(owner, ink, rooms.exterior, fixtures, scale, angles)
    facade = facade_cells(ink, rooms.exterior, physical_walls, scale)
    owner[cavities | facade] = -1
    owner = fill_fixture_lines(fill_pockets(owner, rooms, physical_walls | cavities | facade, scale, ink=ink),
                               physical_walls, band_mask, scale)
    owner = clean_fill_edges(owner, plan.gray, band_mask, scale, exterior=rooms.exterior)
    owner = fill_stair_side_strips(owner, side_spill, plan.gray, rooms.exterior)
    forbidden = (stairs != 0) | rooms.exterior
    owner, hatch_ink = fill_drain_boards(owner, plan.gray, ink, band_mask != 0, forbidden, scale, angles)
    owner = exclude_window_niches(owner, ink, plan.gray, rooms.exterior, scale, angles)
    owner = exclude_glazed_frames(owner, ink, plan.gray, scale, angles)
    owner[facade] = -1
    return owner, hatch_ink
