"""Wall enhancement pass: colored linework, extended openings and door swings."""
from __future__ import annotations

import numpy as np

from .apartments import mixed_outdoor_rooms
from .fill import core_walls
from .fixtures import Fixture, fixture_cores
from .types import PlanImage, RoomMap, Scale, Word
from .walls import color_linework, extend_openings, faint_linework, swing_openings


def partition_barriers(walls: np.ndarray, structural: np.ndarray, partitions: np.ndarray,
                       scale: Scale) -> np.ndarray:
    # Follow a thin partition face past unlabeled counter cells, stopping at structural ink.
    thick = core_walls(walls, structural, scale)
    return (structural != 0) | ((thick != 0) & (partitions == 0))


def enhance_walls(plan: PlanImage, ink: np.ndarray, walls: np.ndarray, openings: np.ndarray,
                  rooms: RoomMap, angles: tuple[float, ...], stairs: np.ndarray, words: list[Word],
                  floor_captions: bool, fixtures: tuple[Fixture, ...], zone: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    colored = color_linework(plan.rgb, plan.scale, angles)
    if colored is None:
        mixed = mixed_outdoor_rooms(rooms, words)
        if mixed.any():
            colored = faint_linework(plan.gray, plan.scale, angles) & mixed
    if colored is not None:
        # Keep the faint-line pass inside existing room contours so dimensions
        # and drawing annotations cannot introduce new exterior enclosures.
        walls, added_openings = extend_openings(walls, colored & (rooms.labels > 0), plan.scale, angles)
        openings = openings | added_openings
    swing = swing_openings(ink, walls & ~openings, plan.scale, angles,
                           require_leaf=not floor_captions, fixture_core=fixture_cores(fixtures, ink.shape, plan.scale))
    swing &= (stairs == 0) & (zone == 0)
    return walls | swing, openings | swing, swing
