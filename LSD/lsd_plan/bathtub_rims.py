"""Bathtub rims: the outer rim and the basin line of a tub pair up like a thin partition.

Such a band left in the wall set keeps the paper between the rim lines white. A rim band
lies wholly inside the tub outline (grown by the rim reach), while the room wall the tub
stands against runs past the tub ends and stays a wall.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from . import config as C
from .fixtures import Fixture
from .types import Scale, WallBand

_Frame = tuple[np.ndarray, np.ndarray, np.ndarray]  # center, unit axes (2x2), half extents


def _tub_frame(tub: Fixture) -> _Frame:
    corners = np.asarray(tub.outline, dtype=float)
    edges = np.stack((corners[1] - corners[0], corners[2] - corners[1]))
    lengths = np.linalg.norm(edges, axis=1)
    return corners.mean(axis=0), edges / lengths[:, None], lengths / 2


def _inside(polygon: np.ndarray, frame: _Frame, reach: float) -> bool:
    center, axes, half = frame
    offsets = np.abs((np.asarray(polygon, dtype=float) - center) @ axes.T)
    return bool((offsets <= half + reach).all())


def drop_bathtub_rims(bands: Iterable[WallBand], fixtures: Iterable[Fixture],
                      scale: Scale) -> tuple[WallBand, ...]:
    """Partition bands that sit wholly on a detected bathtub are its rim, not a wall."""
    frames = [_tub_frame(item) for item in fixtures if item.kind == "bathtub"]
    reach = scale.px(C.BATHTUB_RIM_REACH_M)
    return tuple(band for band in bands
                 if band.kind != "partition" or not any(_inside(band.polygon, frame, reach) for frame in frames))
