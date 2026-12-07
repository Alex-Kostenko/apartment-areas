"""Заливка кімнат: меблі й текст, прикріплені до стін, переходять у кімнату; смуги перегородок лишаються білими."""
from __future__ import annotations

import cv2
import numpy as np

from . import config as C
from .types import RoomMap, Scale


def _kernel(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def core_walls(wall_mask: np.ndarray, band_mask: np.ndarray, scale: Scale) -> np.ndarray:
    """Справжні стіни: товсті структури (відкриття зрізає тонкі контури меблів) плюс смуги перегородок."""
    size = max(3, scale.px(C.STRUCTURAL_THICK_M))
    thick = cv2.morphologyEx(wall_mask.astype(np.uint8), cv2.MORPH_OPEN, _kernel(size))
    return ((thick > 0) | (band_mask > 0)).astype(np.uint8)


def reclaim_furniture(rooms: RoomMap, wall_mask: np.ndarray, band_mask: np.ndarray, scale: Scale) -> RoomMap:
    """Піксельні контури меблів, що торкаються кімнати, віддаємо найближчій кімнаті; стіни й смуги не чіпаємо."""
    core = core_walls(wall_mask, band_mask, scale)
    furniture = (wall_mask > 0) & (core == 0) & (~rooms.exterior)
    reach = max(1, scale.px(C.FURNITURE_FILL_M))
    labels = rooms.labels
    seeds = (labels > 0).astype(np.uint8)
    _, nearest = cv2.distanceTransformWithLabels(1 - seeds, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    dist = cv2.distanceTransform(1 - seeds, cv2.DIST_L2, 3)
    ids = np.zeros(int(nearest.max()) + 1, dtype=np.int32)
    ys, xs = np.nonzero(seeds)
    ids[nearest[ys, xs]] = labels[ys, xs]
    take = furniture & (dist <= reach)
    out = labels.copy()
    out[take] = ids[nearest[take]]
    out[band_mask > 0] = np.where(rooms.labels[band_mask > 0] > 0, 0, out[band_mask > 0])
    return _with_labels(rooms, out)


def fill_holes(rooms: RoomMap, scale: Scale) -> RoomMap:
    """Замкнені «дірки» в кімнаті (шахта, ванна в обведенні) — меблі; зафарбовуємо, якщо вони малі."""
    labels = rooms.labels
    count, components, stats, _ = cv2.connectedComponentsWithStats(
        (labels == 0).astype(np.uint8), connectivity=4,
    )
    height, width = labels.shape
    x, y, w, h, area = stats.T
    eligible = (x > 0) & (y > 0) & (x + w < width) & (y + h < height)
    eligible &= area <= int(C.HOLE_MAX_M2 * scale.px_per_m ** 2)
    eligible[0] = False
    lowest = np.full(count, rooms.count + 1, dtype=labels.dtype)
    highest = np.zeros(count, dtype=labels.dtype)
    for holes, neighbors in (
        (components[1:], labels[:-1]), (components[:-1], labels[1:]),
        (components[:, 1:], labels[:, :-1]), (components[:, :-1], labels[:, 1:]),
    ):
        touches = (neighbors > 0) & eligible[holes]
        ids = holes[touches]
        adjacent = neighbors[touches]
        np.minimum.at(lowest, ids, adjacent)
        np.maximum.at(highest, ids, adjacent)
    owners = np.where(lowest == highest, highest, 0)
    out = labels + owners[components]
    return _with_labels(rooms, out)


def _with_labels(rooms: RoomMap, labels: np.ndarray) -> RoomMap:
    counts = np.bincount(labels.ravel(), minlength=rooms.count + 1)
    areas = tuple(map(int, counts[1:rooms.count + 1]))
    return RoomMap(labels=labels, exterior=rooms.exterior, count=rooms.count, areas_px=areas)


def finalize(rooms: RoomMap, wall_mask: np.ndarray, band_mask: np.ndarray, scale: Scale) -> RoomMap:
    return fill_holes(reclaim_furniture(rooms, wall_mask, band_mask, scale), scale)
