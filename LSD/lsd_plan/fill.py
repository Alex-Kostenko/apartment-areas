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
    out = rooms.labels.copy()
    limit = int(C.HOLE_MAX_M2 * scale.px_per_m ** 2)
    for lab in range(1, rooms.count + 1):
        mask = (out == lab).astype(np.uint8)
        filled = _fill_enclosed(mask, limit)
        out[(filled > 0) & (out == 0)] = lab
    return _with_labels(rooms, out)


def _fill_enclosed(mask: np.ndarray, limit: int) -> np.ndarray:
    inv = (1 - mask).astype(np.uint8)
    count, comp, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    result = mask.copy()
    h, w = mask.shape
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        touches = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if not touches and area <= limit:
            result[comp == i] = 1
    return result


def _with_labels(rooms: RoomMap, labels: np.ndarray) -> RoomMap:
    areas = tuple(int((labels == i).sum()) for i in range(1, rooms.count + 1))
    return RoomMap(labels=labels, exterior=rooms.exterior, count=rooms.count, areas_px=areas)


def finalize(rooms: RoomMap, wall_mask: np.ndarray, band_mask: np.ndarray, scale: Scale) -> RoomMap:
    return fill_holes(reclaim_furniture(rooms, wall_mask, band_mask, scale), scale)
