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
    short, long = np.minimum(w, h), np.maximum(w, h)
    sliver = (short <= scale.px(C.FILL_HOLE_SLIVER_WIDTH_M)) & (long >= C.FILL_HOLE_SLIVER_ASPECT * short)
    eligible &= ~sliver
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


def clean_fill_edges(owner: np.ndarray, gray: np.ndarray, bands: np.ndarray, scale: Scale,
                     exterior: np.ndarray | None = None) -> np.ndarray:
    """Trim narrow protrusions and preserve ink at apartment boundaries."""
    out = owner.copy()
    out[bands != 0] = -1
    trim = _kernel(2 * scale.px(C.FILL_EDGE_TRIM_M) + 1)
    reach = _kernel(2 * scale.px(C.FILL_EDGE_INK_REACH_M) + 1)
    near_facade = None
    if exterior is not None:
        distance = cv2.distanceTransform((~exterior).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        near_facade = distance <= scale.px(C.FILL_EDGE_EXTERIOR_REACH_M)
    for index in np.unique(owner[owner >= 0]):
        ys, xs = np.nonzero(owner == index)
        box = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        mask = (out[box] == index).astype(np.uint8)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, trim, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        interior = cv2.erode(opened, reach, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        remove = (opened == 0) | ((interior == 0) & (gray[box] < C.FILL_EDGE_INK_MAX_GRAY))
        if near_facade is not None:
            visible = opened & ~remove
            inset = cv2.erode(visible, trim, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            remove |= near_facade[box] & (inset == 0)
        tile = out[box]
        tile[(tile == index) & remove] = -1
    return out


def fill_pockets(owner: np.ndarray, rooms: RoomMap, walls: np.ndarray, scale: Scale,
                 *, ink: np.ndarray | None = None) -> np.ndarray:
    """Assign small enclosed cabinet, niche, bathtub and bay cells by nearby apartment contact.

    Small rooms left out of every apartment (a bathtub or closet outlined by lines,
    with no door of its own) are candidates too.

    Runs in rounds: a cell boxed in between a wall and already assigned cells (the middle
    of a counter row, the inner cell of a wardrobe) gains its contact from its neighbours.
    """
    free = ((rooms.labels == 0) | (owner < 0)) & (walls == 0) & (~rooms.exterior)
    thick = cv2.morphologyEx((walls != 0).astype(np.uint8), cv2.MORPH_OPEN, _kernel(scale.px(C.STRUCTURAL_THICK_M)))
    components, stats, pending, rejected = _pocket_components(free, scale)
    pending = _indoor(pending, components, rooms.exterior)
    out = _assign_pockets(owner, components, stats, pending, thick, scale)
    if ink is None or not rejected:
        return out
    # Thin fixture dividers can disappear from the wall mask, joining a row
    # of cells into one elongated pocket. Use ink only to subdivide these
    # candidates, keeping the original walls and ownership checks.
    split = np.zeros(len(stats), dtype=bool)
    split[rejected] = True
    cells, boxes, candidates, _ = _pocket_components(split[components] & (ink == 0), scale)
    return _assign_pockets(out, cells, boxes, candidates, thick, scale)


def _indoor(pending: list[int], components: np.ndarray, exterior: np.ndarray) -> list[int]:
    """Drop pockets open to the outside with no wall in between (a seal cut them off the exterior)."""
    outdoor = set(np.unique(components[cv2.dilate(exterior.astype(np.uint8), _kernel(3)) != 0]).tolist())
    return [index for index in pending if index not in outdoor]


def _pocket_components(free: np.ndarray, scale: Scale) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    _, components, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    low, high = (area * scale.px_per_m**2 for area in C.FILL_POCKET_AREA_M2)
    pending, rejected = [], []
    for index, stat in enumerate(stats[1:], 1):
        if low <= stat[4] <= high:
            (pending if _compact(components, stat, index, scale) else rejected).append(index)
    return components, stats, pending, rejected


def _assign_pockets(owner: np.ndarray, components: np.ndarray, stats: np.ndarray,
                    pending: list[int], thick: np.ndarray, scale: Scale) -> np.ndarray:
    out = owner.copy()
    for _ in range(C.FILL_POCKET_ROUNDS):
        winners = {index: _pocket_owner(out, components, stats[index], index, thick, scale) for index in pending}
        settled = {index: winner for index, winner in winners.items() if winner is not None}
        if not settled:
            break
        for index, winner in settled.items():
            x, y, w, h, _ = stats[index]
            tile = out[y:y + h, x:x + w]
            tile[(components[y:y + h, x:x + w] == index) & (tile < 0)] = winner
        pending = [index for index in pending if index not in settled]
    return out


def _compact(components: np.ndarray, stat: np.ndarray, index: int, scale: Scale) -> bool:
    """Wide enough and not elongated, measured on the shape itself (diagonal wall cavities too)."""
    x, y, w, h, area = stat
    piece = np.pad((components[y:y + h, x:x + w] == index).astype(np.uint8), 1)
    width = 2 * float(cv2.distanceTransform(piece, cv2.DIST_L2, cv2.DIST_MASK_PRECISE).max())
    return width >= scale.px(C.FILL_POCKET_MIN_WIDTH_M) and area <= C.FILL_POCKET_MAX_ASPECT * width ** 2


def _pocket_owner(owner: np.ndarray, components: np.ndarray, stat: np.ndarray,
                  index: int, thick: np.ndarray, scale: Scale) -> int | None:
    """The apartment that surrounds a pocket, or None when contact is weak or shared.

    Contact is measured on the rim away from thick walls: a niche boxed into a corner
    of structural walls counts only its open sides.
    """
    x, y, w, h, _ = stat
    reach = scale.px(C.FILL_POCKET_CONTACT_M)
    height, width = owner.shape
    box = np.s_[max(0, y - reach):min(height, y + h + reach), max(0, x - reach):min(width, x + w + reach)]
    pocket = components[box] == index
    rim = (cv2.dilate(pocket.astype(np.uint8), _kernel(2 * reach + 1)) != 0) & ~pocket & (thick[box] == 0)
    region = owner[box]
    return surrounding_owner(region, rim)


def surrounding_owner(region: np.ndarray, rim: np.ndarray) -> int | None:
    """Resolve fixture ownership from sufficiently strong, consistent rim contact."""
    neighbors = region[rim & (region >= 0)]
    if not neighbors.size or neighbors.size < C.FILL_POCKET_MIN_CONTACT_SHARE * rim.sum():
        return None
    votes = np.bincount(neighbors)
    winner = int(votes.argmax())
    return winner if votes[winner] >= C.FILL_POCKET_MIN_OWNER_SHARE * neighbors.size else None


def fill_fixture_lines(owner: np.ndarray, walls: np.ndarray, bands: np.ndarray, scale: Scale) -> np.ndarray:
    """Paint thin outline ink (bathtub rims, counter edges) that lies inside one apartment's fill.

    Thick walls and wall bands stay white; a closing of each apartment only reaches
    lines enclosed by its own fill on both sides.
    """
    thick = cv2.morphologyEx((walls != 0).astype(np.uint8), cv2.MORPH_OPEN, _kernel(scale.px(C.STRUCTURAL_THICK_M)))
    lines = (walls != 0) & (thick == 0) & (bands == 0) & (owner < 0)
    close = _kernel(2 * scale.px(C.FILL_LINE_CLOSE_M) + 1)
    out = owner.copy()
    for index in np.unique(owner[owner >= 0]):
        ys, xs = np.nonzero(owner == index)
        box = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        closed = cv2.morphologyEx((owner[box] == index).astype(np.uint8), cv2.MORPH_CLOSE, close,
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
        tile = out[box]
        tile[(closed != 0) & lines[box] & (tile < 0)] = index
    return out
