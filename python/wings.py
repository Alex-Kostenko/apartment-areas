"""Wings of a plan that are turned against the sheet axes.

Room detection joins wall corners along rows and columns, so a block rotated by 40 degrees (the corner houses of a
street plan) is not found in the sheet frame. Such a block is found here from the direction of its walls, analysed in
a frame rotated to make it axis aligned, and pasted back over the sheet-frame result.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

ANGLE_BIN_DEG = 0.5
MIN_ANGLE_OFF_AXIS_DEG = 4.0
MIN_WING_SHARE = 0.08
WALL_RUN_M = 1.0
WING_DENSITY = 0.04
WING_WINDOW_M = 3.0
MIN_WING_M2 = 60.0
WING_INSIDE = 0.7
BASE_OVERLAP = 0.5
BASE_REMAINS = 0.6
WING_FRAGMENT_MATCH = 0.9

# mask, room count, printed (sum m2, rooms read) of one flat
Piece = tuple[np.ndarray, int, Optional[tuple[float, int]]]


@dataclass(frozen=True)
class Segmentation:
    """Flats on the analysis grid: `owners` holds 0 (none) or the 1-based index into `names`."""

    owners: np.ndarray
    names: tuple[str, ...]
    rooms: dict[str, int]
    walls: np.ndarray
    printed: dict[str, tuple[float, int]] = field(default_factory=dict)


def line_kernel(length: int, angle: float) -> np.ndarray:
    """Line structuring element at `angle` degrees (image coordinates, y down)."""
    length |= 1
    radius = (length - 1) / 2
    offset_x = round(radius * math.cos(math.radians(angle)))
    offset_y = round(radius * math.sin(math.radians(angle)))
    kernel = np.zeros((2 * abs(offset_y) + 1, 2 * abs(offset_x) + 1), np.uint8)
    cv2.line(kernel, (abs(offset_x) - offset_x, abs(offset_y) - offset_y),
             (abs(offset_x) + offset_x, abs(offset_y) + offset_y), 1)
    return kernel


def wing_angles(walls: np.ndarray, ppm: float) -> list[float]:
    """Dominant wall directions (degrees modulo 90) that are clearly off the sheet axes."""
    lines = cv2.HoughLinesP(walls, 1, np.pi / 720, threshold=round(2 * ppm),
                            minLineLength=round(3 * ppm), maxLineGap=round(0.3 * ppm))
    if lines is None:
        return []
    x1, y1, x2, y2 = lines[:, 0, :].T.astype(float)
    length = np.hypot(x2 - x1, y2 - y1)
    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 90
    bins = round(90 / ANGLE_BIN_DEG)
    hist, _ = np.histogram(angle, bins=bins, range=(0, 90), weights=length)
    # Smooth over +-2 degrees (wrapped) so one wing's slightly different walls form a single peak.
    window = np.ones(int(4 / ANGLE_BIN_DEG) + 1)
    smooth = np.convolve(np.concatenate((hist[-len(window):], hist, hist[:len(window)])), window, "same")
    smooth = smooth[len(window):-len(window)]
    found: list[float] = []
    for index in np.argsort(smooth)[::-1]:
        value = (index + 0.5) * ANGLE_BIN_DEG
        off_axis = min(value, 90 - value)
        if smooth[index] < MIN_WING_SHARE * hist.sum() or len(found) >= 3:
            break
        if off_axis < MIN_ANGLE_OFF_AXIS_DEG or any(min(abs(value - f), 90 - abs(value - f)) < 6 for f in found):
            continue
        # Refine to the length-weighted mean angle around the peak.
        near = np.abs(((angle - value + 45) % 90) - 45) <= 2.5
        found.append(float(np.average(((angle[near] - value + 45) % 90) - 45 + value, weights=length[near])))
    return found


def _oriented_walls(walls: np.ndarray, ppm: float, angle: float) -> np.ndarray:
    size = max(7, round(WALL_RUN_M * ppm))
    return (cv2.morphologyEx(walls, cv2.MORPH_OPEN, line_kernel(size, angle))
            | cv2.morphologyEx(walls, cv2.MORPH_OPEN, line_kernel(size, angle + 90)))


def wing_region(walls: np.ndarray, ppm: float, angle: float) -> np.ndarray:
    """Boolean mask of the part of the sheet whose walls run along `angle` and not along the sheet axes."""
    axis = cv2.dilate(_oriented_walls(walls, ppm, 0), np.ones((5, 5), np.uint8))
    only = _oriented_walls(walls, ppm, angle) & ~axis
    window = round(WING_WINDOW_M * ppm) | 1
    density = cv2.blur(only.astype(np.float32) / 255, (window, window))
    region = cv2.morphologyEx((density > WING_DENSITY).astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((window, window), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= MIN_WING_M2 * ppm * ppm
    return keep[labels]


def rotation(shape: tuple[int, int], angle: float) -> tuple[np.ndarray, tuple[int, int]]:
    """Affine matrix turning the wall direction `angle` into the horizontal, with a canvas that fits the sheet."""
    height, width = shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    size = (round(height * sin + width * cos), round(height * cos + width * sin))
    matrix[0, 2] += size[0] / 2 - width / 2
    matrix[1, 2] += size[1] / 2 - height / 2
    return matrix, size


def rotate_image(image: np.ndarray, matrix: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.warpAffine(image, matrix, size, flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))


def unrotate_labels(labels: np.ndarray, matrix: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return cv2.warpAffine(labels, matrix, (shape[1], shape[0]),
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)


def _inside_share(owners: np.ndarray, region: np.ndarray, count: int) -> np.ndarray:
    total = np.bincount(owners.ravel(), minlength=count + 1)
    inside = np.bincount(owners[region].ravel(), minlength=count + 1)
    return inside / np.maximum(total, 1)


def merge_wings(base: Segmentation, wings: list[tuple[Segmentation, np.ndarray]], min_pixels: int = 0) -> Segmentation:
    """Replace sheet-frame flats that lie in a wing by the flats found in the wing's own frame.

    Wing flats are accepted when they sit mostly inside the wing region; sheet-frame flats mostly inside it are
    dropped, as are wing flats under `min_pixels`. Flats are renumbered A1, A2, ... from left to right.
    """
    pieces: list[Piece] = []
    wing_mask = np.zeros(base.owners.shape, bool)
    for _, region in wings:
        wing_mask |= region
    base_share = _inside_share(base.owners, wing_mask, len(base.names))
    base_sizes = np.bincount(base.owners.ravel(), minlength=len(base.names) + 1)
    accepted: list[Piece] = []
    for segmentation, region in wings:
        share = _inside_share(segmentation.owners, region, len(segmentation.names))
        for index, name in enumerate(segmentation.names, 1):
            mask = segmentation.owners == index
            size = int(mask.sum())
            if share[index] < WING_INSIDE or size < max(min_pixels, 1):
                continue
            overlap = np.bincount(base.owners[mask], minlength=len(base.names) + 1)
            owner = int(np.argmax(overlap[1:])) + 1 if base.names else 0
            # A small wing fragment should not split a flat already joined by clear doors
            # in the sheet frame. Keep the existing mask; never paint a bridge between masks.
            if (owner and overlap[owner] >= WING_FRAGMENT_MATCH * size
                    and base_share[owner] < BASE_OVERLAP and size < BASE_OVERLAP * base_sizes[owner]):
                continue
            accepted.append((mask, segmentation.rooms[name], segmentation.printed.get(name)))
    share = np.zeros(len(base.names) + 1)
    if accepted:
        share = base_share
    for index, name in enumerate(base.names, 1):
        if share[index] < BASE_OVERLAP:
            pieces.append((base.owners == index, base.rooms[name], base.printed.get(name)))
    # Wing flats win where they overlap a sheet-frame flat; what is left of a sheet-frame flat must still be a flat.
    taken = np.zeros(base.owners.shape, bool)
    for mask, _, _ in accepted:
        taken |= mask
    kept = list(accepted)
    for mask, count, read in pieces:
        left = mask & ~taken
        if left.sum() >= max(min_pixels, 1) and left.sum() >= BASE_REMAINS * mask.sum():
            kept.append((left, count, read))
    order = sorted(kept, key=lambda piece: np.nonzero(piece[0])[1].mean())
    owners = np.zeros(base.owners.shape, np.int32)
    names, rooms, printed = [], {}, {}
    for number, (mask, count, read) in enumerate(order, 1):
        owners[mask & (owners == 0)] = number
        names.append(f"A{number}")
        rooms[f"A{number}"] = count
        if read:
            printed[f"A{number}"] = read
    return Segmentation(owners, tuple(names), rooms, base.walls, printed)
