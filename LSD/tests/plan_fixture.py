"""Synthetic apartment for regression tests: thick exterior walls, double partitions with doors,
kitchen counters along a wall (one cell hatched), bathtub, toilet, built-in wardrobe. Can be rotated."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

PX_PER_M = 70.0
MARGIN_M = 1.5
SIZE_M = (9.0, 8.0)
OUTER_WALL_M = 0.3
LINE_PX = 2


@dataclass(frozen=True)
class Fixture:
    image: np.ndarray        # uint8 gray
    angle_deg: float
    mirror: bool

    def to_px(self, x_m: float, y_m: float) -> tuple:
        """Plan point coordinates (m, from the building's outer corner) in pixels of the final image."""
        w, h = SIZE_M
        x = (x_m + MARGIN_M) * PX_PER_M
        y = (y_m + MARGIN_M) * PX_PER_M
        if self.mirror:  # canvas[:, ::-1] maps pixel column X to (width - 1 - X)
            x = int((w + 2 * MARGIN_M) * PX_PER_M) - 1 - x
        cx, cy = self.image.shape[1] / 2, self.image.shape[0] / 2
        a = math.radians(self.angle_deg)
        ox, oy = self._origin_center()
        dx, dy = x - ox, y - oy
        return (int(round(cx + dx * math.cos(a) - dy * math.sin(a))),
                int(round(cy + dx * math.sin(a) + dy * math.cos(a))))

    def _origin_center(self) -> tuple:
        w, h = SIZE_M
        return ((w + 2 * MARGIN_M) * PX_PER_M / 2, (h + 2 * MARGIN_M) * PX_PER_M / 2)


def _p(x: float, y: float) -> tuple:
    return (int(round((x + MARGIN_M) * PX_PER_M)), int(round((y + MARGIN_M) * PX_PER_M)))


def _rect(img, x0, y0, x1, y1, thick=LINE_PX):
    cv2.rectangle(img, _p(x0, y0), _p(x1, y1), 0, thick)


def _double_wall(img, x0, y0, x1, y1):
    """0.12 m partition: two thin lines with white between them (vertical or horizontal)."""
    _rect(img, x0, y0, x1, y1)


def _draw(img: np.ndarray) -> None:
    w, h = SIZE_M
    t = OUTER_WALL_M
    cv2.rectangle(img, _p(0, 0), _p(w, h), 0, -1)
    cv2.rectangle(img, _p(t, t), _p(w - t, h - t), 255, -1)
    # vertical partition between the living room and kitchen/bathroom, door at the bottom (6.0..6.9)
    _double_wall(img, 5.0, t, 5.12, 6.0)
    _double_wall(img, 5.0, 6.9, 5.12, h - t)
    # horizontal partition kitchen | bathroom, door 5.3..6.1
    _double_wall(img, 5.12, 3.5, 5.3, 3.62)
    _double_wall(img, 6.1, 3.5, w - t, 3.62)
    # kitchen counters along the right wall: 4 cells, the third one hatched
    for i in range(4):
        y0 = 0.5 + i * 0.6
        _rect(img, w - t - 0.6, y0, w - t, y0 + 0.6)
        if i == 2:
            for k in range(0, 60, 6):
                a = _p(w - t - 0.6, y0)
                cv2.line(img, (a[0] + k, a[1]), (a[0], a[1] + k), 0, 1)
    # bathtub along the bottom wall: outer rectangle + rounded inner one
    _rect(img, 6.8, 6.9, w - t, h - t)
    _rect(img, 6.9, 7.0, w - t - 0.1, h - t - 0.08, 1)
    # toilet
    cv2.ellipse(img, _p(5.7, 4.1), (14, 20), 0, 0, 360, 0, LINE_PX)
    # built-in wardrobe in the top-left corner of the living room: two cells
    _rect(img, t, t, t + 0.6, t + 0.6)
    _rect(img, t + 0.6, t, t + 1.2, t + 0.6)


def build(angle_deg: float = 0.0, mirror: bool = False) -> Fixture:
    w, h = SIZE_M
    canvas = np.full((int((h + 2 * MARGIN_M) * PX_PER_M), int((w + 2 * MARGIN_M) * PX_PER_M)), 255, np.uint8)
    _draw(canvas)
    if mirror:
        canvas = canvas[:, ::-1].copy()
    if angle_deg:
        side = int(math.hypot(*canvas.shape)) + 20
        big = np.full((side, side), 255, np.uint8)
        y0, x0 = (side - canvas.shape[0]) // 2, (side - canvas.shape[1]) // 2
        big[y0:y0 + canvas.shape[0], x0:x0 + canvas.shape[1]] = canvas
        rot = cv2.getRotationMatrix2D((side / 2, side / 2), -angle_deg, 1.0)
        canvas = cv2.warpAffine(big, rot, (side, side), flags=cv2.INTER_LINEAR, borderValue=255)
    return Fixture(image=canvas, angle_deg=angle_deg, mirror=mirror)
