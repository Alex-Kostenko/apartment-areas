"""Tests for plan blocks turned against the sheet axes."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_plan  # noqa: E402
import wings  # noqa: E402

PPM = 38
ANGLE = 35.0


def turned_block() -> np.ndarray:
    """A 10 x 6 m block of two rooms (door in the party wall), rotated by ANGLE on a white sheet."""
    flat = np.full((int(7 * PPM), int(11 * PPM), 3), 255, np.uint8)
    thick = 6
    x0, y0, x1, y1 = 20, 20, int(10.5 * PPM), int(6.5 * PPM)
    cv2.rectangle(flat, (x0, y0), (x1, y1), (0, 0, 0), thick)
    middle = (x0 + x1) // 2
    cv2.line(flat, (middle, y0), (middle, y0 + int(2 * PPM)), (0, 0, 0), thick)
    cv2.line(flat, (middle, y0 + int(3.2 * PPM)), (middle, y1), (0, 0, 0), thick)
    sheet = np.full((900, 1300, 3), 255, np.uint8)
    sheet[300:300 + flat.shape[0], 300:300 + flat.shape[1]] = flat
    matrix = cv2.getRotationMatrix2D((sheet.shape[1] / 2, sheet.shape[0] / 2), -ANGLE, 1.0)
    return cv2.warpAffine(sheet, matrix, (sheet.shape[1], sheet.shape[0]), borderValue=(255, 255, 255))


class WingTests(unittest.TestCase):
    def setUp(self):
        self.image = turned_block()
        self.walls, _ = analyze_plan.wall_masks(self.image, PPM, None)

    def test_off_axis_direction_is_found(self):
        found = wings.wing_angles(self.walls, PPM)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0] % 90, ANGLE % 90, delta=2.0)

    def test_axis_aligned_plan_has_no_wing(self):
        straight = np.full((600, 900, 3), 255, np.uint8)
        cv2.rectangle(straight, (100, 100), (800, 500), (0, 0, 0), 6)
        walls, _ = analyze_plan.wall_masks(straight, PPM, None)
        self.assertEqual(wings.wing_angles(walls, PPM), [])

    def test_rotation_round_trip_keeps_labels(self):
        labels = np.zeros((300, 500), np.int32)
        labels[100:200, 150:350] = 3
        matrix, size = wings.rotation(labels.shape, 30)
        turned = wings.rotate_image(labels.astype(np.uint8), matrix, size)
        back = wings.unrotate_labels(turned.astype(np.int32), matrix, labels.shape)
        self.assertGreater((back == labels).mean(), 0.98)

    def test_small_wing_fragment_does_not_split_a_boundary_flat(self):
        owners = np.zeros((40, 80), np.int32)
        owners[4:36, 4:61] = 1
        owners[4:36, 63:77] = 2
        wall = np.zeros_like(owners, np.uint8)
        wall[:, 61:63] = 255
        base = wings.Segmentation(owners, ("A1", "A2"), {"A1": 4, "A2": 2}, wall)
        region = np.zeros_like(owners, bool)
        region[:, 47:] = True
        turned = np.zeros_like(owners)
        turned[6:34, 49:61] = 1
        turned[4:36, 63:77] = 2
        wing = wings.Segmentation(turned, ("B1", "B2"), {"B1": 1, "B2": 2}, wall)
        merged = wings.merge_wings(base, [(wing, region)], 100)
        self.assertEqual(len(merged.names), 2)
        self.assertEqual(merged.owners[18, 55], merged.owners[18, 10])
        self.assertNotEqual(merged.owners[18, 55], merged.owners[18, 70])
        self.assertFalse(merged.owners[:, 61:63].any())

    def test_turned_block_becomes_flats_with_correct_area(self):
        geometry = self.image
        base, _, _ = analyze_plan.segment(geometry, PPM, 1.2, [], [], False, 8.0, "corners", 0.1, True)
        found = analyze_plan.wing_segmentations(geometry, PPM, base.walls, 1.2, 8.0, "corners", 0.1)
        self.assertEqual(len(found), 1)
        merged = wings.merge_wings(base, found, 8 * PPM * PPM)
        self.assertEqual(len(merged.names), 1)
        area = (merged.owners == 1).sum() / (PPM * PPM)
        # inner size of the block: (10.5 - 0.5 - 0.16) x (6.5 - 0.5 - 0.16) m, door closed by the opening
        self.assertAlmostEqual(area, 9.84 * 5.84 - 0.16 * 5.84, delta=3.0)


if __name__ == "__main__":
    unittest.main()
