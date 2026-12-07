"""Tests for corner based room detection."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from room_detect import detect_rooms  # noqa: E402

PPM = 38


def building() -> np.ndarray:
    """A 300 x 200 px box split by a vertical partition with a 40 px door gap."""
    walls = np.zeros((260, 360), bool)
    walls[20:26, 20:340] = walls[200:206, 20:340] = True
    walls[20:206, 20:26] = walls[20:206, 334:340] = True
    walls[20:80, 170:176] = walls[130:206, 170:176] = True
    return walls


def room_at(found, y: int, x: int) -> int:
    return int(found.labels[y, x])


class DetectRoomsTests(unittest.TestCase):
    def test_door_gap_is_closed_and_rooms_are_separate(self):
        found = detect_rooms(building(), PPM)
        left, right = room_at(found, 110, 100), room_at(found, 110, 250)
        self.assertGreater(left, 0)
        self.assertGreater(right, 0)
        self.assertNotEqual(left, right)
        self.assertTrue(found.closure[80:130, 168:178].any())

    def test_wall_pixels_are_never_closure(self):
        walls = building()
        found = detect_rooms(walls, PPM)
        self.assertFalse((found.closure & walls).any())

    def test_aligned_corners_inside_one_room_do_not_cut_it(self):
        walls = building()
        walls[100:108, 60:68] = True  # two pillars on one row inside the left room
        walls[100:108, 120:128] = True
        found = detect_rooms(walls, PPM)
        self.assertEqual(room_at(found, 60, 100), room_at(found, 150, 100))

    def test_threshold_must_be_a_share(self):
        with self.assertRaises(ValueError):
            detect_rooms(building(), PPM, corners_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
