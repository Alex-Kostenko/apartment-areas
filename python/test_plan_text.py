"""Tests for reading plan text: word meaning, room assignment, kitchen-based splitting, tesseract smoke test."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze_plan import read_turned  # noqa: E402
from wings import rotation, rotate_image  # noqa: E402
import grouping  # noqa: E402
import ocr  # noqa: E402
import plan_text  # noqa: E402
from ocr import Word  # noqa: E402


def word(text: str, x: float, y: float, height: float = 12) -> Word:
    return Word(text, x, y, height, 80)


class MeaningTests(unittest.TestCase):
    def test_kitchen_spellings_from_ocr_are_recognised_and_others_are_not(self):
        for text in ("Küche", "Kiche", "Kiiche", "Kuche", "KÜCHE"):
            self.assertTrue(plan_text._like(text, plan_text.KITCHEN), text)
        for text in ("Zimmer", "Bad", "Fenster", "Kino"):
            self.assertFalse(plan_text._like(text, plan_text.KITCHEN), text)

    def test_area_needs_a_unit_so_wall_dimensions_are_ignored(self):
        words = [word("16.00", 100, 50), word("m?", 140, 50),   # "16.00 m2" in two words
                 word("21.9082", 100, 90),                       # unit glued and garbled
                 word("2.50", 300, 50),                          # a dimension line, no unit
                 word("11.34", 300, 90), word("Zimmer", 340, 90)]
        values = [value for _, value in plan_text._printed_values(words)]
        self.assertEqual(values, [16.0, 21.9])

    def test_floor_prefix_takes_precedence_and_window_area_is_ignored(self):
        words = [
            Word("16.5", 40, 32, 12, 40, ("BF:", "16.5"), 1),
            Word("18.00", 40, 52, 12, 90, ("18.00", "m2"), 0),
            Word("20.00", 40, 70, 12, 90, ("F.F.", "20.00", "m2"), 1),
        ]
        labels = np.ones((90, 100), np.int32)
        texts = plan_text.room_texts(words, labels, (1.0, 1.0), {1: 18.0})
        self.assertEqual(plan_text.printed_area(texts[1]), 16.5)
        self.assertEqual([value for _, value in plan_text._printed_values(words)], [16.5, 18.0])

    def test_printed_area_far_from_measured_room_is_dropped(self):
        labels = np.zeros((100, 200), np.int32)
        labels[:, :100], labels[:, 100:] = 1, 2
        words = [word("Küche", 50, 30), word("9.20", 40, 50), word("m2", 70, 50),
                 word("1.45", 150, 50), word("m2", 180, 50),           # window area in room 2 (measured 16 m2)
                 word("16.00", 130, 70), word("m2", 160, 70)]
        texts = plan_text.room_texts(words, labels, (1.0, 1.0), {1: 9.0, 2: 16.0})
        self.assertTrue(texts[1].kitchen)
        self.assertEqual(plan_text.printed_area(texts[1]), 9.2)
        self.assertEqual(plan_text.printed_area(texts[2]), 16.0)

    def test_word_on_wall_pixels_is_assigned_to_the_room_next_to_it(self):
        labels = np.zeros((60, 60), np.int32)
        labels[:, 30:] = 5
        texts = plan_text.room_texts([word("Küche", 28, 30)], labels, (1.0, 1.0), {5: 9.0})
        self.assertTrue(texts[5].kitchen)


class SplitTests(unittest.TestCase):
    graph = {1: {2: 1.0}, 2: {1: 1.0, 3: 1.0}, 3: {2: 1.0, 4: 1.0}, 4: {3: 1.0}}
    groups = {room: "A1" for room in graph}

    def test_two_kitchens_make_two_flats(self):
        texts = {1: plan_text.RoomText(kitchen=True), 4: plan_text.RoomText(kitchen=True)}
        area = {1: 20.0, 2: 20.0, 3: 20.0, 4: 20.0}
        result = grouping.split_by_kitchens(self.groups, self.graph, texts, area)
        self.assertEqual(result[1], result[2])
        self.assertEqual(result[3], result[4])
        self.assertNotEqual(result[1], result[4])

    def test_split_is_refused_when_a_part_is_too_small_for_a_flat(self):
        texts = {1: plan_text.RoomText(kitchen=True), 2: plan_text.RoomText(kitchen=True)}
        area = {1: 4.0, 2: 6.0, 3: 30.0, 4: 30.0}
        self.assertEqual(grouping.split_by_kitchens(self.groups, self.graph, texts, area), self.groups)

    def test_single_kitchen_changes_nothing(self):
        texts = {1: plan_text.RoomText(kitchen=True)}
        area = {1: 20.0, 2: 20.0, 3: 20.0, 4: 20.0}
        self.assertEqual(grouping.split_by_kitchens(self.groups, self.graph, texts, area), self.groups)


@unittest.skipUnless(ocr.available_languages()[1], "tesseract with language data is not installed")
class TesseractSmokeTest(unittest.TestCase):
    def test_printed_label_is_read(self):
        page = np.full((300, 700, 3), 255, np.uint8)
        cv2.putText(page, "Zimmer 1", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(page, "B.F. 22.00 m2", (40, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
        words = ocr.read_words(page)
        self.assertIn("Zimmer", [item.text for item in words])
        values = [value for _, value in plan_text._printed_values(words)]
        self.assertIn(22.0, values)
        found = next(item for item in words if item.text == "Zimmer")
        self.assertAlmostEqual(found.x, 40 + 105, delta=60)
        self.assertLess(found.y, 120)

    def test_sideways_wing_caption_returns_to_its_own_room(self):
        page = np.full((200, 340, 3), 255, np.uint8)
        cv2.putText(page, "Zimmer 2", (22, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(page, "B.F. 17.50 m2", (22, 111), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        matrix, size = rotation(page.shape[:2], -40)
        skewed = rotate_image(page, matrix, size)
        matrix2, size2 = rotation(skewed.shape[:2], 130)
        result = read_turned(skewed, np.ones(skewed.shape[:2], bool), 130, size2[::-1])
        self.assertIsNotNone(result)
        found = next(word for word, value in plan_text._printed_values(result.words) if value == 17.5)
        prefix_width = cv2.getTextSize("B.F. ", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
        digit_width = cv2.getTextSize("17.50", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
        expected = matrix2 @ np.append(matrix @ np.array([22 + prefix_width + digit_width / 2, 104, 1]), 1)
        self.assertAlmostEqual(found.x, expected[0], delta=18)
        self.assertAlmostEqual(found.y, expected[1], delta=18)

    def test_blank_page_gives_no_words(self):
        self.assertEqual(ocr.read_words(np.full((200, 200, 3), 255, np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
