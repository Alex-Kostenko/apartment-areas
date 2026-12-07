"""Smoke and regression tests for the standalone CLI."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image


SCRIPT = Path(__file__).with_name("analyze_plan.py")
sys.path.insert(0, str(SCRIPT.parent))
import analyze_plan  # noqa: E402


class PlanCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        drawing = np.full((440, 660), 255, np.uint8)
        cv2.rectangle(drawing, (60, 70), (590, 350), 0, 7)
        cv2.line(drawing, (350, 70), (350, 153), 0, 7)
        cv2.line(drawing, (350, 188), (350, 350), 0, 7)
        cv2.line(drawing, (475, 70), (475, 350), 0, 7)
        self.raster = self.path / "fixture.png"
        Image.fromarray(drawing).save(self.raster, dpi=(101.6, 101.6))

    def invoke(self, *args, check=True):
        return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                              capture_output=True, text=True, check=check)

    def test_image_to_pdf_then_pdf_to_image(self):
        target = self.path / "colored.pdf"
        result = json.loads(self.invoke(self.raster, target, "--seed", "Left:0.22,0.25",
                                        "--seed", "Right:0.60,0.28", "--exclude", "0.80,0.25").stdout)
        self.assertEqual([a["id"] for a in result["apartments"]], ["Left", "Right"])
        self.assertTrue(all(a["area_m2"] > 0 for a in result["apartments"]))
        with pymupdf.open(target) as doc:
            self.assertEqual(len(doc), 1)
            self.assertTrue(doc[0].get_images())
        png = self.path / "colored.png"
        self.invoke(target, png)
        self.assertIsNotNone(cv2.imread(str(png)))

    def test_walls_and_excluded_rooms_are_uncolored(self):
        png = self.path / "colored.png"
        report = self.path / "areas.csv"
        result = json.loads(self.invoke(self.raster, png, "--seed", "A:0.22,0.25",
                                        "--exclude", "0.80,0.25", "--csv", report).stdout)
        self.assertEqual(result["mode"], "seeded")
        self.assertEqual(len(result["apartments"]), 1)
        self.assertEqual(result["apartments"][0]["rooms"], 2)
        image = cv2.imread(str(png))
        np.testing.assert_array_equal(image[105, 350], [0, 0, 0])
        np.testing.assert_array_equal(image[110, 540], [255, 255, 255])
        self.assertTrue(report.read_text().startswith("id,area_m2,pixels,rooms"))

    def test_seed_only_does_not_spread_to_connected_room(self):
        result = json.loads(self.invoke(self.raster, self.path / "one.png", "--seed-only",
                                        "--seed", "A:0.22,0.25").stdout)
        self.assertEqual(result["mode"], "seed-only")
        self.assertEqual(result["apartments"][0]["rooms"], 1)

    def test_unknown_scale_is_reported_and_input_cannot_be_overwritten(self):
        bare = self.path / "unknown-dpi.png"
        cv2.imwrite(str(bare), cv2.imread(str(self.raster)))
        result = json.loads(self.invoke(bare, self.path / "unknown-output.png").stdout)
        self.assertTrue(result["apartments"])
        self.assertTrue(all(a["area_m2"] is None for a in result["apartments"]))
        self.assertTrue(any("--dpi" in note for note in result["warnings"]))
        self.assertEqual(self.invoke(bare, bare, check=False).returncode, 2)


class GroupingTests(unittest.TestCase):
    def test_landing_between_two_flats_is_a_hub(self):
        # flats 1+2 and 3+4 are each 40 m2 of rooms; room 9 is a 3 m2 landing that both flats open onto
        graph = {1: {2: 1.0, 9: 1.0}, 2: {1: 1.0}, 3: {4: 1.0, 9: 1.0}, 4: {3: 1.0}, 9: {1: 1.0, 3: 1.0}}
        area = {1: 30.0, 2: 30.0, 3: 30.0, 4: 30.0, 9: 3.0}
        self.assertEqual(analyze_plan.find_hubs(graph, area), {9})

    def test_two_rooms_that_together_join_flats_are_both_hubs(self):
        graph = {1: {2: 1.0, 8: 1.0, 9: 1.0}, 2: {1: 1.0}, 3: {4: 1.0, 8: 1.0, 9: 1.0}, 4: {3: 1.0}, 8: {1: 1.0, 3: 1.0}, 9: {1: 1.0, 3: 1.0}}
        area = {1: 30.0, 2: 30.0, 3: 30.0, 4: 30.0, 8: 3.0, 9: 2.5}
        self.assertEqual(analyze_plan.find_hubs(graph, area), {8, 9})

    def test_flat_lobby_is_not_a_hub(self):
        graph = {1: {2: 1.0, 3: 1.0, 4: 1.0}, 2: {1: 1.0}, 3: {1: 1.0}, 4: {1: 1.0}}
        area = {1: 4.0, 2: 29.0, 3: 26.0, 4: 36.0}
        self.assertEqual(analyze_plan.find_hubs(graph, area), set())

    def test_small_groups_are_dropped_and_rest_renumbered(self):
        groups = {1: "A1", 2: "A1", 3: "A2", 4: "A3"}
        area = {1: 4.0, 2: 6.0, 3: 2.0, 4: 30.0}
        self.assertEqual(analyze_plan.keep_flats(groups, area, 8.0), {1: "A1", 2: "A1", 4: "A2"})

    def test_narrow_leak_does_not_link_rooms(self):
        labels = np.zeros((40, 41), np.int32)
        labels[:, :20], labels[:, 21:] = 1, 2
        walls = np.zeros_like(labels, dtype=bool)
        walls[:, 20] = True
        walls[10:13, 20] = False
        openings = np.zeros_like(walls)
        openings[10:13, 20] = True
        graph = analyze_plan.connections(labels, openings, walls, {1, 2}, 38)
        self.assertNotIn(2, graph[1])

    def test_open_door_links_across_two_temporary_closing_lines(self):
        labels = np.zeros((80, 100), np.int32)
        labels[:, :39], labels[:, 53:] = 1, 2
        labels[28:52, 41:51] = 3  # Tiny artificial cell between the two closing lines.
        walls = labels == 0
        walls[28:52, 39:53] = False
        openings = np.zeros_like(walls)
        openings[28:52, 39:41] = True
        openings[28:52, 51:53] = True
        connected = analyze_plan.connections(labels, openings, walls, {1, 2}, 38)
        self.assertIn(2, connected[1])
        walls[28:52, 46] = True  # A real wall blocks the same apparent doorway.
        blocked = analyze_plan.connections(labels, openings, walls, {1, 2}, 38)
        self.assertNotIn(2, blocked[1])

    def test_enclosed_fixture_is_painted_but_window_niche_is_not(self):
        owners = np.zeros((120, 160), np.int32)
        owners[10:110, 10:100] = 1
        walls = np.zeros_like(owners, dtype=np.uint8)
        owners[50:80, 40:60] = 0  # a tub pocket: floor surrounded by the flat's own floor
        owners[10:20, 120:150] = 0  # outside the flat entirely
        painted = analyze_plan.fill_fixtures(owners, walls, 38)
        self.assertEqual(painted[60, 50], 1)
        self.assertEqual(painted[15, 130], 0)


if __name__ == "__main__":
    unittest.main()
