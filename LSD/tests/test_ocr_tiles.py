"""OCR in overlapping tiles at full resolution: coverage, single ownership, coordinate offsets."""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from lsd_plan import config as C
from lsd_plan import ocr
from lsd_plan.ocr_tiles import Tile, owns, plan_tiles
from lsd_plan.types import Word


@pytest.mark.parametrize("height, width", [(100, 100), (2461, 8860), (5000, 2401)])
def test_tiles_cover_image_and_cores_partition_it(height, width):
    tiles = plan_tiles(height, width, size=2400, overlap=160)
    count = np.zeros((height, width), np.int32)
    for tile in tiles:
        assert tile.x1 - tile.x0 <= 2400 and tile.y1 - tile.y0 <= 2400
        count[tile.cy0:tile.cy1, tile.cx0:tile.cx1] += 1
    assert (count == 1).all(), "every pixel belongs to exactly one tile core"


def test_word_in_overlap_is_owned_by_one_tile():
    tiles = plan_tiles(100, 300, size=160, overlap=40)
    word = Word("Küche", 150, 10, 170, 20, 90)
    assert sum(owns(tile, word) for tile in tiles) == 1


def test_single_tile_owns_everything():
    (tile,) = plan_tiles(50, 60, size=100, overlap=10)
    assert tile == Tile(0, 0, 60, 50, 0, 0, 60, 50)


def test_run_ocr_reads_tiles_and_offsets_words(monkeypatch, tmp_path):
    monkeypatch.setenv("TESSERACT_CMD", "/fake/tesseract")
    monkeypatch.setenv("LSD_TESSDATA_DIR", str(tmp_path / "missing"))
    monkeypatch.setattr(C, "OCR_TILE_PX", 100)
    monkeypatch.setattr(C, "OCR_TILE_OVERLAP_PX", 20)
    images = []

    def run(args, **kwargs):
        if args[-1] == "--list-langs":
            return SimpleNamespace(stdout="deu\neng\n")
        images.append(args)
        # The same word at tile-local (10, 10) in every tile.
        return SimpleNamespace(stdout="left\ttop\twidth\theight\tconf\ttext\n10\t10\t8\t6\t90\tBad\n")

    monkeypatch.setattr(subprocess, "run", run)
    ocr._languages.cache_clear()
    words = ocr.run_ocr(np.zeros((150, 250, 3), np.uint8))
    ocr._languages.cache_clear()
    tiles = plan_tiles(150, 250, size=100, overlap=20)
    assert len(images) == len(tiles) > 1
    expected = sorted((t.x0 + 10, t.y0 + 10) for t in tiles if owns(t, Word("", t.x0 + 10, t.y0 + 10, t.x0 + 18, t.y0 + 16, 0)))
    assert sorted((w.x0, w.y0) for w in words) == expected
