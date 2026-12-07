"""Text of a plan page through the Tesseract command line (optional: the rest of the tool works without it).

The page is cut into overlapping tiles, each tile is enlarged and read in sparse-text mode, and the word boxes are
returned in the pixel coordinates of the input image.
"""
from __future__ import annotations

import csv
import gzip
import io
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

TILE_PX = 1000
OVERLAP_PX = 160
UPSCALE = 3.0
MIN_CONFIDENCE = 25
MIN_INK_SHARE = 0.002
WORKERS = 4
TIMEOUT_S = 120
LANGUAGES = ("deu", "eng")


@dataclass(frozen=True)
class Word:
    """A recognised word: centre and height in input pixels."""

    text: str
    x: float
    y: float
    height: float
    confidence: float
    line: tuple[str, ...] = ()
    line_index: int = 0


def _tessdata_dirs() -> list[Path]:
    found = [Path(os.environ[key]) for key in ("TESSDATA_PREFIX", "TESSDATA_DIR") if os.environ.get(key)]
    found += [Path("/opt/homebrew/share/tessdata"), Path("/usr/local/share/tessdata"),
              Path("/usr/share/tesseract-ocr/5/tessdata"), Path("/usr/share/tesseract-ocr/4.00/tessdata"),
              Path("/usr/share/tessdata")]
    return [path for path in found if path.is_dir()]


def available_languages() -> tuple[str | None, str]:
    """Tesseract data directory (None for its default) and the language string to use, '' when unavailable."""
    if not shutil.which("tesseract"):
        return None, ""
    options = [
        (str(directory), "+".join(name for name in LANGUAGES if (directory / f"{name}.traineddata").exists()))
        for directory in _tessdata_dirs()
    ]
    # A system English installation must not shadow German data in another directory.
    return max(options, key=lambda item: ("deu" in item[1], bool(item[1])), default=(None, ""))


@contextmanager
def _language_data():
    directory, language = available_languages()
    bundled = (Path(__file__).resolve().parents[1] / "node_modules" / "@tesseract.js-data" /
               "deu" / "4.0.0_best_int" / "deu.traineddata.gz")
    if "deu" not in language.split("+") and shutil.which("tesseract") and bundled.is_file():
        with tempfile.TemporaryDirectory() as temp:
            with gzip.open(bundled, "rb") as source, (Path(temp) / "deu.traineddata").open("wb") as target:
                shutil.copyfileobj(source, target)
            yield temp, "deu"
        return
    yield directory, language


def _run_tile(tile: np.ndarray, directory: str | None, language: str) -> list[dict]:
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "tile.png"
        cv2.imwrite(str(path), tile)
        command = ["tesseract", str(path), "stdout", "-l", language, "--psm", "11", "--dpi", "300",
                   "-c", "tessedit_create_tsv=1"]
        if directory:
            command[3:3] = ["--tessdata-dir", directory]
        env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
        done = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT_S, check=False, env=env)
    if done.returncode != 0:
        raise RuntimeError(f"tesseract failed: {done.stderr.strip()[:200]}")
    return list(csv.DictReader(io.StringIO(done.stdout), delimiter="\t", quoting=csv.QUOTE_NONE))


def _tile_words(gray: np.ndarray, x0: int, y0: int, directory: str | None, language: str) -> list[Word]:
    big = cv2.resize(gray, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    words = []
    # The unfiltered pass preserves decimal points. Median filtering suppresses scan speckles in the second pass.
    for variant in (big, cv2.medianBlur(big, 5)):
        lines: dict[tuple[str, ...], list[dict]] = {}
        for row in _run_tile(variant, directory, language):
            if row["level"] == "5" and row["text"].strip():
                key = tuple(row[field] for field in ("block_num", "par_num", "line_num"))
                lines.setdefault(key, []).append(row)
        for rows in lines.values():
            context = tuple(row["text"].strip() for row in rows)
            for index, row in enumerate(rows):
                text = context[index]
                confidence = float(row["conf"])
                if confidence < MIN_CONFIDENCE and not (confidence >= 10 and any(c.isdigit() for c in text)):
                    continue
                left, top, width, height = (
                    float(row[key]) / UPSCALE for key in ("left", "top", "width", "height")
                )
                words.append(Word(text, x0 + left + width / 2, y0 + top + height / 2,
                                  height, confidence, context, index))
    return words


def _merge_duplicates(words: list[Word]) -> list[Word]:
    """Words from overlapping tiles: keep the most confident one per place and text."""
    kept: dict[tuple[tuple, int, int], Word] = {}
    for word in sorted(words, key=lambda item: -item.confidence):
        # Keep distinct OCR line contexts so B.F./F.F. evidence survives alternate readings.
        context = (word.text.casefold(), word.line[:word.line_index], word.line[word.line_index + 1:])
        key = (context, round(word.x / 12), round(word.y / 12))
        near = [(context, key[1] + dx, key[2] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        if not any(item in kept for item in near):
            kept[key] = word
    return list(kept.values())


def read_words(image: np.ndarray, active: np.ndarray | None = None) -> list[Word]:
    """Words of a BGR or gray image. Tiles without ink, or outside the boolean `active` mask, are skipped."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape
    step = TILE_PX - OVERLAP_PX
    jobs = []
    for y in range(0, max(1, height - OVERLAP_PX), step):
        for x in range(0, max(1, width - OVERLAP_PX), step):
            tile = gray[y:y + TILE_PX, x:x + TILE_PX]
            if active is not None and not active[y:y + TILE_PX, x:x + TILE_PX].any():
                continue
            if (tile < 128).mean() < MIN_INK_SHARE:
                continue
            jobs.append((tile, x, y))
    with _language_data() as (directory, language):
        if not language:
            raise RuntimeError("tesseract is not installed or has no deu/eng language data")
        with ThreadPoolExecutor(WORKERS) as pool:
            batches = pool.map(lambda job: _tile_words(*job, directory, language), jobs)
            words = [word for batch in batches for word in batch]
    if active is not None:
        words = [word for word in words if active[min(height - 1, int(word.y)), min(width - 1, int(word.x))]]
    return _merge_duplicates(words)
