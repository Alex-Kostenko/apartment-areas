"""Recognize plan labels with the Tesseract CLI."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
from difflib import SequenceMatcher
from functools import lru_cache
import io
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unicodedata

import cv2
import numpy as np

from . import config as C
from .ocr_tiles import owns, plan_tiles
from .types import Scale, Word

APARTMENT_ID_RE = re.compile(r"^A\d{1,3}$", re.ASCII)
_AREA_RE = re.compile(r"(?<![\w.,-])(\d+(?:[.,]\d+)?)\s*m\s*[2²](?!\w)", re.IGNORECASE)
_FLOOR_PREFIX = re.compile(r"^[^\w]*b\.?f\.?\s*[:;]?\s*(?=$|\d|\s)", re.I)
_WINDOW_PREFIX = re.compile(r"^[^\w]*f\.?f\.?\s*[:;]?\s*(?=$|\d|\s)", re.I)
_FLOOR_NUMBER = re.compile(r"^(\d+(?:[.,]\d+)?)(?=\s*m|\s*$)", re.I)
_LOG = logging.getLogger(__name__)


def run_ocr(
    rgb: np.ndarray, lang_pref: tuple[str, ...] = C.OCR_LANGUAGES, scale: Scale | None = None,
) -> list[Word]:
    """Return recognized words in image coordinates and log OCR failure reasons."""
    try:
        command = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
        if not command:
            raise FileNotFoundError("tesseract")
        tessdata = _tessdata_args()
        langs = _languages(command, tessdata)
        language = next((lang for lang in lang_pref if all(part in langs for part in lang.split("+"))), None)
        if language is None:
            _LOG.warning("Tesseract has none of the requested OCR languages")
            return []
        with TemporaryDirectory() as directory:
            image = _ocr_image(rgb)
            args = (*tessdata, "-l", language, "--psm", "11", *_TSV_ARGS)
            words = _read_tiles(command, args, image, Path(directory))
            x = rgb.shape[1] / image.shape[1]
            y = rgb.shape[0] / image.shape[0]
            return [replace(word, x0=word.x0 * x, x1=word.x1 * x,
                            y0=word.y0 * y, y1=word.y1 * y) for word in words]
    except FileNotFoundError:
        _LOG.warning("Tesseract executable was not found")
    except subprocess.TimeoutExpired as exc:
        _LOG.warning("Tesseract OCR timed out%s", _stderr_snippet(exc))
    except subprocess.CalledProcessError as exc:
        _LOG.warning("Tesseract OCR could not process the image%s", _stderr_snippet(exc))
    except (OSError, cv2.error) as exc:
        _LOG.warning("Tesseract OCR could not process the image: %s", exc)
    return []


def _read_tiles(command: str, args: tuple[str, ...], image: np.ndarray, directory: Path) -> list[Word]:
    """Recognise full-resolution tiles in parallel; words in image coordinates, each reported once."""
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    tiles = plan_tiles(*image.shape[:2], C.OCR_TILE_PX, C.OCR_TILE_OVERLAP_PX)

    def read(index: int) -> list[Word]:
        tile = tiles[index]
        path = directory / f"tile{index}.png"
        if not cv2.imwrite(str(path), bgr[tile.y0:tile.y1, tile.x0:tile.x1]):
            raise OSError(f"could not write OCR tile {path.name}")
        words = _read_words(_tesseract(command, str(path), "stdout", *args))
        shifted = (replace(w, x0=w.x0 + tile.x0, x1=w.x1 + tile.x0, y0=w.y0 + tile.y0, y1=w.y1 + tile.y0)
                   for w in words)
        return [word for word in shifted if owns(tile, word)]

    with ThreadPoolExecutor(max_workers=min(C.OCR_WORKERS, len(tiles))) as pool:
        return [word for words in pool.map(read, range(len(tiles))) for word in words]


def _ocr_image(rgb: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    longest = max(height, width)
    if longest <= C.OCR_MAX_SIDE_PX:
        return rgb
    factor = C.OCR_MAX_SIDE_PX / longest
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def _stderr_snippet(exc: subprocess.SubprocessError) -> str:
    stderr = exc.stderr or ""
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    snippet = stderr[:C.OCR_STDERR_MAX_CHARS].strip()
    return f": {snippet}" if snippet else ""


# TSV through a parameter, not the `tsv` config file: a project-local tessdata has no configs/.
_TSV_ARGS = ("-c", "tessedit_create_tsv=1", "-c", "tessedit_create_txt=0")
_DEFAULT_TESSDATA = Path(__file__).resolve().parents[1] / "tessdata"


def _tessdata_args() -> tuple[str, ...]:
    """`--tessdata-dir` for the project-local models (scripts/setup_tessdata.py), if present."""
    directory = Path(os.environ.get("LSD_TESSDATA_DIR") or _DEFAULT_TESSDATA)
    if directory.is_dir() and any(directory.glob("*.traineddata")):
        return ("--tessdata-dir", str(directory))
    return ()


@lru_cache(maxsize=8)
def _languages(command: str, tessdata: tuple[str, ...] = ()) -> tuple[str, ...]:
    return tuple(_tesseract(command, *tessdata, "--list-langs").splitlines())


def _tesseract(command: str, *args: str) -> str:
    return subprocess.run(
        [command, *args], check=True, capture_output=True, encoding="utf-8",
        errors="replace", timeout=C.OCR_TIMEOUT_SECONDS, env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    ).stdout


def _read_words(tsv: str) -> list[Word]:
    words = []
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        try:
            text = (row["text"] or "").strip()
            x, y, width, height, conf = (float(row[key]) for key in (
                "left", "top", "width", "height", "conf",
            ))
        except (KeyError, TypeError, ValueError):
            continue
        if text and all(map(math.isfinite, (x, y, width, height, conf))) and width > 0 and height > 0 and conf >= 0:
            words.append(Word(text, x, y, x + width, y + height, conf))
    return words


def _matches(word: Word | str, labels: tuple[str, ...]) -> bool:
    text = word.text if isinstance(word, Word) else word
    normalized = unicodedata.normalize("NFKD", text.casefold())
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    tokens = re.findall(r"[^\W_]+", normalized)
    return any(
        SequenceMatcher(None, token, label).ratio() >= C.OCR_LABEL_SIMILARITY
        for token in tokens for label in labels
    )


def is_kitchen(word: Word | str) -> bool:
    return _matches(word, ("kuche", "kueche", "kitchen"))


def is_bathroom(word: Word | str) -> bool:
    text = word.text if isinstance(word, Word) else word
    text = re.sub(r"\bw\s*\.\s*c\b", "wc", text, flags=re.IGNORECASE)
    return _matches(text, ("bad", "wc", "dusche", "bath"))


def is_common(word: Word | str) -> bool:
    return _matches(word, ("treppenhaus", "podest", "flur", "hausgang", "vorplatz", "lift", "stairs"))


def is_outdoor(word: Word | str) -> bool:
    return _matches(word, ("balkon", "loggia", "terrasse"))


def parse_printed_area(text: str) -> float | None:
    if _WINDOW_PREFIX.match(text.strip()):
        return None
    match = _AREA_RE.search(text)
    return float(match[1].replace(",", ".")) if match else None


def has_floor_prefix(text: str) -> bool:
    return bool(_FLOOR_PREFIX.match(text.strip()))


def is_living(word: Word) -> bool:
    return _matches(word, ("wohnen", "wohnzimmer", "living"))


def is_private(word: Word) -> bool:
    return is_kitchen(word) or is_bathroom(word) or is_living(word) or _matches(
        word, ("zimmer", "esszimmer", "studio", "entree"),
    )


def is_shared_landing(word: Word) -> bool:
    return _matches(word, ("treppenhaus", "geschosspodest", "podest", "hausgang", "lift", "stairs"))


def _area_line(words, start):
    first = words[start]
    line = [first.text]
    previous = first
    for other in words[start + 1:]:
        if min(first.y1, other.y1) <= max(first.y0, other.y0):
            continue
        if other.x0 - previous.x1 > C.OCR_AREA_TOKEN_GAP_HEIGHT_RATIO * (first.y1 - first.y0):
            break
        if _WINDOW_PREFIX.match(other.text.strip()):
            break  # F.F. is a window area; its value must never be read as this caption's
        if other.x0 < previous.x1:
            continue
        line.append(other.text)
        previous = other
    return " ".join(line)


def floor_areas(words: list[Word]) -> list[float]:
    """Read BF values once per caption, including split tokens and missing units."""
    ordered = sorted(words, key=lambda word: word.x0)
    areas = []
    for index, word in enumerate(ordered):
        if not has_floor_prefix(word.text):
            continue
        line = _area_line(ordered, index).strip()
        prefix = _FLOOR_PREFIX.match(line)
        number = _FLOOR_NUMBER.match(line[prefix.end():])
        if number:
            token = number[1].replace(",", ".")
            value = float(token)
            if "." not in token and value > C.MAX_UNPUNCTUATED_FLOOR_M2:
                value /= 10
            if value > 0:
                areas.append(value)
    return areas
