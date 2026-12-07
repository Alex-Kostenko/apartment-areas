"""Recognize plan labels with the Tesseract CLI."""
from __future__ import annotations

import csv
from difflib import SequenceMatcher
import io
import logging
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unicodedata

import cv2
import numpy as np

from .config import OCR_LABEL_SIMILARITY, OCR_TIMEOUT_SECONDS
from .types import Scale, Word

TESSERACT = "/opt/homebrew/bin/tesseract"
APARTMENT_ID_RE = re.compile(r"^A\d{1,3}$", re.ASCII)
_AREA_RE = re.compile(r"(?<![\w.,-])(\d+(?:[.,]\d+)?)\s*m\s*[2²](?!\w)", re.IGNORECASE)
_LOG = logging.getLogger(__name__)


def run_ocr(
    rgb: np.ndarray, lang_pref: tuple[str, ...] = ("deu", "eng"), scale: Scale | None = None,
) -> list[Word]:
    """Return recognized words in image coordinates and log OCR failure reasons."""
    try:
        langs = _tesseract("--list-langs").splitlines()
        language = next((lang for lang in lang_pref if lang in langs), None)
        if language is None:
            _LOG.warning("Tesseract has none of the requested OCR languages")
            return []
        with TemporaryDirectory() as directory:
            path = Path(directory) / "plan.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                _LOG.warning("Could not write the OCR input image")
                return []
            return _read_words(_tesseract(str(path), "stdout", "-l", language, "--psm", "11", "tsv"))
    except FileNotFoundError:
        _LOG.warning("Tesseract executable was not found")
    except subprocess.TimeoutExpired:
        _LOG.warning("Tesseract OCR timed out")
    except (subprocess.CalledProcessError, OSError, cv2.error):
        _LOG.warning("Tesseract OCR could not process the image")
    return []


def _tesseract(*args: str) -> str:
    return subprocess.run(
        [TESSERACT, *args], check=True, capture_output=True, encoding="utf-8",
        errors="replace", timeout=OCR_TIMEOUT_SECONDS,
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
        SequenceMatcher(None, token, label).ratio() >= OCR_LABEL_SIMILARITY
        for token in tokens for label in labels
    )


def is_kitchen(word: Word | str) -> bool:
    return _matches(word, ("kuche", "kueche", "kitchen"))


def is_common(word: Word | str) -> bool:
    return _matches(word, ("treppenhaus", "podest", "flur", "hausgang", "vorplatz", "lift", "stairs"))


def is_outdoor(word: Word | str) -> bool:
    return _matches(word, ("balkon", "loggia", "terrasse"))


def parse_printed_area(text: str) -> float | None:
    match = _AREA_RE.search(text)
    return float(match[1].replace(",", ".")) if match else None
