"""Prepare LSD/tessdata with the German OCR model next to English (used via `--tessdata-dir`).

German comes from the site's npm package @tesseract.js-data/deu when installed, otherwise from
tessdata_fast on GitHub; eng/osd are copied from the system Tesseract or downloaded the same way.
Usage: ../.venv/bin/python scripts/setup_tessdata.py [--force]
"""
from __future__ import annotations

import argparse
import gzip
import logging
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "tessdata"
NPM_DEU = ROOT.parent / "node_modules" / "@tesseract.js-data" / "deu" / "4.0.0_best_int" / "deu.traineddata.gz"
REMOTE = "https://github.com/tesseract-ocr/tessdata_fast/raw/main/{lang}.traineddata"
LANGUAGES = ("deu", "eng", "osd")
MIN_MODEL_BYTES = 100_000
log = logging.getLogger("setup_tessdata")


def _system_tessdata() -> Path | None:
    command = shutil.which("tesseract")
    if not command:
        return None
    out = subprocess.run([command, "--list-langs"], capture_output=True, text=True, timeout=30).stdout
    header = out.splitlines()[0] if out else ""
    if '"' not in header:
        return None
    path = Path(header.split('"')[1])
    return path if path.is_dir() else None


def _download(lang: str, target: Path) -> None:
    url = REMOTE.format(lang=lang)
    log.info("downloading %s", url)
    with urllib.request.urlopen(url, timeout=120) as response, target.open("wb") as out:  # noqa: S310 fixed https URL
        shutil.copyfileobj(response, out)


def _install(lang: str, system: Path | None, target: Path) -> str:
    if lang == "deu" and NPM_DEU.is_file():
        with gzip.open(NPM_DEU, "rb") as src, target.open("wb") as out:
            shutil.copyfileobj(src, out)
        return "npm @tesseract.js-data/deu"
    if system and (system / f"{lang}.traineddata").is_file():
        shutil.copyfile(system / f"{lang}.traineddata", target)
        return f"system {system}"
    _download(lang, target)
    return "tessdata_fast"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace models that already exist")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    TARGET.mkdir(exist_ok=True)
    system = _system_tessdata()
    for lang in LANGUAGES:
        target = TARGET / f"{lang}.traineddata"
        if target.is_file() and not args.force:
            log.info("%s: already present", lang)
            continue
        partial = target.with_suffix(".part")
        try:
            source = _install(lang, system, partial)
            if partial.stat().st_size < MIN_MODEL_BYTES:
                raise OSError(f"{lang}: model file is too small")
            partial.replace(target)
        except (OSError, subprocess.SubprocessError) as exc:
            partial.unlink(missing_ok=True)
            log.error("%s: %s", lang, exc)
            return 1
        log.info("%s: installed from %s", lang, source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
