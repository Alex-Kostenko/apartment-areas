"""Tesseract with the project-local tessdata (German model) and TSV output without config files."""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from lsd_plan import ocr

TSV = "left\ttop\twidth\theight\tconf\ttext\n1\t2\t3\t4\t91\tKüche\n"


@pytest.fixture
def fake_tesseract(monkeypatch):
    calls: list[list[str]] = []

    def install(languages: str):
        def run(args, **kwargs):
            calls.append(list(args))
            return SimpleNamespace(stdout=languages if args[-1] == "--list-langs" else TSV)

        monkeypatch.setenv("TESSERACT_CMD", "/fake/tesseract")
        monkeypatch.setattr(subprocess, "run", run)
        ocr._languages.cache_clear()
        return calls

    yield install
    ocr._languages.cache_clear()


def _recognition(calls):
    return next(args for args in calls if args[-1] != "--list-langs")


def test_local_tessdata_dir_is_used_for_listing_and_recognition(fake_tesseract, monkeypatch, tmp_path):
    (tmp_path / "deu.traineddata").write_bytes(b"x")
    monkeypatch.setenv("LSD_TESSDATA_DIR", str(tmp_path))
    calls = fake_tesseract("List of available languages (2):\ndeu\neng\n")
    assert [w.text for w in ocr.run_ocr(np.zeros((8, 8, 3), np.uint8))] == ["Küche"]
    for args in calls:
        assert args[args.index("--tessdata-dir") + 1] == str(tmp_path)


def test_tsv_is_requested_without_a_config_file(fake_tesseract, monkeypatch, tmp_path):
    monkeypatch.setenv("LSD_TESSDATA_DIR", str(tmp_path / "missing"))
    calls = fake_tesseract("eng\n")
    ocr.run_ocr(np.zeros((8, 8, 3), np.uint8))
    args = _recognition(calls)
    assert "tessedit_create_tsv=1" in args
    assert args[-1] != "tsv"
    assert "--tessdata-dir" not in args, "a missing directory falls back to the system tessdata"


@pytest.mark.parametrize("languages, selected", [
    ("deu\neng\n", "deu+eng"),
    ("eng\n", "eng"),
    ("deu\n", "deu"),
])
def test_combined_language_needs_every_part(fake_tesseract, monkeypatch, tmp_path, languages, selected):
    monkeypatch.setenv("LSD_TESSDATA_DIR", str(tmp_path / "missing"))
    calls = fake_tesseract(languages)
    ocr.run_ocr(np.zeros((8, 8, 3), np.uint8), lang_pref=("deu+eng", "deu", "eng"))
    args = _recognition(calls)
    assert args[args.index("-l") + 1] == selected
