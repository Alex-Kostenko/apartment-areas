# LSD: floor-plan analysis (Python, LSD/Hough)

A standalone backend: FastAPI + OpenCV. Line segments come from `cv2.createLineSegmentDetector`; walls are pairs of
parallel segments at any angle (diagonal wings, partitions, stubs). See `PLAN.md`; open questions are in `QUESTIONS.md`.

```bash
cd LSD
../.venv/bin/pip install -r requirements.txt           # or use your own venv
../.venv/bin/python scripts/setup_tessdata.py          # OCR models deu/eng/osd -> LSD/tessdata (needs tesseract >= 4)
../.venv/bin/python -m lsd_plan.cli ../samples/example2_input.pdf --out out --lang en
../.venv/bin/python -m uvicorn lsd_plan.service:app --port 8765
curl -F file=@../samples/example2_input.pdf -F locale=en http://localhost:8765/analyze
../.venv/bin/python -m pytest -q                       # tests
../.venv/bin/python scripts/eval_example2.py           # IoU against the reference -> reports/example2.json
```

OCR: the system `tesseract` with the models from `LSD/tessdata` (German comes from the site's npm package
`@tesseract.js-data/deu` or from `tessdata_fast`; use `LSD_TESSDATA_DIR` for another directory). Languages in priority
order are set by `OCR_LANGUAGES` (`deu`, then `eng`). The sheet is read in 2400 px tiles at full resolution, in
parallel: the handwritten labels of old scans (about 12 px high) disappear if the sheet is downscaled. Without
`LSD/tessdata` the system tessdata is used (usually `eng` only).

Pipeline: `plan_io → ink → segments → orientation → pairs → walls → rooms → fill → ocr → apartments → render` (`pipeline.py`).
The code is separate from `lib/` (TypeScript) and `python/`.
