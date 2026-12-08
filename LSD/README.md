# LSD — аналіз планів поверхів (Python, LSD/Hough)

Окремий бекенд: FastAPI + OpenCV. Відрізки знаходить `cv2.createLineSegmentDetector`, стіни — це пари паралельних
відрізків під будь-яким кутом (діагональні крила, перегородки, стубби). Див. `PLAN.md`; відкриті питання — `QUESTIONS.md`.

```bash
cd LSD
../.venv/bin/pip install -r requirements.txt           # або свій venv
../.venv/bin/python scripts/setup_tessdata.py          # моделі OCR deu/eng/osd → LSD/tessdata (потрібен tesseract ≥ 4)
../.venv/bin/python -m lsd_plan.cli ../samples/example2_input.pdf --out out --lang uk
../.venv/bin/python -m uvicorn lsd_plan.service:app --port 8765
curl -F file=@../samples/example2_input.pdf -F locale=en http://localhost:8765/analyze
../.venv/bin/python -m pytest -q                       # тести
../.venv/bin/python scripts/eval_example2.py           # IoU до еталона → reports/example2.json
```

OCR: системний `tesseract` з моделями з `LSD/tessdata` (німецька — з npm-пакета `@tesseract.js-data/deu` сайту або
`tessdata_fast`; інша тека — `LSD_TESSDATA_DIR`). Мови за пріоритетом — `OCR_LANGUAGES` (`deu`, потім `eng`). Аркуш
читається плитками 2400 px у повній роздільності, паралельно: рукописні підписи старих сканів (≈ 12 px заввишки)
зникають, якщо стискати аркуш. Без `LSD/tessdata` використовується системна tessdata (зазвичай лише `eng`).

Конвеєр: `plan_io → ink → segments → orientation → pairs → walls → rooms → fill → ocr → apartments → render` (`pipeline.py`).
Окремий код від `lib/` (TypeScript) та `python/`.
