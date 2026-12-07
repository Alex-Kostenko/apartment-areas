# LSD — аналіз планів поверхів (Python, LSD/Hough)

Окремий бекенд: FastAPI + OpenCV. Відрізки знаходить `cv2.createLineSegmentDetector`, стіни — це пари паралельних
відрізків під будь-яким кутом (діагональні крила, перегородки, стубби). Див. `PLAN.md`; відкриті питання — `QUESTIONS.md`.

```bash
cd LSD
../.venv/bin/pip install -r requirements.txt           # або свій venv
../.venv/bin/python -m lsd_plan.cli ../samples/example2_input.pdf --out out --lang uk
../.venv/bin/python -m uvicorn lsd_plan.service:app --port 8765
curl -F file=@../samples/example2_input.pdf -F locale=en http://localhost:8765/analyze
../.venv/bin/python -m pytest -q                       # тести
../.venv/bin/python scripts/eval_example2.py           # IoU до еталона → reports/example2.json
```

Конвеєр: `plan_io → ink → segments → orientation → pairs → walls → rooms → fill → ocr → apartments → render` (`pipeline.py`).
Окремий код від `lib/` (TypeScript) та `python/`.
