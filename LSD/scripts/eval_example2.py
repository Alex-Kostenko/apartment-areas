"""Compares the pipeline result with the reference samples/example2_reference.pdf: IoU and areas. Run: python scripts/eval_example2.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import fitz
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lsd_plan.evaluate import evaluate  # noqa: E402
from lsd_plan.options import AnalyzeOptions  # noqa: E402
from lsd_plan.pipeline import analyze_path  # noqa: E402
from lsd_plan.plan_io import load_plan  # noqa: E402

SAMPLES = ROOT.parent / "samples"
PRINTED = {"A1": 105.0, "A2": 87.6, "A3": 50.7, "A4": 55.1, "A5": 64.4, "A6": 62.5, "A7": 82.5, "A8": 62.4,
           "A9": 80.8, "A10": 60.9, "A11": 80.7, "A12": 78.0, "A13": 115.2, "A14": 61.0, "A15": 80.0}


def match_areas(measured: list, printed: dict, tol: float = 0.15) -> list:
    """Greedy one-to-one matching of measured areas to printed ones, smallest relative error first."""
    pairs = sorted((abs(m / v - 1), i, k) for i, m in enumerate(measured) for k, v in printed.items())
    used_m, used_p, matched = set(), set(), []
    for err, i, k in pairs:
        if err <= tol and i not in used_m and k not in used_p:
            used_m.add(i)
            used_p.add(k)
            matched.append({"printed": k, "measured": round(measured[i], 1), "rel_error": round(err, 3)})
    return matched


def render_reference(width: int, height: int) -> np.ndarray:
    with fitz.open(str(SAMPLES / "example2_reference.pdf")) as doc:
        page = doc[0]
        zoom = width / page.rect.width
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)


def main() -> int:
    src = SAMPLES / "example2_input.pdf"
    plan = load_plan(str(src))
    result = analyze_path(str(src), AnalyzeOptions())
    colored = cv2.cvtColor(cv2.imdecode(np.frombuffer(result.colored_png, np.uint8), 1), cv2.COLOR_BGR2RGB)
    ref = render_reference(plan.gray.shape[1], plan.gray.shape[0])
    scores = evaluate(colored, plan.gray, ref, pred_painted=result.owner >= 0)
    areas = {a.id: round(a.area_m2, 1) for a in result.apartments}
    errors = {k: round(areas[k] / v - 1, 3) for k, v in PRINTED.items() if k in areas}
    matched = match_areas([a.area_m2 for a in result.apartments], PRINTED)
    report = {"iou": scores, "apartments": len(result.apartments), "matched": len(matched),
              "matches": matched, "areas": areas, "rel_error": errors,
              "seconds": round(result.seconds, 1)}
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "example2.json").write_text(json.dumps(report, indent=2))
    sys.stdout.write(json.dumps({k: report[k] for k in ("iou", "apartments", "matched", "seconds")}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
