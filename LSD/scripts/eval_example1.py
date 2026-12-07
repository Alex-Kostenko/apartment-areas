"""Report apartment counts and relative area errors for both example1 regions."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lsd_plan.options import AnalyzeOptions  # noqa: E402
from lsd_plan.pipeline import analyze_path  # noqa: E402

REGIONS = ((0.45, 0.055, 0.40, 0.415), (0.452, 0.527, 0.40, 0.41))
SAMPLE = ROOT.parent / "samples" / "example1_input.pdf"
REFERENCE = ROOT.parent / "results" / "refined" / "example1_input_areas.csv"


def evaluate_plan(plan, region, references):
    result = analyze_path(str(SAMPLE), AnalyzeOptions(region=region))
    measured = {f"P{plan}-{apartment.id}": apartment.area_m2 for apartment in result.apartments}
    return {
        "plan": plan,
        "groups": len(measured),
        "expected_groups": len(references),
        "areas_m2": {key: round(value, 1) for key, value in measured.items()},
        "reference_m2": references,
        "relative_errors": {
            key: round(measured[key] / value - 1, 4) if key in measured else None
            for key, value in references.items()
        },
        "unmatched_groups": [key for key in measured if key not in references],
    }


def main() -> int:
    with REFERENCE.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    report = [
        evaluate_plan(plan, region, {
            row["id"]: float(row["area_m2"]) for row in rows if int(row["plan"]) == plan
        })
        for plan, region in enumerate(REGIONS, 1)
    ]
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
