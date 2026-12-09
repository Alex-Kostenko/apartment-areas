"""CLI: python -m lsd_plan.cli plan.pdf --out out/ [--region x,y,w,h] [--lang en|he|uk]."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .options import build_options
from .pipeline import analyze_bytes
from .room_areas import room_payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="lsd_plan")
    ap.add_argument("input")
    ap.add_argument("--out", default="out")
    ap.add_argument("--region", default="")
    ap.add_argument("--dpi", default="")
    ap.add_argument("--scale", default="100", dest="paper_scale")
    ap.add_argument("--lang", default="en", dest="locale")
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--no-repeats", action="store_true")
    args = ap.parse_args(argv)
    path = Path(args.input)
    try:
        options = build_options({**vars(args), "ocr": "off" if args.no_ocr else "on",
                                 "repeats": "off" if args.no_repeats else "on"})
        result = analyze_bytes(path.read_bytes(), path.name.lower(), options)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    (out / f"{stem}_colored.png").write_bytes(result.colored_png)
    rows = [{"id": a.id, "area_m2": round(a.area_m2, 1), "confidence": a.confidence, "notes": list(a.notes), **room_payload(a)}
            for a in result.apartments]
    (out / f"{stem}_areas.json").write_text(json.dumps({"apartments": rows, "warnings": list(result.warnings)}, indent=2,
                                                       ensure_ascii=False))
    sys.stdout.write(json.dumps(rows, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
