"""FastAPI-сервіс: GET /health, POST /analyze (multipart: file + необовʼязкові поля параметрів)."""
from __future__ import annotations

import base64
import logging

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from . import config as C
from .options import build_options

log = logging.getLogger("lsd_plan")
app = FastAPI(title="LSD floor-plan analyzer", version="0.1.0")

_ALLOWED = (".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp")


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/analyze")
async def analyze_endpoint(
    file: UploadFile = File(...),
    locale: str = Form("en"),
    region: str = Form(""),
    dpi: str = Form(""),
    paper_scale: str = Form("100"),
    px_per_m: str = Form(""),
    max_opening_m: str = Form(""),
    ocr: str = Form("on"),
    page: str = Form("0"),
) -> dict:
    name = (file.filename or "").lower()
    if not name.endswith(_ALLOWED):
        raise HTTPException(status_code=415, detail="unsupported file type")
    data = await file.read(C.MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    if len(data) > C.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file too large")
    options = build_options(
        {"locale": locale, "region": region, "dpi": dpi, "paper_scale": paper_scale, "px_per_m": px_per_m,
         "max_opening_m": max_opening_m, "ocr": ocr, "page": page}
    )
    from .pipeline import analyze_bytes  # відкладений імпорт: тяжкі залежності

    try:
        result = analyze_bytes(data, name, options)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        log.exception("analysis failed")
        raise HTTPException(status_code=500, detail="analysis failed") from None
    return {
        "ok": True,
        "seconds": round(result.seconds, 2),
        "scale": {"px_per_m": round(result.scale.px_per_m, 2), "source": result.scale.source},
        "warnings": list(result.warnings),
        "apartments": [
            {"id": a.id, "area_m2": round(a.area_m2, 1), "confidence": a.confidence, "rooms": len(a.room_ids),
             "color": list(a.color), "notes": list(a.notes)}
            for a in result.apartments
        ],
        "colored_png": base64.b64encode(result.colored_png).decode("ascii"),
    }
