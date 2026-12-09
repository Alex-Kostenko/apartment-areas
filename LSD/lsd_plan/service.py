"""FastAPI-сервіс: GET /health, POST /analyze (multipart: file + необовʼязкові поля параметрів)."""
from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from . import config as C
from .options import build_options
from .plan_io import InputError

log = logging.getLogger("lsd_plan")
app = FastAPI(title="LSD floor-plan analyzer", version="0.1.0")

_ANALYSIS_SLOTS = asyncio.Semaphore(C.MAX_CONCURRENT)
_SIGNATURES = {
    (".pdf",): (b"%PDF-",),
    (".png",): (b"\x89PNG\r\n\x1a\n",),
    (".jpg", ".jpeg"): (b"\xff\xd8\xff",),
    (".tif", ".tiff"): (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"),
    (".bmp",): (b"BM",),
}
_ALLOWED = {ext for extensions in _SIGNATURES for ext in extensions} | {".webp"}


def _sniff_extensions(data: bytes) -> tuple[str, ...]:
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return (".webp",)
    return next((extensions for extensions, signatures in _SIGNATURES.items()
                 if data.startswith(signatures)), ())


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
    extension = Path(name).suffix
    if extension not in _ALLOWED:
        raise HTTPException(status_code=415, detail="unsupported file type")
    data = await file.read(C.MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    if len(data) > C.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file too large")
    detected = _sniff_extensions(data)
    if not detected:
        raise HTTPException(status_code=400, detail="unrecognized file signature")
    if extension not in detected:
        raise HTTPException(status_code=415, detail="file signature does not match its extension")

    if _ANALYSIS_SLOTS.locked():
        raise HTTPException(status_code=503, detail="analysis is busy")
    async with _ANALYSIS_SLOTS:
        try:
            return await run_in_threadpool(
                _analyze_response, data, name,
                {"locale": locale, "region": region, "dpi": dpi, "paper_scale": paper_scale,
                 "px_per_m": px_per_m, "max_opening_m": max_opening_m, "ocr": ocr, "page": page},
            )
        except InputError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception:
            log.exception("analysis failed")
            raise HTTPException(status_code=500, detail="analysis failed") from None


def _analyze_response(data: bytes, name: str, form: dict) -> dict:
    from .pipeline import analyze_bytes
    from .room_areas import room_payload

    options = build_options(form, pdf=Path(name).suffix == ".pdf")
    result = analyze_bytes(data, name, options)
    return {
        "ok": True,
        "seconds": round(result.seconds, 2),
        "scale": {"px_per_m": round(result.scale.px_per_m, 2), "source": result.scale.source},
        "warnings": list(result.warnings),
        "apartments": [
            {"id": a.id, "area_m2": round(a.area_m2, 1), "confidence": a.confidence, "rooms": len(a.room_areas),
             "color": list(a.color), "notes": list(a.notes), **room_payload(a)}
            for a in result.apartments
        ],
        "colored_png": base64.b64encode(result.colored_png).decode("ascii"),
    }
