"""Склейка етапів: файл → відрізки → смуги стін → кімнати → заливка → квартири → кольоровий PNG."""
from __future__ import annotations

import os
import tempfile
import time

import numpy as np

from .apartments import group_apartments
from .fill import clean_fill_edges, fill_pockets, finalize
from .ink import ink_map
from .messages import msg
from .ocr import run_ocr
from .options import AnalyzeOptions
from .orientation import dominant_angles
from .pairs import bands_mask, find_wall_bands
from .plan_io import load_plan
from .render import render_overlay
from .rooms import find_rooms
from .segments import detect_segments
from .stairs import detect_stairs
from .types import AnalysisResult
from .walls import wall_masks


def analyze_bytes(data: bytes, filename: str, options: AnalyzeOptions) -> AnalysisResult:
    """Аналіз файлу з памʼяті. Тимчасовий файл потрібен лише для PyMuPDF/OpenCV і видаляється одразу."""
    suffix = os.path.splitext(filename)[1] or ".bin"
    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            path = tmp.name
            tmp.write(data)
        return analyze_path(path, options)
    finally:
        if path is not None:
            os.unlink(path)


def analyze_path(path: str, options: AnalyzeOptions) -> AnalysisResult:
    t0 = time.time()
    plan = load_plan(path, page=options.page, region=options.region, dpi=options.dpi,
                     paper_scale=options.paper_scale, px_per_m=options.px_per_m)
    scale = plan.scale
    warnings = []
    if scale.source == "assumed":
        warnings.append(msg(options.locale, "warn_scale_assumed"))
    ink = ink_map(plan.gray)
    segments = detect_segments(plan.gray, scale)
    angles = dominant_angles(segments, scale)
    bands = find_wall_bands(segments, ink, scale, angles)
    partitions = [b for b in bands if b.kind == "partition"]
    band_mask = bands_mask(bands, plan.gray.shape)
    white_mask = bands_mask(partitions, plan.gray.shape)
    walls, openings = wall_masks(ink, band_mask, scale, angles)
    stairs, stair_count = detect_stairs(segments, scale, angles, shape=plan.gray.shape)
    if stair_count:
        walls |= stairs
        openings = openings & (stairs == 0)
        warnings.append(msg(options.locale, "warn_stairs_found"))
    rooms = finalize(find_rooms(walls, scale, band_mask, angles=angles), walls, band_mask, scale)
    words = run_ocr(plan.rgb, scale=scale) if options.ocr else []
    if options.ocr and not words:
        warnings.append(msg(options.locale, "warn_no_ocr"))
    apartments, owner, notes = group_apartments(
        rooms, words, scale, options.locale, openings=openings, wall_mask=walls, stair_mask=stairs,
    )
    warnings.extend(notes)
    if not apartments:
        warnings.append(msg(options.locale, "warn_no_apartments"))
    owner = fill_pockets(owner, rooms, walls, scale)
    owner = clean_fill_edges(owner, plan.gray, band_mask, scale, exterior=rooms.exterior)
    png = render_overlay(plan.rgb, owner, apartments, white_mask)
    return AnalysisResult(
        apartments=tuple(apartments), warnings=tuple(warnings), owner=owner.astype(np.int16), scale=scale,
        colored_png=png, seconds=time.time() - t0,
        extra={"angles_deg": [float(np.degrees(a)) for a in angles], "bands": len(bands),
               "stair_runs": stair_count},
    )
