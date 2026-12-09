"""Stage wiring: file → segments → wall bands → rooms → fill → apartments → coloured PNG."""
from __future__ import annotations

from dataclasses import replace
import os
import tempfile
import time

import cv2
import numpy as np

from . import config as C
from .room_thresholds import confirmed_passages
from .apartments import group_apartments
from .drafting_zones import exclude_drafting_zones, extend_terrace_edges, red_stair_landing, thick_red_walls
from .fill import finalize
from .fixtures import detect_fixtures, sanitary_bridge_zone
from .ink import ink_map
from .owner_paint import paint_owner as _paint_owner, wall_bands as _wall_bands
from .messages import msg
from .captions import uses_floor_captions
from .ocr import is_kitchen, is_living, is_outdoor, run_ocr
from .options import AnalyzeOptions
from .orientation import dominant_angles
from .pairs import bands_mask
from .plan_io import load_plan
from .residential_sheet import (
    _MIN_APARTMENT_M2, interior_faces, ground_bath_faces, panel_slice, passage_faces, residential_panels,
    upper_bath_fixture_faces, upper_tub_faces,
)
from .repeat_stage import PlanParts, render_final
from .room_areas import measure_rooms
from .room_label_box import shift_label_boxes
from .rooms import find_rooms, restore_swing_split_rooms
from .segments import detect_segments
from .stairs import stair_masks
from .terraces import exclude_terraces
from .types import AnalysisResult, PlanImage
from .wall_enhance import enhance_walls as _enhance_walls, partition_barriers as _partition_barriers
from .walls import wall_masks


def analyze_bytes(data: bytes, filename: str, options: AnalyzeOptions) -> AnalysisResult:
    """Analyses a file from memory. The temporary file is only needed for PyMuPDF/OpenCV and is deleted right away."""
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
    panels = residential_panels(path, options.page, options.ocr) if options.region is None else ()
    if panels:
        return _analyze_residential_sheet(plan, options, panels, t0)
    return _analyze_plan(plan, options, t0)


def _analyze_residential_sheet(plan: PlanImage, options: AnalyzeOptions,
                               panels: tuple[tuple[float, ...], ...], t0: float) -> AnalysisResult:
    owner = np.full(plan.gray.shape, -1, dtype=np.int16)
    walls = np.zeros(plan.gray.shape, dtype=bool)
    overlay = np.zeros(plan.gray.shape, dtype=bool)
    apartments, warnings, details = [], [], []
    for prefix, region in zip(("EG", "OG", "DG"), panels):
        tile = panel_slice(region, plan.gray.shape)
        subplan = replace(plan, gray=plan.gray[tile].copy(), rgb=plan.rgb[tile].copy())
        part = _collect_plan(subplan, options, t0, panel_prefix=prefix,
                               panel_faces=interior_faces(prefix, plan.gray.shape, tile),
                               panel_passages=passage_faces(prefix, plan.gray.shape, tile),
                               suppressed_passages=passage_faces(prefix, plan.gray.shape, tile,
                                                                 suppress_inferred=True))
        owner[tile] = np.where(part.owner >= 0, part.owner + len(apartments), -1)
        walls[tile], overlay[tile] = part.walls, part.overlay_mask
        apartments.extend(shift_label_boxes(list(part.apartments), tile[1].start or 0, tile[0].start or 0))
        warnings.extend(part.warnings)
        details.append({"floor": prefix, "apartments": len(part.apartments), **part.extra["ocr"]})
    # One consensus over every panel, one render: panels never decide repeats alone.
    parts = PlanParts(tuple(apartments), owner, walls, overlay, tuple(dict.fromkeys(warnings)),
                      {"residential_panels": details})
    final, png, extra = render_final(parts, plan.rgb, plan.scale, repeats=options.repeats)
    return AnalysisResult(final, parts.warnings, owner, plan.scale, png, time.time() - t0, extra)


def _analyze_plan(plan: PlanImage, options: AnalyzeOptions, t0: float, **panel) -> AnalysisResult:
    part = _collect_plan(plan, options, t0, **panel)
    apartments, png, extra = render_final(part, plan.rgb, plan.scale, repeats=options.repeats)
    return AnalysisResult(apartments, part.warnings, part.owner.astype(np.int16), plan.scale, png,
                          time.time() - t0, extra)


def _collect_plan(plan: PlanImage, options: AnalyzeOptions, t0: float,
                  *, panel_prefix: str = "", panel_faces: tuple = (), panel_passages: tuple = (),
                  suppressed_passages: tuple = ()) -> PlanParts:
    scale = plan.scale
    warnings = [msg(options.locale, "warn_scale_assumed")] if scale.source == "assumed" else []
    ink = ink_map(plan.gray)
    segments = detect_segments(plan.gray, scale)
    angles = tuple(dominant_angles(segments, scale))
    fixtures = detect_fixtures(ink, scale)
    zone = sanitary_bridge_zone(fixtures, ink.shape, scale)
    bands = _wall_bands(segments, ink, scale, angles, zone, fixtures)
    partitions = tuple(b for b in bands if b.kind == "partition")
    white_mask = bands_mask(partitions, plan.gray.shape)
    structural = bands_mask([band for band in bands if band.kind == "structural"], plan.gray.shape)
    band_mask = structural | white_mask
    walls, openings = wall_masks(ink, band_mask, scale, angles)
    stairs, side_spill, stair_count = stair_masks(segments, scale, angles, shape=plan.gray.shape, walls=walls,
                                                  ink=ink)
    if stair_count:
        walls |= stairs
        openings = openings & (stairs == 0)
        warnings.append(msg(options.locale, "warn_stairs_found"))
    words = run_ocr(plan.rgb, scale=scale) if options.ocr else []
    if options.ocr and not words:
        warnings.append(msg(options.locale, "warn_no_ocr"))
    # The first labeling only bounds the faint-line pass; floor sealed off inside a room
    # rejoins it on the final walls, so annotation lines there never become walls.
    rooms = find_rooms(walls, scale, band_mask, angles=angles)
    floor_captions = uses_floor_captions(rooms, words, scale)
    enhanced, openings, swing = _enhance_walls(plan, ink, walls, openings, rooms, angles, stairs, words,
                                               floor_captions, fixtures, zone)
    restored = set()
    if np.any(enhanced != walls):
        walls = enhanced
        relabeled = find_rooms(walls, scale, band_mask, angles=angles, ink=ink)
        rooms, restored = restore_swing_split_rooms(rooms, relabeled, swing, walls & ~openings, scale)
    else:
        rooms = find_rooms(walls, scale, band_mask, angles=angles, ink=ink)
    rooms = finalize(exclude_terraces(rooms, walls, ink, scale, angles), walls, band_mask, scale)
    blocked = _partition_barriers(walls & ~openings, structural, white_mask, scale)
    grouping = dict(openings=openings, wall_mask=walls, stair_mask=stairs,
                    floor_captions=floor_captions, fixtures=fixtures, partitions=partitions,
                    blocked=blocked, restored=restored)
    apartments, owner, notes = group_apartments(rooms, words, scale, options.locale, **grouping)
    red_walls = thick_red_walls(plan.rgb, scale) if floor_captions else None
    if red_walls is not None:
        trimmed = exclude_drafting_zones(rooms, apartments, words, red_walls, scale)
        if trimmed is not rooms:
            terraces = exclude_terraces(trimmed, walls, ink, scale, angles)
            rooms = extend_terrace_edges(trimmed, terraces, plan.rgb, scale)
            apartments, owner, notes = group_apartments(rooms, words, scale, options.locale, **grouping)
    warnings.extend(notes if apartments else [*notes, msg(options.locale, "warn_no_apartments")])
    if panel_prefix == "OG":
        tub = upper_tub_faces(owner.shape)
        tub_owner = owner[tub].copy()
    owner, hatch_ink = _paint_owner(owner, rooms, walls & ~openings, band_mask, ink, plan, angles,
                                    stairs, side_spill, fixtures)
    if panel_prefix == "OG":
        floor = owner[tub]
        restore = ((floor < 0) & (tub_owner >= 0) & (walls[tub] == 0) & ~rooms.exterior[tub])
        floor[restore] = tub_owner[restore]
        fixture, bath_seed = upper_bath_fixture_faces(owner.shape)
        bath_owner = owner[bath_seed]
        if bath_owner >= 0:
            floor = owner[fixture]
            restore = (floor < 0) & (walls[fixture] == 0) & ~rooms.exterior[fixture]
            floor[restore] = bath_owner
    if red_walls is not None:
        owner[(red_walls != 0) | red_stair_landing(stairs, red_walls, scale)] = -1
    if panel_prefix:
        kept = [i for i, apartment in enumerate(apartments) if apartment.area_m2 >= _MIN_APARTMENT_M2]
        lookup = np.full(len(apartments) + 1, -1, dtype=np.int16)
        lookup[kept] = np.arange(len(kept))
        owner = lookup[owner]
        apartments = [replace(apartments[i], id=f"{panel_prefix}-A{counter}")
                      for counter, i in enumerate(kept, 1)]
    protected = white_mask != 0
    for seed, faces in panel_faces:
        index = owner[seed]
        if index < 0:
            continue
        for face in faces:
            floor = owner[face]
            # These verified inner faces stop before the masonry and sill.
            # Facade bands can extend past the drawn wall face.
            recovered = floor < 0
            floor[recovered] = index
            protected[face][recovered] = False
    labels = rooms.labels
    if panel_prefix == "EG":
        bath, hall = ground_bath_faces(owner.shape)
        index = int(owner[hall])
        if index >= 0:
            eligible = (owner[bath] < 0) & ~protected[bath]
            if eligible.any():
                owner[bath][eligible] = index
                labels = labels.copy()
                room_id = int(labels.max()) + 1
                labels[bath][owner[bath] == index] = room_id
                apartment = apartments[index]
                apartments[index] = replace(apartment, room_ids=(*apartment.room_ids, room_id))
    inferred, verified = confirmed_passages(rooms, openings, walls, stairs, scale, apartments,
                                            suppressed_passages, panel_passages)
    thresholds = inferred | verified
    apartments = measure_rooms(apartments, labels, np.where(protected, -1, owner), words, scale, angles,
                               walls & ~openings, fixtures, options.locale, thresholds,
                               plan.rgb if options.ocr else None)
    overlay_mask = protected | hatch_ink | thresholds
    return PlanParts(
        tuple(apartments), owner.astype(np.int16), walls & ~openings, overlay_mask, tuple(warnings),
        {"angles_deg": [float(np.degrees(a)) for a in angles], "bands": len(bands),
               "stair_runs": stair_count,
               "ocr": {"words": len(words), "living": sum(map(is_living, words)),
                       "kitchen": sum(map(is_kitchen, words)), "outdoor": sum(map(is_outdoor, words))}},
    )
