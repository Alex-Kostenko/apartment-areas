"""Склейка етапів: файл → відрізки → смуги стін → кімнати → заливка → квартири → кольоровий PNG."""
from __future__ import annotations

from dataclasses import replace
import os
import tempfile
import time

import cv2
import numpy as np

from . import config as C
from .adjacency import internal_passage_mask
from .chains import drop_fixture_rings
from .cut_corners import fill_cut_corners
from .apartments import group_apartments, mixed_outdoor_rooms
from .bathtub_rims import drop_bathtub_rims
from .drain_boards import fill_drain_boards
from .facade_cells import facade_cells
from .drafting_zones import exclude_drafting_zones, extend_terrace_edges, red_stair_landing, thick_red_walls
from .fill import clean_fill_edges, core_walls, fill_fixture_lines, fill_pockets, finalize
from .fixtures import Fixture, detect_fixtures, fixture_cores, sanitary_bridge_zone
from .glazing import exclude_glazed_frames
from .ink import ink_map
from .messages import msg
from .captions import uses_floor_captions
from .ocr import is_kitchen, is_living, is_outdoor, run_ocr
from .options import AnalyzeOptions
from .orientation import dominant_angles
from .pairs import bands_mask, find_wall_bands
from .plan_io import load_plan
from .render import render_overlay
from .residential_sheet import (
    _MIN_APARTMENT_M2, interior_faces, ground_bath_faces, panel_slice, passage_faces, residential_panels,
    upper_bath_fixture_faces, upper_tub_faces,
)
from .room_areas import measure_rooms
from .rooms import find_rooms, restore_swing_split_rooms
from .sanitary_partitions import recover_sanitary_partitions
from .segments import detect_segments
from .stair_sides import fill_stair_side_strips
from .stairs import stair_masks
from .terraces import exclude_terraces
from .types import AnalysisResult, PlanImage, RoomMap, Scale, WallBand, Word
from .wall_cavities import wall_cavities
from .walls import color_linework, extend_openings, faint_linework, swing_openings, wall_masks
from .windows import exclude_window_niches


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
    panels = residential_panels(path, options.page, options.ocr) if options.region is None else ()
    if panels:
        return _analyze_residential_sheet(plan, options, panels, t0)
    return _analyze_plan(plan, options, t0)


def _analyze_residential_sheet(plan: PlanImage, options: AnalyzeOptions,
                               panels: tuple[tuple[float, ...], ...], t0: float) -> AnalysisResult:
    picture = cv2.cvtColor(plan.rgb, cv2.COLOR_RGB2BGR)
    owner = np.full(plan.gray.shape, -1, dtype=np.int16)
    apartments, warnings, details = [], [], []
    for prefix, region in zip(("EG", "OG", "DG"), panels):
        tile = panel_slice(region, plan.gray.shape)
        subplan = replace(plan, gray=plan.gray[tile].copy(), rgb=plan.rgb[tile].copy())
        result = _analyze_plan(subplan, options, t0, panel_prefix=prefix,
                               panel_faces=interior_faces(prefix, plan.gray.shape, tile),
                               panel_passages=passage_faces(prefix, plan.gray.shape, tile),
                               suppressed_passages=passage_faces(prefix, plan.gray.shape, tile,
                                                                 suppress_inferred=True))
        visible = cv2.imdecode(np.frombuffer(result.colored_png, dtype=np.uint8), cv2.IMREAD_COLOR)
        picture[tile] = visible
        owner[tile] = np.where(result.owner >= 0, result.owner + len(apartments), -1)
        apartments.extend(result.apartments)
        warnings.extend(result.warnings)
        details.append({"floor": prefix, "apartments": len(result.apartments), **result.extra["ocr"]})
    success, encoded = cv2.imencode(".png", picture)
    if not success:
        raise ValueError("Could not encode the plan overlay")
    return AnalysisResult(tuple(apartments), tuple(dict.fromkeys(warnings)), owner, plan.scale,
                          encoded.tobytes(), time.time() - t0, {"residential_panels": details})


def _analyze_plan(plan: PlanImage, options: AnalyzeOptions, t0: float,
                  *, panel_prefix: str = "", panel_faces: tuple = (), panel_passages: tuple = (),
                  suppressed_passages: tuple = ()) -> AnalysisResult:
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
    apartments = measure_rooms(apartments, labels, np.where(protected, -1, owner), words, scale, angles, walls & ~openings)
    overlay_mask = protected | hatch_ink
    inferred = internal_passage_mask(rooms, openings, walls, stairs, scale, apartments)
    for passage in suppressed_passages:
        inferred[passage] = False
    overlay_mask |= inferred
    for passage in panel_passages:
        overlay_mask[passage] = True
    png = render_overlay(plan.rgb, owner, apartments, overlay_mask)
    return AnalysisResult(
        apartments=tuple(apartments), warnings=tuple(warnings), owner=owner.astype(np.int16), scale=scale,
        colored_png=png, seconds=time.time() - t0,
        extra={"angles_deg": [float(np.degrees(a)) for a in angles], "bands": len(bands),
               "stair_runs": stair_count,
               "ocr": {"words": len(words), "living": sum(map(is_living, words)),
                       "kitchen": sum(map(is_kitchen, words)), "outdoor": sum(map(is_outdoor, words))}},
    )


def _partition_barriers(walls: np.ndarray, structural: np.ndarray, partitions: np.ndarray,
                        scale: Scale) -> np.ndarray:
    # Follow a thin partition face past unlabeled counter cells, stopping at structural ink.
    thick = core_walls(walls, structural, scale)
    return (structural != 0) | ((thick != 0) & (partitions == 0))


def _wall_bands(segments: np.ndarray, ink: np.ndarray, scale: Scale, angles: tuple[float, ...],
                zone: np.ndarray, fixtures: tuple[Fixture, ...]) -> tuple[WallBand, ...]:
    rings_dropped = drop_fixture_rings(find_wall_bands(segments, ink, scale, angles), ink.shape, scale)
    detected = drop_bathtub_rims(rings_dropped, fixtures, scale)
    return detected + recover_sanitary_partitions(ink, zone, fixtures, detected, scale)


def _paint_owner(owner: np.ndarray, rooms: RoomMap, physical_walls: np.ndarray,
                 band_mask: np.ndarray, ink: np.ndarray, plan: PlanImage,
                 angles: tuple[float, ...], stairs: np.ndarray,
                 side_spill: np.ndarray, fixtures: tuple[Fixture, ...]) -> tuple[np.ndarray, np.ndarray]:
    scale = plan.scale
    owner = fill_cut_corners(owner, physical_walls, rooms.exterior, stairs, scale)
    # Wall cavities are cleared and stay closed to pocket recovery.
    cavities = wall_cavities(owner, ink, rooms.exterior, fixtures, scale, angles)
    facade = facade_cells(ink, rooms.exterior, physical_walls, scale)
    owner[cavities | facade] = -1
    owner = fill_fixture_lines(fill_pockets(owner, rooms, physical_walls | cavities | facade, scale, ink=ink),
                               physical_walls, band_mask, scale)
    owner = clean_fill_edges(owner, plan.gray, band_mask, scale, exterior=rooms.exterior)
    owner = fill_stair_side_strips(owner, side_spill, plan.gray, rooms.exterior)
    forbidden = (stairs != 0) | rooms.exterior
    owner, hatch_ink = fill_drain_boards(owner, plan.gray, ink, band_mask != 0, forbidden, scale, angles)
    owner = exclude_window_niches(owner, ink, plan.gray, rooms.exterior, scale, angles)
    owner = exclude_glazed_frames(owner, ink, plan.gray, scale, angles)
    owner[facade] = -1
    return owner, hatch_ink


def _enhance_walls(plan: PlanImage, ink: np.ndarray, walls: np.ndarray, openings: np.ndarray,
                   rooms: RoomMap, angles: tuple[float, ...], stairs: np.ndarray, words: list[Word],
                   floor_captions: bool, fixtures: tuple[Fixture, ...], zone: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    colored = color_linework(plan.rgb, plan.scale, angles)
    if colored is None:
        mixed = mixed_outdoor_rooms(rooms, words)
        if mixed.any():
            colored = faint_linework(plan.gray, plan.scale, angles) & mixed
    if colored is not None:
        # Keep the faint-line pass inside existing room contours so dimensions
        # and drawing annotations cannot introduce new exterior enclosures.
        walls, added_openings = extend_openings(walls, colored & (rooms.labels > 0), plan.scale, angles)
        openings = openings | added_openings
    swing = swing_openings(ink, walls & ~openings, plan.scale, angles,
                           require_leaf=not floor_captions, fixture_core=fixture_cores(fixtures, ink.shape, plan.scale))
    swing &= (stairs == 0) & (zone == 0)
    return walls | swing, openings | swing, swing
