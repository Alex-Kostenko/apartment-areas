"""Detect and color plan regions with OpenCV. Run with --help for the CLI."""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageOps

from grouping import (connections, find_hubs, keep_flats, regroup, split_by_kitchens,  # noqa: F401
                      without_rooms)
from ocr import Word, read_words
from plan_text import printed_area, reading_score, room_texts
from room_detect import detect_rooms
from wings import (Segmentation, line_kernel, merge_wings, rotate_image, rotation, unrotate_labels,
                   wing_angles, wing_region)


IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
GEOMETRY_PPM = 38
MIN_FLAT_AREA_M2 = 8.0
# Enclosed interiors of fixtures (bath, shaft, cupboards) inside a flat are painted, thin partitions are not.
FIXTURE_MIN_M2 = 0.08
FIXTURE_MAX_M2 = 3.0
FIXTURE_RING_M = 0.09
FIXTURE_REACH_M = 0.4
FIXTURE_MIN_OWNED = 0.9
FIXTURE_MIN_SEEN = 30
FIXTURE_SINGLE_OWNER = 0.95
MAX_PIXELS = 25_000_000
COLORS = [(111, 107, 236), (235, 167, 79), (139, 192, 74), (199, 118, 222),
          (81, 202, 219), (210, 132, 95), (109, 163, 248), (178, 202, 92)]


@dataclass(frozen=True)
class Reading:
    """Words read from the page and the factors that take their coordinates to the analysis grid."""

    words: list[Word]
    scale: tuple[float, float]


@dataclass
class Plan:
    image: np.ndarray
    size_pt: tuple[float, float] | None
    ppm: tuple[float, float] | None


def load_plan(path: Path, page_number: int, dpi: float | None, scale: float,
              manual_ppm: float | None) -> Plan:
    if path.suffix.lower() == ".pdf":
        if dpi is not None:
            raise ValueError("--dpi describes image input. For PDF use --scale or --pixels-per-metre.")
        with pymupdf.open(path) as doc:
            if not 1 <= page_number <= len(doc):
                raise ValueError(f"PDF page {page_number} is outside 1–{len(doc)}.")
            page = doc[page_number - 1]
            width, height = page.rect.width, page.rect.height
            if width <= 0 or height <= 0:
                raise ValueError("PDF page has no drawable area.")
            zoom = min(3.0, math.sqrt(MAX_PIXELS / (width * height)) * 0.99)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            image = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
            resolution = (pix.width * 72 / width, pix.height * 72 / height)
            ppm = tuple(value * 1000 / (25.4 * scale) for value in resolution)
            return Plan(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), (width, height),
                        (manual_ppm, manual_ppm) if manual_ppm else ppm)
    if page_number != 1:
        raise ValueError("--page is only supported for PDF input.")
    if path.suffix.lower() not in IMAGE_TYPES:
        raise ValueError("Input must be PDF, PNG, JPEG, WebP, TIFF or BMP.")
    with Image.open(path) as source:
        density = source.info.get("dpi")
        size = source.size
        transposed = source.getexif().get(274, 1) in {5, 6, 7, 8}
        if source.width * source.height > MAX_PIXELS:
            ratio = math.sqrt(MAX_PIXELS / (source.width * source.height))
            source.thumbnail((max(1, int(source.width * ratio)), max(1, int(source.height * ratio))))
        image = ImageOps.exif_transpose(source)
        if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        image = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    original_w, original_h = size[::-1] if transposed else size
    ratios = image.shape[1] / original_w, image.shape[0] / original_h
    if dpi is not None:
        density = (dpi, dpi)
    elif density and transposed:
        density = density[::-1]
    if not density or len(density) != 2 or not all(math.isfinite(v) and v > 0 for v in density):
        density = None
    ppm = None
    if manual_ppm:
        ppm = tuple(manual_ppm * ratio for ratio in ratios)
    elif density:
        ppm = tuple(value * ratio * 1000 / (25.4 * scale) for value, ratio in zip(density, ratios))
    size_pt = tuple(value * 72 / res for value, res in zip((original_w, original_h), density)) if density else None
    return Plan(image, size_pt, ppm)


def wall_masks(image: np.ndarray, ppm: float, opening_m: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Wall strokes and, when `opening_m` is given, the same walls with door gaps closed by line kernels."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ink = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    walls = np.zeros_like(ink)
    doors = np.zeros_like(ink)
    # Close gaps along existing strokes of that orientation, never across unrelated corners.
    for angle in (0, 45, 90, 135):
        repair = line_kernel(max(3, round(0.15 * ppm)), angle)
        band = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, repair)
        wall = cv2.morphologyEx(band, cv2.MORPH_OPEN, line_kernel(max(7, round(0.85 * ppm)), angle))
        cv2.bitwise_or(walls, wall, dst=walls)
        if opening_m:
            sealed_wall = cv2.morphologyEx(wall, cv2.MORPH_CLOSE,
                                           line_kernel(max(3, round(opening_m * ppm)), angle))
            cv2.bitwise_or(doors, sealed_wall, dst=doors)
    kernel_size = max(3, round(ppm * 0.23) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, kernel)
    if not opening_m:
        return walls, walls
    sealed = cv2.morphologyEx(cv2.bitwise_or(doors, walls), cv2.MORPH_CLOSE, kernel)
    return walls, sealed


def fill_fixtures(owners: np.ndarray, walls: np.ndarray, ppm: float) -> np.ndarray:
    """Paint enclosed non-wall pockets that sit inside one flat (a bath, a shaft, built-in cupboards).

    A pocket is a small connected piece of unowned, non-wall floor. It belongs to a flat when most of its surroundings,
    seen through the walls around it (FIXTURE_REACH_M, wall pixels ignored), are that flat and no other flat shows up. Window niches
    and balcony cells face the outside, so their surroundings are mostly unowned and they stay open. The pocket is
    painted with a thin ring of its own outline.
    """
    result = owners.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(((owners == 0) & (walls == 0)).astype(np.uint8), connectivity=4)
    minimum, maximum = FIXTURE_MIN_M2 * ppm * ppm, FIXTURE_MAX_M2 * ppm * ppm
    reach = max(1, round(FIXTURE_REACH_M * ppm))
    reach_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    thin = max(1, round(FIXTURE_RING_M * ppm))
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * thin + 1,) * 2)
    height, width = owners.shape
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        if not minimum <= area <= maximum:
            continue
        left, top = max(0, x - reach - 1), max(0, y - reach - 1)
        right, bottom = min(width, x + w + reach + 1), min(height, y + h + reach + 1)
        piece = (labels[top:bottom, left:right] == index).astype(np.uint8)
        around = (cv2.dilate(piece, reach_kernel) != 0) & (piece == 0)
        seen = owners[top:bottom, left:right][around & (walls[top:bottom, left:right] == 0)]
        owned = seen[seen > 0]
        if seen.size < FIXTURE_MIN_SEEN or owned.size < FIXTURE_MIN_OWNED * seen.size:
            continue
        flats, votes = np.unique(owned, return_counts=True)
        if votes.max() < FIXTURE_SINGLE_OWNER * owned.size:
            continue
        flat = int(flats[votes.argmax()])
        fill = cv2.dilate(piece, ring_kernel) != 0
        target = result[top:bottom, left:right]
        target[fill & (target == 0)] = flat
    return result


def point_room(point: tuple[float, float], labels: np.ndarray, rooms: set[int]) -> int:
    height, width = labels.shape
    x, y = min(width - 1, int(point[0] * width)), min(height - 1, int(point[1] * height))
    room = int(labels[y, x])
    if room not in rooms:
        raise ValueError(f"No interior room at normalized point {point[0]:.4g},{point[1]:.4g}.")
    return room


def segment(geometry: np.ndarray, ppm: float, opening: float, seed_points: list, exclusions: list,
            seed_only: bool, min_area: float, method: str, corner_threshold: float,
            metric: bool, reading: Reading | None = None) -> tuple[Segmentation, np.ndarray, dict[int, str]]:
    """Rooms, flats and fixture-filled owners on the geometry grid. Also returns room labels and the room groups."""
    geom_h, geom_w = geometry.shape[:2]
    if method == "corners":
        walls, _ = wall_masks(geometry, ppm, None)
        found = detect_rooms(walls, ppm, corner_threshold, opening)
        sealed, count, labels, stats = found.sealed.astype(np.uint8), found.count, found.labels, found.stats
    else:
        walls, sealed = wall_masks(geometry, ppm, opening)
        count, labels, stats, _ = cv2.connectedComponentsWithStats((sealed == 0).astype(np.uint8), connectivity=4)
    # The sheet frame can enclose empty strips disconnected from the actual image edge.
    margin = max(1, round(min(geom_w, geom_h) * 0.025))
    exterior = set(np.unique(np.concatenate((
        labels[:margin].ravel(), labels[-margin:].ravel(),
        labels[:, :margin].ravel(), labels[:, -margin:].ravel(),
    ))))
    rooms = {i for i in range(1, count) if i not in exterior
             and stats[i, cv2.CC_STAT_AREA] >= max(20, 1.15 * ppm * ppm)}
    excluded = {point_room(point, labels, rooms) for point in exclusions}
    rooms -= excluded
    seeds = {}
    for name, x, y in seed_points:
        room = point_room((x, y), labels, rooms)
        if room in seeds and seeds[room] != name:
            raise ValueError(f"Seed {name!r} lands in the same room as {seeds[room]!r}.")
        seeds[room] = name
    texts: dict = {}
    if seed_only:
        groups = seeds
    else:
        room_area = {room: stats[room, cv2.CC_STAT_AREA] / (ppm * ppm) for room in rooms}
        graph = connections(labels, (sealed != 0) & (walls == 0), walls, rooms, ppm)
        texts = room_texts(reading.words, labels, reading.scale, room_area) if reading else {}
        hubs = set() if seeds else find_hubs(graph, room_area) | {
            room for room, text in texts.items() if text.common and not text.kitchen}
        groups = regroup(without_rooms(graph, hubs), seeds)
        if not seeds:
            groups = split_by_kitchens(groups, graph, texts, room_area)
        if not seeds and metric:
            groups = keep_flats(groups, room_area, min_area)
    # Keep real wall pixels clear; only restore temporary door closures within the same apartment.
    table = np.zeros(count, np.int32)
    names = list(dict.fromkeys(groups.values()))
    name_index = {name: index for index, name in enumerate(names, 1)}
    for room, name in groups.items():
        table[room] = name_index[name]
    owners = table[labels]
    for horizontal in (True, False):
        axis = owners if horizontal else owners.T
        allowed_gap = ((walls == 0) & (sealed != 0))
        if not horizontal:
            allowed_gap = allowed_gap.T
        for offset in range(1, max(2, round(ppm * 0.18))):
            mid = axis[:, offset:-offset]
            left, right = axis[:, :-2 * offset], axis[:, 2 * offset:]
            same = (left == right) & (left != 0) & (mid == 0) & allowed_gap[:, offset:-offset]
            mid[same] = left[same]
    owners = fill_fixtures(owners, walls, ppm)
    printed: dict[str, tuple[float, int]] = {}
    for room, name in groups.items():
        value = printed_area(texts[room]) if not seed_only and room in texts else None
        if value:
            total, count_ = printed.get(name, (0.0, 0))
            printed[name] = (total + value, count_ + 1)
    return Segmentation(owners, tuple(names), dict(Counter(groups.values())), walls, printed), labels, groups


def read_turned(native: np.ndarray, region: np.ndarray, angle: float, turned_shape: tuple[int, int]) -> Reading | None:
    """Words of a wing, read in the frame where its text is horizontal."""
    matrix, size = rotation(native.shape[:2], angle)
    mask = cv2.resize(region.astype(np.uint8), (native.shape[1], native.shape[0]), interpolation=cv2.INTER_NEAREST)
    active = cv2.warpAffine(mask, matrix, size, flags=cv2.INTER_NEAREST)
    left, top, width, height = cv2.boundingRect(active)
    if not width or not height:
        return None
    adjusted = matrix.copy()
    adjusted[:, 2] -= (left, top)
    image = rotate_image(native, adjusted, (width, height))
    active = active[top:top + height, left:left + width].astype(bool)
    try:
        # Hough wall directions are only known modulo 90 degrees. In either wing the
        # room captions can run perpendicular to the direction used for geometry.
        candidates = [read_words(image, active)]
        for code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            turned = read_words(cv2.rotate(image, code), cv2.rotate(active.astype(np.uint8), code).astype(bool))
            if code == cv2.ROTATE_90_CLOCKWISE:
                unturn = lambda x, y: (y, height - x)
            else:
                unturn = lambda x, y: (width - y, x)
            candidates.append([replace(word, x=x, y=y)
                               for word in turned for x, y in [unturn(word.x, word.y)]])
        words = max(candidates, key=reading_score)
    except (RuntimeError, OSError, subprocess.SubprocessError):
        return None
    return Reading([replace(word, x=word.x + left, y=word.y + top) for word in words],
                   (turned_shape[1] / size[0], turned_shape[0] / size[1]))


def wing_segmentations(geometry: np.ndarray, ppm: float, walls: np.ndarray, opening: float, min_area: float,
                       method: str, corner_threshold: float, native: np.ndarray | None = None
                       ) -> list[tuple[Segmentation, np.ndarray]]:
    """Flats of blocks turned against the sheet axes, each with the sheet-frame region it covers."""
    wings = []
    for angle in wing_angles(walls, ppm):
        region = wing_region(walls, ppm, angle)
        if not region.any():
            continue
        matrix, size = rotation(geometry.shape[:2], angle)
        turned = rotate_image(geometry, matrix, size)
        reading = read_turned(native, region, angle, turned.shape[:2]) if native is not None else None
        found, _, _ = segment(turned, ppm, opening, [], [], False, min_area, method, corner_threshold, True, reading)
        owners = unrotate_labels(found.owners, matrix, geometry.shape[:2])
        wings.append((Segmentation(owners, found.names, found.rooms, walls, found.printed), region))
    return wings


def analyze(plan: Plan, opening: float, seed_points: list, exclusions: list, seed_only: bool,
            min_area: float = MIN_FLAT_AREA_M2, method: str = "corners",
            corner_threshold: float = 0.1, use_ocr: bool = True) -> tuple[np.ndarray, dict]:
    image = plan.image
    height, width = image.shape[:2]
    ppm = GEOMETRY_PPM
    if plan.ppm:
        # Avoid enlarging low resolution input; maintain an isotropic geometry grid.
        ppm = min(ppm, *plan.ppm)
        factors = tuple(ppm / value for value in plan.ppm)
    else:
        factor = min(1.0, 3600 / max(width, height))
        factors = (factor, factor)
        ppm = 32
    geom_w, geom_h = [max(1, round(value * factor)) for value, factor in zip((width, height), factors)]
    if geom_w * geom_h > MAX_PIXELS or min(geom_w, geom_h) < 40:
        raise ValueError("Analysis raster is too large or too small. Check the scale or crop.")
    geometry = cv2.resize(image, (geom_w, geom_h), interpolation=cv2.INTER_AREA)
    reading, ocr_note = None, None
    if use_ocr and not seed_points and plan.ppm:
        try:
            reading = Reading(read_words(image), (geom_w / width, geom_h / height))
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            ocr_note = f"OCR skipped ({error}). Install tesseract with deu/eng data to read labels and printed areas."
    result, _, groups = segment(geometry, ppm, opening, seed_points, exclusions, seed_only, min_area,
                                method, corner_threshold, bool(plan.ppm), reading)
    if not seed_points and plan.ppm:
        wings = wing_segmentations(geometry, ppm, result.walls, opening, min_area, method, corner_threshold,
                                   image if reading else None)
        if wings:
            result = merge_wings(result, wings, round(min_area * ppm * ppm))
    names = list(result.names)
    owners = cv2.resize(result.owners, (width, height), interpolation=cv2.INTER_NEAREST)
    canvas = image.copy()
    pixel_counts = np.bincount(owners.ravel(), minlength=len(names) + 1)
    areas = []
    for index, name in enumerate(names, 1):
        full = owners == index
        if not full.any():
            continue
        x0, y0, bw, bh = cv2.boundingRect(full.astype(np.uint8))
        x1, y1 = x0 + bw, y0 + bh
        crop = canvas[y0:y1, x0:x1]
        mask = (owners[y0:y1, x0:x1] == index).astype(np.uint8)
        selected = mask != 0
        color = COLORS[(index - 1) % len(COLORS)]
        crop[selected] = np.rint(crop[selected] * 0.62 + np.asarray(color) * 0.38)
        area = round(int(pixel_counts[index]) / math.prod(plan.ppm), 2) if plan.ppm else None
        distance = cv2.distanceTransform(cv2.copyMakeBorder(
            mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 3)
        _, radius, _, (x, y) = cv2.minMaxLoc(distance)
        x, y = x - 1, y - 1
        if radius >= 5:
            caption = name if area is None else f"{name}  {area:.1f} m2"
            font_size = min(max(0.45, height / 2200), radius / 31)
            (tw, th), base = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, font_size, 1)
            left, top = x - tw // 2 - 4, y - th // 2 - 4
            right, bottom = left + tw + 8, top + th + base + 8
            if left >= 0 and top >= 0 and right <= crop.shape[1] and bottom <= crop.shape[0] and mask[top:bottom, left:right].all():
                cv2.rectangle(crop, (left, top), (right-1, bottom-1), (255, 255, 255), -1)
                cv2.putText(crop, caption, (left+4, top+4+th), cv2.FONT_HERSHEY_SIMPLEX,
                            font_size, (30, 30, 30), 1, cv2.LINE_AA)
        printed = result.printed.get(name)
        areas.append({"id": name, "area_m2": area, "pixels": int(pixel_counts[index]),
                      "rooms": result.rooms[name], "printed_read_m2": round(printed[0], 2) if printed else None,
                      "printed_rooms": printed[1] if printed else 0})
    seeded = bool(seed_points)
    warnings = []
    if seed_only:
        warnings.append("Only explicitly selected rooms are reported. Confirm coverage before using apartment totals.")
    if not seeded:
        warnings.append("Automatic groups are geometric candidates. Shared circulation and balconies require review.")
    if not plan.ppm:
        warnings.append("Image has no usable DPI. Use --dpi or --pixels-per-metre for metric areas.")
    if ocr_note:
        warnings.append(ocr_note)
    if not areas:
        warnings.append("No enclosed regions found. Check the crop, scale and opening width.")
    return canvas, {"mode": "seed-only" if seed_only else "seeded" if seeded else "automatic", "width": width, "height": height, "apartments": areas, "warnings": warnings}


def save_plan(path: Path, image: np.ndarray, size_pt: tuple[float, float] | None) -> None:
    if path.suffix.lower() == ".pdf":
        width, height = size_pt or (image.shape[1] * 72 / 150, image.shape[0] * 72 / 150)
        with pymupdf.open() as document:
            page = document.new_page(width=width, height=height)
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise ValueError("Could not encode the colored plan.")
            page.insert_image(page.rect, stream=encoded.tobytes())
            document.save(path, deflate=True)
    else:
        resolution = tuple(axis * 72 / points for axis, points in
                           zip((image.shape[1], image.shape[0]), size_pt)) if size_pt else None
        image_rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        options = {"dpi": resolution} if resolution else {}
        image_rgb.save(path, **options)


def positive(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a positive number")
    return value


def normalized(raw: str, length: int) -> tuple:
    values = tuple(float(value) for value in raw.split(","))
    if len(values) != length or not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise ValueError("Expected comma-separated coordinates between 0 and 1.")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="PDF, PNG, JPEG, WebP, TIFF or BMP")
    parser.add_argument("--page", type=int, default=1, help="PDF page, starting at 1")
    parser.add_argument("--crop", help="normalized x,y,width,height on the selected page")
    parser.add_argument("--scale", type=positive, default=100, help="denominator of drawing scale (default: 100)")
    units = parser.add_mutually_exclusive_group()
    units.add_argument("--dpi", type=positive, help="override DPI for an image input")
    units.add_argument("--pixels-per-metre", type=positive, help="direct calibration in input pixels at native resolution (rendered pixels for PDF)")
    parser.add_argument("--min-area", type=positive, default=MIN_FLAT_AREA_M2,
                        help="automatic mode: drop groups smaller than this, m2 (default: 8)")
    parser.add_argument("--rooms", choices=("corners", "kernel"), default="corners",
                        help="room detection: Harris corners joined across gaps, or line-kernel closing (default: corners)")
    parser.add_argument("--corner-threshold", type=float, default=0.1,
                        help="corners method: share of the strongest Harris response kept as a corner (default: 0.1)")
    parser.add_argument("--no-ocr", action="store_true",
                        help="do not read labels and printed areas with tesseract (automatic mode only)")
    parser.add_argument("--opening", type=positive, default=1.2, help="maximum gap to close, in metres (default: 1.2)")
    parser.add_argument("--seed", action="append", default=[], metavar="ID:X,Y",
                        help="normalized point inside a room after cropping. Repeat the ID to join disconnected rooms")
    parser.add_argument("--seed-only", action="store_true", help="color only individually seeded rooms")
    parser.add_argument("--exclude", action="append", default=[], metavar="X,Y",
                        help="normalized point inside an excluded room after cropping")
    parser.add_argument("--csv", type=Path, help="optional CSV report")
    args = parser.parse_args()
    try:
        if args.opening > 4:
            raise ValueError("--opening must be 4 metres or less.")
        paths = [args.input, args.output] + ([args.csv] if args.csv else [])
        if len({path.resolve() for path in paths}) != len(paths):
            raise ValueError("Input, output and CSV must have different paths.")
        if args.output.suffix.lower() not in IMAGE_TYPES | {".pdf"}:
            raise ValueError("Unsupported output format.")
        seeds = []
        for raw in args.seed:
            name, marker, coordinates = raw.partition(":")
            if not marker or not name or len(name) > 24 or not all(c.isascii() and (c.isalnum() or c in "-_") for c in name):
                raise ValueError("Use --seed ID:X,Y with an ASCII identifier (up to 24 characters).")
            seeds.append((name, *normalized(coordinates, 2)))
        if args.seed_only and not seeds:
            raise ValueError("--seed-only requires at least one --seed.")
        plan = load_plan(args.input, args.page, args.dpi, args.scale, args.pixels_per_metre)
        if args.crop:
            x, y, w, h = normalized(args.crop, 4)
            if min(w, h) <= 0 or x + w > 1 or y + h > 1:
                raise ValueError("Crop must lie within the page and have positive width and height.")
            height, width = plan.image.shape[:2]
            left, top, right, bottom = round(x*width), round(y*height), round((x+w)*width), round((y+h)*height)
            plan.image = plan.image[top:bottom, left:right]
            if plan.size_pt:
                plan.size_pt = (plan.size_pt[0] * (right-left) / width, plan.size_pt[1] * (bottom-top) / height)
        exclusions = [normalized(value, 2) for value in args.exclude]
        canvas, result = analyze(plan, args.opening, seeds, exclusions, args.seed_only, args.min_area,
                                  args.rooms, args.corner_threshold, not args.no_ocr)
        save_plan(args.output, canvas, plan.size_pt)
        if args.csv:
            with args.csv.open("w", newline="", encoding="utf-8") as stream:
                fields = ["id", "area_m2", "pixels", "rooms", "printed_read_m2", "printed_rooms"]
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(result["apartments"])
        print(json.dumps({"page": args.page, "output": str(args.output), **result}, ensure_ascii=False))
        return 0
    except (ValueError, OSError, cv2.error, RuntimeError) as error:
        print(f"analyze_plan: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
